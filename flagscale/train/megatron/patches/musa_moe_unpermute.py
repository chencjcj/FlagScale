# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gather + sum unpermute for the MoE alltoall dispatcher on MUSA.

Megatron's unfused unpermute does
    out.scatter_add_(0, sorted_indices.unsqueeze(1).expand(-1, hidden), tokens)
which on MUSA first materializes the expanded int64 index ([T*topk, hidden],
~1 GB for 8192 tokens x top8 x 2048) and then runs a slow bf16 scatter; the
backward is a full-index gather. For Qwen3.6-35B-A3B that is ~0.46 s per step.

Without token dropping every token appears exactly topk times in
sorted_indices, so the combine is a row gather into [T, topk, H] (stable
argsort groups each token's copies) followed by a sum over topk. The sum is
done in fp32 and cast once, so the result differs from the bf16 atomic
scatter_add only by rounding (it is the more accurate of the two). The
backward is one index_select of the output grad.

Falls back to the original for probs, drop_and_pad, fused, non-MUSA tensors,
or when the row count is not a multiple of the token count.
"""

import torch

_PATCHED = False
_orig = None


class _GatherSumUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, sorted_indices, num_tokens):
        topk = tokens.size(0) // num_tokens
        order = torch.argsort(sorted_indices, stable=True)
        grouped = tokens.index_select(0, order).view(num_tokens, topk, tokens.size(1))
        ctx.save_for_backward(sorted_indices)
        return grouped.sum(dim=1, dtype=torch.float32).to(tokens.dtype)

    @staticmethod
    def backward(ctx, grad):
        (sorted_indices,) = ctx.saved_tensors
        return grad.index_select(0, sorted_indices), None, None


def unpermute_gather_sum(
    permuted_tokens,
    sorted_indices,
    restore_shape,
    probs=None,
    routing_map=None,
    fused=False,
    drop_and_pad=False,
    **kwargs,
):
    """Same contract as megatron's moe_utils.unpermute."""
    num_tokens = restore_shape[0]
    if (
        fused
        or drop_and_pad
        or probs is not None
        or kwargs
        or permuted_tokens.device.type != "musa"
        or num_tokens == 0
        or permuted_tokens.size(0) % num_tokens != 0
        or permuted_tokens.size(0) != sorted_indices.numel()
    ):
        return _orig(
            permuted_tokens,
            sorted_indices,
            restore_shape,
            probs=probs,
            routing_map=routing_map,
            fused=fused,
            drop_and_pad=drop_and_pad,
            **kwargs,
        )
    return _GatherSumUnpermute.apply(permuted_tokens, sorted_indices, num_tokens)


def apply_musa_moe_unpermute_patch():
    """Requires no token dropping (moe_expert_capacity_factor unset)."""
    global _PATCHED, _orig
    if _PATCHED:
        return
    from megatron.core.transformer.moe import moe_utils, token_dispatcher

    _orig = moe_utils.unpermute
    # token_dispatcher imports the function by name.
    token_dispatcher.unpermute = unpermute_gather_sum
    _PATCHED = True
