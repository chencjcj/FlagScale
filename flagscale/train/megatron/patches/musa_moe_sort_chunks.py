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

"""Gather-based sort_chunks_by_idxs for the MoE alltoall dispatcher on MUSA.

The unfused Megatron version splits the tokens into ep_size * num_local_experts
chunks and concatenates them in a new order. On MUSA one torch.cat over a few
hundred chunks becomes dozens of small concat kernels (forward and again in
SplitWithSizesBackward), about 30% of all kernel launches per step for
Qwen3.6-35B-A3B. The TE fused kernel (moe_permute_fusion) is slower on MT-TE.

Here the row permutation is built on the CPU from the (already host-side)
split sizes and applied with one index_select; the backward applies the
inverse permutation the same way. Both are pure row copies, so outputs and
gradients are bit-identical to the split/cat version.
"""

import numpy as np
import torch

_PATCHED = False


def _row_permutation(split_sizes, sorted_idxs):
    sizes = np.asarray(split_sizes.tolist(), dtype=np.int64)
    order = np.asarray(sorted_idxs.tolist(), dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    out_sizes = sizes[order]
    total = int(out_sizes.sum())
    # Row r of the output belongs to chunk order[k]; its source row is
    # starts[order[k]] + (r - out_starts[k]).
    out_starts = np.concatenate(([0], np.cumsum(out_sizes)[:-1]))
    perm = np.repeat(starts[order] - out_starts, out_sizes) + np.arange(total, dtype=np.int64)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(total, dtype=np.int64)
    return perm, inv


def _to_device(arr, device):
    return torch.from_numpy(arr).pin_memory().to(device, non_blocking=True)


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, perm)

    @staticmethod
    def backward(ctx, grad):
        (inv,) = ctx.saved_tensors
        return grad.index_select(0, inv), None, None


def sort_chunks_by_idxs_gather(input, split_sizes, sorted_idxs, probs=None, fused=False):
    """Same contract as megatron's sort_chunks_by_idxs (unfused path)."""
    if fused or input.device.type != "musa":
        return _orig(input, split_sizes, sorted_idxs, probs=probs, fused=fused)
    perm, inv = _row_permutation(split_sizes, sorted_idxs)
    perm = _to_device(perm, input.device)
    inv = _to_device(inv, input.device)
    output = _GatherRows.apply(input, perm, inv)
    permuted_probs = _GatherRows.apply(probs, perm, inv) if probs is not None else None
    return output, permuted_probs


_orig = None


def apply_musa_moe_sort_chunks_patch():
    global _PATCHED, _orig
    if _PATCHED:
        return
    from megatron.core.transformer.moe import moe_utils, token_dispatcher

    _orig = moe_utils.sort_chunks_by_idxs
    # token_dispatcher imports the function by name.
    token_dispatcher.sort_chunks_by_idxs = sort_chunks_by_idxs_gather
    _PATCHED = True
