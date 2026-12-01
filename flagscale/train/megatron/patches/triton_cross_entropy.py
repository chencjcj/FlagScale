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

"""Triton vocab-parallel cross entropy (forward + backward) for MUSA.

Same contract and memory profile as patches/chunked_cross_entropy.py (saves
only the bf16 logits plus two fp32 values per token), but each pass is one
kernel: forward reads the logits once (online max / sum-exp in fp32), backward
reads them once and writes the bf16 grad. The chunked torch version makes ~5
fp32 passes in forward and ~7 in backward.

Collectives match the native version's order (one MAX all-reduce, then one SUM
all-reduce of [predicted_logit, sum_exp]), so TP ranks issue the same sequence.
Results equal the fp32 reference up to fp32 summation order.

Enable with ``FLAGSCALE_TRITON_CE=1`` (implies the chunked CE hook; only for
``cross_entropy_fusion_impl=native``).
"""

import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

_PATCHED = False
_BLOCK = 4096
_INPLACE_GRAD = os.environ.get("FLAGSCALE_TRITON_CE_INPLACE", "0") == "1"


@triton.jit
def _ce_fwd_kernel(
    logits_ptr, target_ptr, max_ptr, sum_ptr, pred_ptr, stride, n_cols, vocab_start,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * stride
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for off in range(0, n_cols, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, x)
        # lanes still at -inf contribute 0; avoid (-inf) - (-inf)
        s = s * tl.where(m_new == float("-inf"), 0.0, tl.exp(m - m_new)) + tl.where(
            x == float("-inf"), 0.0, tl.exp(x - m_new)
        )
        m = m_new
    row_max = tl.max(m, axis=0)
    row_sum = tl.sum(tl.where(m == float("-inf"), 0.0, s * tl.exp(m - row_max)), axis=0)
    t = tl.load(target_ptr + row) - vocab_start
    in_range = (t >= 0) & (t < n_cols)
    pred = tl.load(base + tl.where(in_range, t, 0)).to(tl.float32)
    tl.store(max_ptr + row, row_max)
    tl.store(sum_ptr + row, row_sum)
    tl.store(pred_ptr + row, tl.where(in_range, pred, float("nan")))


@triton.jit
def _ce_bwd_kernel(
    logits_ptr, grad_in_ptr, target_ptr, max_ptr, sum_ptr, gout_ptr, stride, n_cols, vocab_start,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(logits_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    mx = tl.load(max_ptr + row)
    inv_sum = 1.0 / tl.load(sum_ptr + row)
    g = tl.load(gout_ptr + row).to(tl.float32)
    t = tl.load(target_ptr + row) - vocab_start
    p = tl.exp(x - mx) * inv_sum
    p = p - tl.where(cols == t, 1.0, 0.0)
    tl.store(grad_in_ptr + row * stride + cols, (p * g).to(grad_in_ptr.dtype.element_ty), mask=mask)


class _TritonVocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group):
        v = vocab_parallel_logits.size(-1)
        logits_2d = vocab_parallel_logits.reshape(-1, v)
        if logits_2d.stride(-1) != 1:
            logits_2d = logits_2d.contiguous()
        target_1d = target.reshape(-1).contiguous()
        n = logits_2d.size(0)
        vocab_start = tp_group.rank() * v
        dev = logits_2d.device

        local_max = torch.empty(n, dtype=torch.float32, device=dev)
        local_sum = torch.empty(n, dtype=torch.float32, device=dev)
        pred = torch.empty(n, dtype=torch.float32, device=dev)
        _ce_fwd_kernel[(n,)](
            logits_2d, target_1d, local_max, local_sum, pred, logits_2d.stride(0), v, vocab_start,
            BLOCK=_BLOCK, num_warps=8,
        )
        global_max = local_max.clone()
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
        pred_sum = torch.stack(
            [torch.nan_to_num(pred - global_max, nan=0.0), local_sum * torch.exp(local_max - global_max)]
        )
        dist.all_reduce(pred_sum, op=dist.ReduceOp.SUM, group=tp_group)
        predicted_logits, sum_exp_logits = pred_sum[0], pred_sum[1]
        loss = torch.log(sum_exp_logits) - predicted_logits

        ctx.shape = vocab_parallel_logits.shape
        ctx.vocab_start = vocab_start
        ctx.save_for_backward(logits_2d, target_1d, global_max, sum_exp_logits)
        return loss.view_as(target)

    @staticmethod
    def backward(ctx, grad_output):
        logits_2d, target_1d, global_max, sum_exp = ctx.saved_tensors
        n, v = logits_2d.shape
        grad_1d = grad_output.reshape(-1).contiguous()
        # Each program reads its logits block before writing the same block, so
        # the grad can overwrite the saved logits (opt-in; saves one logits-sized
        # buffer, e.g. 15 GiB at TP4 mbs4 seq32k). Only valid when nothing else
        # reads the logits after the loss backward.
        grad_input = logits_2d if _INPLACE_GRAD else torch.empty_like(logits_2d)
        _ce_bwd_kernel[(n, triton.cdiv(v, _BLOCK))](
            logits_2d, grad_input, target_1d, global_max, sum_exp, grad_1d, logits_2d.stride(0), v,
            ctx.vocab_start, BLOCK=_BLOCK, num_warps=8,
        )
        return grad_input.view(ctx.shape), None, None


def triton_vocab_parallel_cross_entropy(vocab_parallel_logits, target, tp_group):
    """Same contract as megatron's fused_vocab_parallel_cross_entropy."""
    return _TritonVocabParallelCrossEntropy.apply(vocab_parallel_logits, target, tp_group)


def apply_triton_cross_entropy_patch():
    global _PATCHED
    if _PATCHED:
        return
    from megatron.core.models.common.language_module import language_module

    language_module.fused_vocab_parallel_cross_entropy = triton_vocab_parallel_cross_entropy
    _PATCHED = True
