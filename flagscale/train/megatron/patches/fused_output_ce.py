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

"""Fused output projection + vocab-parallel cross entropy in row chunks (opt-in).

Enable with ``FLAGSCALE_FUSED_OUTPUT_CE=1``; rows per chunk via
``FLAGSCALE_FUSED_OUTPUT_CE_ROWS`` (default 2048).

The full ``[tokens, vocab / tp]`` logits are never materialized: forward computes
``h_chunk @ W^T`` and the triton CE statistics chunk by chunk and keeps only the
fp32 global row max / sum-exp; backward recomputes each logits chunk, turns it
into the CE grad in place and accumulates ``dh`` / ``dW`` (fp32). At seq 32768,
TP1 this replaces a 16 GB logits tensor (plus its grad) with one ~1 GB chunk, at
the cost of one extra output-layer GEMM in backward.

Hooked through GPTModel._postprocess's ``output_processor`` argument, so it only
replaces the main LM head loss (training, labels given, no MuP logit scaling);
MTP heads keep their own path.
"""

import os

import torch
import torch.distributed as dist
import triton

_PATCHED = False


class _FusedOutputCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, tp_group, rows):
        from flagscale.train.megatron.patches.triton_cross_entropy import _BLOCK, _ce_fwd_kernel

        n, v = hidden.size(0), weight.size(0)
        tp_rank = tp_group.rank() if tp_group is not None else 0
        vocab_start = tp_rank * v
        dev = hidden.device
        gmax = torch.empty(n, dtype=torch.float32, device=dev)
        gsum = torch.empty(n, dtype=torch.float32, device=dev)
        loss = torch.empty(n, dtype=torch.float32, device=dev)
        tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        for s in range(0, n, rows):
            e = min(n, s + rows)
            logits = hidden[s:e] @ weight.t()
            m = e - s
            lmax = torch.empty(m, dtype=torch.float32, device=dev)
            lsum = torch.empty(m, dtype=torch.float32, device=dev)
            pred = torch.empty(m, dtype=torch.float32, device=dev)
            _ce_fwd_kernel[(m,)](
                logits, target[s:e], lmax, lsum, pred, logits.stride(0), v, vocab_start,
                BLOCK=_BLOCK, num_warps=8,
            )
            del logits
            mx = lmax.clone()
            if tp_size > 1:
                dist.all_reduce(mx, op=dist.ReduceOp.MAX, group=tp_group)
            ps = torch.stack([torch.nan_to_num(pred - mx, nan=0.0), lsum * torch.exp(lmax - mx)])
            if tp_size > 1:
                dist.all_reduce(ps, op=dist.ReduceOp.SUM, group=tp_group)
            gmax[s:e] = mx
            gsum[s:e] = ps[1]
            loss[s:e] = torch.log(ps[1]) - ps[0]
        ctx.save_for_backward(hidden, weight, target, gmax, gsum)
        ctx.rows, ctx.vocab_start = rows, vocab_start
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        from flagscale.train.megatron.patches.triton_cross_entropy import _BLOCK, _ce_bwd_kernel

        hidden, weight, target, gmax, gsum = ctx.saved_tensors
        n, v = hidden.size(0), weight.size(0)
        grad_loss = grad_loss.contiguous()
        dh = torch.empty_like(hidden)
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        for s in range(0, n, ctx.rows):
            e = min(n, s + ctx.rows)
            logits = hidden[s:e] @ weight.t()
            _ce_bwd_kernel[(e - s, triton.cdiv(v, _BLOCK))](
                logits, logits, target[s:e], gmax[s:e], gsum[s:e], grad_loss[s:e],
                logits.stride(0), v, ctx.vocab_start, BLOCK=_BLOCK, num_warps=8,
            )
            torch.matmul(logits, weight, out=dh[s:e])
            dw.add_(logits.t() @ hidden[s:e])
            del logits
        return dh, dw.to(weight.dtype), None, None, None


def _fused_output_ce_processor(
    hidden_states, output_layer, output_weight, labels, compute_language_model_loss, config, **_
):
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    weight = output_weight if output_weight is not None else output_layer.weight
    tp_group = getattr(output_layer, "tp_group", None)
    if getattr(output_layer, "sequence_parallel", False):
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=True, group=tp_group
        )
    s, b, h = hidden_states.shape
    rows = int(os.environ.get("FLAGSCALE_FUSED_OUTPUT_CE_ROWS", "2048"))
    # [b, s] -> [s, b] flattened like the hidden rows
    target = labels.transpose(0, 1).reshape(-1).contiguous()
    loss = _FusedOutputCE.apply(
        hidden_states.reshape(s * b, h), weight, target, tp_group, rows
    )
    return loss.view(s, b).transpose(0, 1).contiguous()


def apply_fused_output_ce_patch():
    global _PATCHED
    if _PATCHED or os.environ.get("FLAGSCALE_FUSED_OUTPUT_CE", "0") != "1":
        return
    from megatron.core.models.gpt.gpt_model import GPTModel

    orig = GPTModel._postprocess

    def _postprocess(self, *args, **kwargs):
        if (
            kwargs.get("labels") is not None
            and kwargs.get("output_processor") is None
            and kwargs.get("inference_context") is None
            and self.training
            and not getattr(self.config, "use_mup", False)
        ):
            kwargs["output_processor"] = _fused_output_ce_processor
        return orig(self, *args, **kwargs)

    GPTModel._postprocess = _postprocess
    _PATCHED = True
