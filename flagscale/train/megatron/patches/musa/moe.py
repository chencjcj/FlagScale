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

"""MoE all-to-all token dispatcher optimizations for MUSA.

- ``apply_musa_moe_sort_chunks_patch``: replace split + cat over every
  ``(EP rank, local expert)`` chunk with a single ``index_select`` (bit-identical).
- ``apply_musa_moe_unpermute_patch``: replace ``scatter_add_`` in the unfused
  unpermute with a gather + fp32 sum over ``topk`` (requires dropless routing).
- ``apply_musa_moe_dedup_alltoall_patch`` (opt-in via
  ``FLAGSCALE_MUSA_MOE_DEDUP_A2A=1``): send each token once per destination EP
  rank instead of once per selected expert, with optional Triton CSR gather+sum
  via ``FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM=1``.
"""

import os

import numpy as np
import torch
import torch.distributed as dist

_SORT_CHUNKS_PATCHED = False
_UNPERMUTE_PATCHED = False
_DEDUP_PATCHED = False

_orig_sort_chunks = None
_orig_unpermute = None


def _is_rank_0():
    return int(os.environ.get("RANK", "0")) == 0


# ---------------------------------------------------------------------------
# 1. Gather-based sort_chunks_by_idxs (bit-identical)
# ---------------------------------------------------------------------------


def _row_permutation(split_sizes, sorted_idxs):
    sizes = np.asarray(split_sizes.tolist(), dtype=np.int64)
    order = np.asarray(sorted_idxs.tolist(), dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    out_sizes = sizes[order]
    total = int(out_sizes.sum())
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
    """Same contract as Megatron's ``sort_chunks_by_idxs`` (unfused path)."""
    if fused or input.device.type != "musa":
        return _orig_sort_chunks(input, split_sizes, sorted_idxs, probs=probs, fused=fused)
    perm, inv = _row_permutation(split_sizes, sorted_idxs)
    perm = _to_device(perm, input.device)
    inv = _to_device(inv, input.device)
    output = _GatherRows.apply(input, perm, inv)
    permuted_probs = _GatherRows.apply(probs, perm, inv) if probs is not None else None
    return output, permuted_probs


def apply_musa_moe_sort_chunks_patch():
    """Patch ``token_dispatcher.sort_chunks_by_idxs`` with a single ``index_select``."""
    global _SORT_CHUNKS_PATCHED, _orig_sort_chunks
    if _SORT_CHUNKS_PATCHED:
        return
    from megatron.core.transformer.moe import moe_utils, token_dispatcher

    _orig_sort_chunks = moe_utils.sort_chunks_by_idxs
    token_dispatcher.sort_chunks_by_idxs = sort_chunks_by_idxs_gather
    _SORT_CHUNKS_PATCHED = True
    if _is_rank_0():
        print("[FlagScale][MUSA] Patched MoE sort_chunks_by_idxs with index_select.", flush=True)


# ---------------------------------------------------------------------------
# 2. Gather + fp32-sum unpermute
# ---------------------------------------------------------------------------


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
    """Same contract as Megatron's ``moe_utils.unpermute``."""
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
        return _orig_unpermute(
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
    """Patch ``token_dispatcher.unpermute`` with gather + fp32 sum (dropless routing)."""
    global _UNPERMUTE_PATCHED, _orig_unpermute
    if _UNPERMUTE_PATCHED:
        return
    from megatron.core.transformer.moe import moe_utils, token_dispatcher

    _orig_unpermute = moe_utils.unpermute
    token_dispatcher.unpermute = unpermute_gather_sum
    _UNPERMUTE_PATCHED = True
    if _is_rank_0():
        print("[FlagScale][MUSA] Patched MoE unpermute with gather + fp32 sum.", flush=True)


# ---------------------------------------------------------------------------
# 3. Rank-deduplicated all-to-all MoE token dispatcher
# ---------------------------------------------------------------------------

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _gather_sum_kernel(x, order, offs, out, H, BH: tl.constexpr):
        r = tl.program_id(0)
        cols = tl.program_id(1) * BH + tl.arange(0, BH)
        m = cols < H
        s = tl.load(offs + r)
        e = tl.load(offs + r + 1)
        acc = tl.zeros([BH], dtype=tl.float32)
        for i in range(s, e):
            j = tl.load(order + i).to(tl.int64)
            acc += tl.load(x + j * H + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(out + r.to(tl.int64) * H + cols, acc.to(out.dtype.element_ty), mask=m)
except Exception:
    _triton = None


def _csr(idx, n):
    """(order, offsets): rows of idx grouped by value, cached on idx."""
    c = getattr(idx, "_fs_csr", None)
    if c is None or c[0] != n:
        order = torch.argsort(idx, stable=True)
        offs = torch.zeros(n + 1, dtype=torch.long, device=idx.device)
        torch.cumsum(torch.bincount(idx, minlength=n), 0, out=offs[1:])
        c = (n, order, offs)
        idx._fs_csr = c
    return c[1], c[2]


def _gather_sum(x, idx, n, csr=None):
    order, offs = csr if csr is not None else _csr(idx, n)
    x = x.contiguous()
    H = x.shape[1:].numel()
    out = torch.empty(n, *x.shape[1:], dtype=x.dtype, device=x.device)
    if n:
        BH = 1024
        _gather_sum_kernel[(n, (H + BH - 1) // BH)](x, order, offs, out, H, BH=BH, num_warps=4)
    return out


class _ExpandRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx):
        ctx.n = x.size(0)
        ctx.csr = _csr(idx, ctx.n)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad):
        return _gather_sum(grad, None, ctx.n, ctx.csr), None


class _SumRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, n):
        ctx.save_for_backward(idx)
        return _gather_sum(x, idx, n)

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        return grad.index_select(0, idx), None, None


def _true_positions(mask_2d, count):
    """Flat indices of True entries of a 2D bool tensor in row-major order, without a sync."""
    flat = mask_2d.reshape(-1)
    order = torch.argsort(flat.to(torch.int8), descending=True, stable=True)
    return order[:count]


def _make_dedup_dispatcher(base_cls, all_to_all, cur_platform, use_gather_sum: bool):
    def _expand_rows(x, idx):
        if use_gather_sum:
            return _ExpandRows.apply(x, idx)
        return x.index_select(0, idx)

    def _sum_rows(x, idx, n):
        if use_gather_sum:
            return _SumRows.apply(x, idx, n)
        return torch.zeros(n, *x.shape[1:], dtype=x.dtype, device=x.device).index_add(0, idx, x)

    class MoEAlltoAllDedupTokenDispatcher(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cfg = self.config
            self._dedup = (
                self.tp_size == 1
                and self.ep_size > 1
                and not self.drop_and_pad
                and not cfg.moe_permute_fusion
                and cfg.moe_expert_capacity_factor is None
                and not getattr(cfg, "moe_router_padding_for_quantization", False)
                and not getattr(cfg, "moe_router_padding_for_fp8", False)
            )

        def dispatch_preprocess(self, hidden_states, routing_map, probs):
            if not self._dedup:
                return super().dispatch_preprocess(hidden_states, routing_map, probs)
            self.hidden_shape = hidden_states.shape
            self.probs = probs
            self.routing_map = routing_map
            hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
            self.hidden_shape_before_permute = hidden_states.shape
            T = routing_map.size(0)
            R, L = self.ep_size, self.num_local_experts

            rmap3 = routing_map.view(T, R, L)
            rank_map = rmap3.any(dim=-1)  # [T, R]
            counts = torch.cat([routing_map.sum(dim=0), rank_map.sum(dim=0)]).long()
            gathered = torch.empty(R, counts.numel(), dtype=counts.dtype, device=counts.device)
            dist.all_gather_into_tensor(gathered, counts, group=self.ep_group)
            lo = self.local_expert_indices[0]
            tokens_per_expert = gathered[:, lo : lo + L].sum(dim=0)
            input_splits = counts[self.num_experts :]
            output_splits = gathered[:, self.num_experts + self.ep_rank]

            rank_map_rt = rank_map.T.contiguous()
            order = torch.argsort(
                rank_map_rt.reshape(-1).to(torch.int8), descending=True, stable=True
            )

            stream = self.cuda_dtoh_stream
            stream.wait_stream(cur_platform.current_stream())
            with cur_platform.stream(stream):
                host = torch.cat([tokens_per_expert, input_splits, output_splits]).to(
                    "cpu", non_blocking=True
                )
            event = stream.record_event()
            event.synchronize()
            host = host.tolist()
            self.tokens_per_expert = torch.tensor(host[:L], dtype=torch.long)
            self.input_splits = host[L : L + R]
            self.output_splits = host[L + R :]
            n_send = sum(self.input_splits)

            sel = order[:n_send]
            token_idx = sel % T
            self._send_token_idx = token_idx
            send_tokens = _expand_rows(hidden_states, token_idx)
            meta_rows = token_idx * R + sel // T
            meta_mask = rmap3.reshape(T * R, L).index_select(0, meta_rows)
            send_probs = probs.reshape(T * R, L).index_select(0, meta_rows)
            self._send_mask = meta_mask.to(torch.uint8)
            return send_tokens, send_probs

        def token_dispatch(self, permutated_local_input_tokens, permuted_probs):
            if not self._dedup:
                return super().token_dispatch(permutated_local_input_tokens, permuted_probs)
            if self.shared_experts is not None:
                self.shared_experts.wait_current_stream()
            recv_tokens = all_to_all(
                self.ep_group,
                permutated_local_input_tokens,
                self.output_splits,
                self.input_splits,
                use_nccl_stream=self.use_nccl_stream,
            )
            if self.shared_experts is not None:
                self.shared_experts.linear_fc1_forward_and_act(recv_tokens)
            recv_probs = all_to_all(
                self.ep_group,
                permuted_probs,
                self.output_splits,
                self.input_splits,
                use_nccl_stream=self.use_nccl_stream,
            )
            n_recv = sum(self.output_splits)
            recv_mask = torch.empty(
                n_recv, self.num_local_experts, dtype=torch.uint8, device=self._send_mask.device
            )
            dist.all_to_all_single(
                recv_mask, self._send_mask, self.output_splits, self.input_splits, group=self.ep_group
            )
            self._recv_mask = recv_mask
            self._send_mask = None
            return recv_tokens, recv_probs

        def dispatch_postprocess(self, global_input_tokens, global_probs):
            if not self._dedup:
                return super().dispatch_postprocess(global_input_tokens, global_probs)
            n_recv = global_input_tokens.size(0)
            n_exp = int(self.tokens_per_expert.sum())
            flat = _true_positions(self._recv_mask.T.contiguous().bool(), n_exp)
            self._recv_row_idx = flat % n_recv
            self._n_recv = n_recv
            self._recv_mask = None
            expert_tokens = _expand_rows(global_input_tokens, self._recv_row_idx)
            expert_probs = global_probs.T.contiguous().view(-1).index_select(0, flat)
            tokens_per_expert = self.tokens_per_expert
            self.tokens_per_expert = None
            return expert_tokens, tokens_per_expert, expert_probs

        def combine_preprocess(self, hidden_states):
            if not self._dedup:
                return super().combine_preprocess(hidden_states)
            out = _sum_rows(hidden_states, self._recv_row_idx, self._n_recv)
            self._recv_row_idx = None
            return out

        def token_combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
            if not self._dedup:
                return super().token_combine(hidden_states, async_finish, allocate_on_comm_stream)
            if self.shared_experts is not None:
                self.shared_experts.wait_current_stream()
            out = all_to_all(
                self.ep_group,
                hidden_states,
                self.input_splits,
                self.output_splits,
                use_nccl_stream=self.use_nccl_stream,
            )
            if self.shared_experts is not None:
                self.shared_experts.linear_fc2_forward(out)
                self.shared_experts.post_forward_comm()
            return out

        def combine_postprocess(self, permutated_local_input_tokens):
            if not self._dedup:
                return super().combine_postprocess(permutated_local_input_tokens)
            output = _sum_rows(
                permutated_local_input_tokens,
                self._send_token_idx,
                self.hidden_shape_before_permute[0],
            )
            self._send_token_idx = None
            output = output.view(self.hidden_shape)
            if self.shared_experts is not None:
                output += self.shared_experts.get_output()
            return output

    return MoEAlltoAllDedupTokenDispatcher


def apply_musa_moe_dedup_alltoall_patch(use_gather_sum: bool = False):
    """Patch ``MoEAlltoAllTokenDispatcher`` with rank-deduplicated all-to-all."""
    global _DEDUP_PATCHED
    if _DEDUP_PATCHED:
        return
    if use_gather_sum and _triton is None:
        use_gather_sum = False
    from megatron.core.tensor_parallel.mappings import all_to_all
    from megatron.core.transformer.moe import moe_layer, token_dispatcher
    from megatron.plugin.platform import get_platform

    cls = _make_dedup_dispatcher(
        token_dispatcher.MoEAlltoAllTokenDispatcher,
        all_to_all,
        get_platform(),
        use_gather_sum=use_gather_sum,
    )
    moe_layer.MoEAlltoAllTokenDispatcher = cls
    _DEDUP_PATCHED = True
    if _is_rank_0():
        print(
            f"[FlagScale][MUSA] Using rank-deduplicated alltoall MoE dispatcher "
            f"(gather_sum={use_gather_sum}).",
            flush=True,
        )
