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

"""Rank-deduplicated alltoall MoE token dispatcher (opt-in, FLAGSCALE_MOE_DEDUP_A2A=1).

Megatron's alltoall dispatcher sends one copy of a token per selected expert
(topk copies). When several of a token's experts live on the same EP rank the
same hidden vector crosses the link several times. With 256 experts on 8 ranks
and top-8 routing a token reaches ~5.3 distinct ranks, so ~1/3 of the dispatch
and combine bytes are duplicates.

This dispatcher sends each token once per destination rank, together with its
[num_local_experts] routing mask and probs (bytes per row: 2*H for the hidden
vs 5*num_local_experts for the metadata). The destination expands the received
rows to its experts with a stable expert-major order: per expert, source rank
ascending, then source token order, which is exactly the order Megatron's
permute + sort_chunks produce. So the grouped-GEMM inputs and probs are the
same rows in the same order as before.

Combine reverses it: expert outputs (already prob-weighted inside the experts)
are summed per received row, sent back, and summed per token over ranks, both
with index_add in the activation dtype like Megatron's unfused unpermute
(scatter_add in bf16). Megatron sums the topk copies in one pass, so results
differ only by bf16 summation order/rounding.

Scope: dropless routing, expert TP == TP == 1, ep_size > 1, unfused permute,
no router padding. Other settings fall back to the stock dispatcher.
"""

import os

import torch
import torch.distributed as dist

_PATCHED = False


# Opt-in (FLAGSCALE_MOE_DEDUP_GATHER_SUM=1): do the row sums (combine forward and
# the backward of the row expansion) as a CSR gather + fp32 sum in one triton
# kernel instead of index_add, which is slow on MUSA (~2.7 s/step at seq 32k).
# Not bit-identical: sums accumulate in fp32 and round once.
_GATHER_SUM = os.environ.get("FLAGSCALE_MOE_DEDUP_GATHER_SUM", "0") == "1"
if _GATHER_SUM:
    import triton
    import triton.language as tl

    @triton.jit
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
    def backward(ctx, g):
        return _gather_sum(g, None, ctx.n, ctx.csr), None


class _SumRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, n):
        ctx.save_for_backward(idx)
        return _gather_sum(x, idx, n)

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        return g.index_select(0, idx), None, None


def _expand_rows(x, idx):
    """x[idx] (rows may repeat); autograd sums repeated rows with index_add."""
    if _GATHER_SUM:
        return _ExpandRows.apply(x, idx)
    return x.index_select(0, idx)


def _sum_rows(x, idx, n):
    """out[r] = sum_{i: idx[i] == r} x[i] (index_add in x.dtype, as Megatron's unpermute)."""
    if _GATHER_SUM:
        return _SumRows.apply(x, idx, n)
    return torch.zeros(n, *x.shape[1:], dtype=x.dtype, device=x.device).index_add(0, idx, x)


def _true_positions(mask_2d, count):
    """Flat indices of True entries of a 2D bool tensor in row-major order, without a sync.

    ``count`` is the (host-side) number of True entries.
    """
    flat = mask_2d.reshape(-1)
    order = torch.argsort(flat.to(torch.int8), descending=True, stable=True)
    return order[:count]


_STATS = None
_N_DISPATCHERS = 0
if os.environ.get("FLAGSCALE_MOE_LOAD_STATS_DIR"):
    import atexit

    _STATS = []

    def _dump_stats():
        r = dist.get_rank() if dist.is_initialized() else 0
        d = os.environ["FLAGSCALE_MOE_LOAD_STATS_DIR"]
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"rank{r}.txt"), "w") as f:
            for row in _STATS:
                f.write(" ".join(map(str, row)) + "\n")

    atexit.register(_dump_stats)


def _make_dedup_dispatcher(base_cls, all_to_all, cur_platform):
    class MoEAlltoAllDedupTokenDispatcher(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cfg = self.config
            global _N_DISPATCHERS
            self._stats_id = _N_DISPATCHERS
            _N_DISPATCHERS += 1
            self._dedup = (
                self.tp_size == 1
                and self.ep_size > 1
                and not self.drop_and_pad
                and not cfg.moe_permute_fusion
                and cfg.moe_expert_capacity_factor is None
                and not getattr(cfg, "moe_router_padding_for_quantization", False)
                and not getattr(cfg, "moe_router_padding_for_fp8", False)
            )

        # ---------------- dispatch ----------------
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
            # One small allgather: per-expert counts (for tokens_per_expert) and
            # per-destination-rank row counts (for the alltoall splits).
            counts = torch.cat([routing_map.sum(dim=0), rank_map.sum(dim=0)]).long()
            gathered = torch.empty(R, counts.numel(), dtype=counts.dtype, device=counts.device)
            dist.all_gather_into_tensor(gathered, counts, group=self.ep_group)
            lo = self.local_expert_indices[0]
            tokens_per_expert = gathered[:, lo : lo + L].sum(dim=0)
            input_splits = counts[self.num_experts :]
            output_splits = gathered[:, self.num_experts + self.ep_rank]

            # Rank-major send order over the [R, T] (rank, token) grid, built without
            # a host sync; sliced once the counts are on the host.
            rank_map_rt = rank_map.T.contiguous()
            order = torch.argsort(rank_map_rt.reshape(-1).to(torch.int8), descending=True, stable=True)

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
            if _STATS is not None:
                if os.environ.get("FLAGSCALE_MOE_LOAD_STATS_EXPERTS") and self.ep_rank == 0:
                    _STATS.append([self._stats_id] + gathered[:, : self.num_experts].sum(0).tolist())
                else:
                    _STATS.append((n_send, sum(self.output_splits), max(host[:L]), sum(host[:L])))

            sel = order[:n_send]  # flat (rank, token) ids, rank-major
            token_idx = sel % T
            self._send_token_idx = token_idx
            send_tokens = _expand_rows(hidden_states, token_idx)
            # Per sent row: its destination's local expert mask and probs. Rows of the
            # [T * R, L] view are (token, rank), so no transposed copy is needed.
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
                self.ep_group, permutated_local_input_tokens, self.output_splits, self.input_splits,
                use_nccl_stream=self.use_nccl_stream,
            )
            if self.shared_experts is not None:
                self.shared_experts.linear_fc1_forward_and_act(recv_tokens)
            recv_probs = all_to_all(
                self.ep_group, permuted_probs, self.output_splits, self.input_splits,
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
            # Expert-major, stable: per local expert, received rows in order
            # (= source rank, then source token order), as permute+sort_chunks.
            flat = _true_positions(self._recv_mask.T.contiguous().bool(), n_exp)
            self._recv_row_idx = flat % n_recv
            self._n_recv = n_recv
            self._recv_mask = None
            expert_tokens = _expand_rows(global_input_tokens, self._recv_row_idx)
            expert_probs = global_probs.T.contiguous().view(-1).index_select(0, flat)
            tokens_per_expert = self.tokens_per_expert
            self.tokens_per_expert = None
            return expert_tokens, tokens_per_expert, expert_probs

        # ---------------- combine ----------------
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
                self.ep_group, hidden_states, self.input_splits, self.output_splits,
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
                permutated_local_input_tokens, self._send_token_idx, self.hidden_shape_before_permute[0]
            )
            self._send_token_idx = None
            output = output.view(self.hidden_shape)
            if self.shared_experts is not None:
                output += self.shared_experts.get_output()
            return output

    return MoEAlltoAllDedupTokenDispatcher


def apply_moe_dedup_alltoall_patch():
    global _PATCHED
    if _PATCHED or os.environ.get("FLAGSCALE_MOE_DEDUP_A2A", "0") != "1":
        return
    from megatron.core.tensor_parallel.mappings import all_to_all
    from megatron.core.transformer.moe import moe_layer, token_dispatcher
    from megatron.plugin.platform import get_platform

    cls = _make_dedup_dispatcher(
        token_dispatcher.MoEAlltoAllTokenDispatcher, all_to_all, get_platform()
    )
    # MoELayer imports the class by name.
    moe_layer.MoEAlltoAllTokenDispatcher = cls
    _PATCHED = True
    print("[FlagScale] Using rank-deduplicated alltoall MoE token dispatcher.")
