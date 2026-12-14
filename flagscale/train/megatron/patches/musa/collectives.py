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

"""MUSA collective communication patches (flagcx / MCCL).

- ``apply_musa_uneven_reduce_scatter_patch``: pad uneven splits to equal size
  so ``reduce_scatter_tensor`` works on flagcx (used by MoE expert TP > 1).
- ``apply_musa_eager_comm_init_patch`` (opt-in via ``FLAGSCALE_MUSA_EAGER_COMM_INIT=1``):
  warm every model-parallel communicator right after group setup before device
  memory fills up.
- ``apply_musa_serial_tp_comm_patch`` (opt-in via ``FLAGSCALE_MUSA_SERIAL_TP_COMM=1``):
  force ``async_op=False`` on MT-TE TP collectives to avoid SM contention with
  persistent mublas GEMMs on MTT S5000.
"""

import os

import torch

_UNEVEN_RS_PATCHED = False
_EAGER_COMM_PATCHED = False
_SERIAL_TP_PATCHED = False


def _is_rank_0():
    return int(os.environ.get("RANK", "0")) == 0


# ---------------------------------------------------------------------------
# Uneven reduce-scatter (flagcx)
# ---------------------------------------------------------------------------


def _make_uneven_reduce_scatter(orig):
    def _reduce_scatter_along_first_dim(
        input_, group, input_split_sizes=None, use_global_buffer=False
    ):
        if input_split_sizes is None or group is None or group.size() == 1:
            return orig(input_, group, input_split_sizes, use_global_buffer)
        world_size, rank = group.size(), group.rank()
        max_split = max(input_split_sizes)
        tail = input_.shape[1:]
        padded = input_.new_zeros((world_size * max_split,) + tuple(tail))
        offset = 0
        for r, size in enumerate(input_split_sizes):
            if size:
                padded[r * max_split : r * max_split + size].copy_(input_[offset : offset + size])
            offset += size
        output = input_.new_empty((max_split,) + tuple(tail))
        torch.distributed.reduce_scatter_tensor(output, padded, group=group)
        return output[: input_split_sizes[rank]]

    return _reduce_scatter_along_first_dim


def apply_musa_uneven_reduce_scatter_patch():
    """Replace Megatron's uneven-split reduce-scatter with a padded equal-size one. Idempotent."""
    global _UNEVEN_RS_PATCHED
    if _UNEVEN_RS_PATCHED:
        return
    import megatron.core.tensor_parallel.mappings as mappings

    mappings._reduce_scatter_along_first_dim = _make_uneven_reduce_scatter(
        mappings._reduce_scatter_along_first_dim
    )
    _UNEVEN_RS_PATCHED = True
    if _is_rank_0():
        print(
            "[FlagScale][MUSA] Patched uneven reduce-scatter (pad to equal size) for flagcx.",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Eager communicator initialization (MCCL)
# ---------------------------------------------------------------------------


def _warm_groups():
    from megatron.core import parallel_state as ps
    from megatron.plugin.platform import get_platform

    platform = get_platform()
    dev_idx = (
        torch.musa.current_device() if hasattr(torch, "musa") else torch.cuda.current_device()
    )
    t = torch.zeros(1, device=torch.device(platform.device_name(), dev_idx))
    seen = set()
    warmed = 0
    for name in sorted(vars(ps)):
        group = getattr(ps, name)
        if not isinstance(group, torch.distributed.ProcessGroup) or "GLOO" in name:
            continue
        if torch.distributed.get_backend(group) == "gloo" or id(group) in seen:
            continue
        seen.add(id(group))
        torch.distributed.all_reduce(t, group=group)
        warmed += 1
    torch.distributed.all_reduce(t)
    # Pipeline p2p: MCCL connects send/recv channels and allocates their buffers
    # lazily. Exchange with both ring neighbours as the interleaved schedule does.
    if ps.get_pipeline_model_parallel_world_size() > 1:
        group = ps.get_pipeline_model_parallel_group()
        nxt = ps.get_pipeline_model_parallel_next_rank()
        prv = ps.get_pipeline_model_parallel_prev_rank()
        bufs = [torch.zeros(1, device=t.device) for _ in range(2)]
        ops = [
            torch.distributed.P2POp(torch.distributed.isend, t, nxt, group),
            torch.distributed.P2POp(torch.distributed.irecv, bufs[0], prv, group),
            torch.distributed.P2POp(torch.distributed.isend, t, prv, group),
            torch.distributed.P2POp(torch.distributed.irecv, bufs[1], nxt, group),
        ]
        for req in torch.distributed.batch_isend_irecv(ops):
            req.wait()
        warmed += 1
    t.cpu()  # wait for the collectives
    if torch.distributed.get_rank() == 0:
        print(
            f"[FlagScale][MUSA] Eager communicator init: warmed {warmed} process groups.",
            flush=True,
        )


def apply_musa_eager_comm_init_patch():
    """Warm all model-parallel communicators right after ``initialize_model_parallel``."""
    global _EAGER_COMM_PATCHED
    if _EAGER_COMM_PATCHED:
        return
    from megatron.core import parallel_state as ps

    orig = ps.initialize_model_parallel

    def initialize_model_parallel(*args, **kwargs):
        out = orig(*args, **kwargs)
        _warm_groups()
        return out

    ps.initialize_model_parallel = initialize_model_parallel
    _EAGER_COMM_PATCHED = True


# ---------------------------------------------------------------------------
# Serialized TP collectives (avoid SM contention with mublas GEMMs on S5000)
# ---------------------------------------------------------------------------


def apply_musa_serial_tp_comm_patch():
    """Force ``async_op=False`` on TE's TP collectives so they don't contend with GEMMs."""
    global _SERIAL_TP_PATCHED
    if _SERIAL_TP_PATCHED:
        return

    import transformer_engine.pytorch.distributed as te_dist
    import transformer_engine.pytorch.module.layernorm_linear as te_lnl
    import transformer_engine.pytorch.module.layernorm_mlp as te_lnm
    import transformer_engine.pytorch.module.linear as te_lin

    def _wrap_sync(fn):
        def _sync_fn(*args, **kwargs):
            kwargs["async_op"] = False
            return fn(*args, **kwargs)

        return _sync_fn

    for name in ("gather_along_first_dim", "reduce_scatter_along_first_dim", "allreduce"):
        orig = getattr(te_dist, name, None)
        if orig is None:
            continue
        wrapped = _wrap_sync(orig)
        setattr(te_dist, name, wrapped)
        for mod in (te_lnl, te_lnm, te_lin):
            if hasattr(mod, name):
                setattr(mod, name, wrapped)

    _SERIAL_TP_PATCHED = True
    if _is_rank_0():
        print("[FlagScale][MUSA] Serialized TE TP collectives.", flush=True)
