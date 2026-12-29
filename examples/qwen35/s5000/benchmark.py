# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Process-local benchmark integration. Never imported by the normal training entrypoint."""

import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from . import sampling


def validate(args) -> None:
    """Reject unsupported modes before creating groups or touching model parameters."""
    expected = {
        "world_size": 64,
        "tensor_model_parallel_size": 4,
        "pipeline_model_parallel_size": 2,
        "expert_model_parallel_size": 8,
        "expert_tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "data_parallel_size": 8,
        "decoder_first_pipeline_num_layers": 25,
        "decoder_last_pipeline_num_layers": 23,
        "num_layers": 48,
        "num_experts": 256,
        "moe_router_topk": 8,
        "micro_batch_size": 1,
        "global_batch_size": 128,
        "recompute_granularity": "full",
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
        "ckpt_format": "torch",
        "eval_iters": 0,
    }
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"S5000 benchmark requires {key}={value}")
    if not args.train_iters or not 1 <= args.train_iters <= 100:
        raise ValueError("Benchmark supports 1..100 iterations")
    if (
        not args.load
        or args.save
        or getattr(args, "non_persistent_ckpt_type", None)
        or args.load_main_params_from_ckpt
        or not (args.finetune and args.no_load_optim and args.no_load_rng)
    ):
        raise ValueError("Use release weights only: no saving, optimizer or RNG restore")
    if not (args.bf16 and args.sequence_parallel and args.sft and args.sft_packing) or (
        args.fp8
        or args.fp4
        or args.enable_vision
        or args.overlap_grad_reduce
        or args.moe_shared_expert_overlap
        or args.moe_permute_fusion
        or args.data_sharding
    ):
        raise ValueError(
            "Requires packed text BF16, no shared overlap, no sharding or async reduction"
        )


@contextmanager
def benchmark_setup(args):
    """Scope loader hooks to the one supported model-only setup in this worker."""
    import torch.distributed as dist

    from megatron.core import parallel_state as ps
    from megatron.plugin.mthreads.qwen35_moe import kv_only_adapter
    from megatron.training import checkpointing, training

    from . import backends, experts, layout, projections
    from flagscale.models.megatron.qwen35.attention import Qwen35SelfAttention

    if training.load_checkpoint is not checkpointing.load_checkpoint:
        raise RuntimeError("Unexpected checkpoint backend")
    backends.install(args)
    base_load = checkpointing._load_base_checkpoint
    fix_order = checkpointing.fix_query_key_value_ordering
    setup = training.setup_model_and_optimizer
    loaded = repacked = False

    @wraps(base_load)
    def load(load_dir, args, rank0=False, **kwargs):
        nonlocal loaded
        state, name, release, kind = base_load(load_dir, args, rank0=rank0, **kwargs)
        if rank0:
            return state, name, release, kind
        stage = ps.get_pipeline_model_parallel_rank()
        ep = ps.get_expert_model_parallel_rank()
        rank = dist.get_rank()
        if (
            loaded
            or not release
            or not state
            or state.get("checkpoint_version") != 3.0
            or state.get("iteration") != 0
            or Path(name).resolve() != layout.shard(ep, stage).resolve()
            or stage != rank // 32
            or ep != rank % 8
        ):
            raise RuntimeError("Expected an unmodified v3 TP4/PP2/EP8 release checkpoint")
        state["model"] = layout.remap(state["model"], stage, ep)
        loaded = True
        return state, name, release, kind

    @wraps(fix_order)
    def repack(model, checkpoint_version):
        nonlocal repacked
        if not loaded or repacked or checkpoint_version != 3.0:
            raise RuntimeError("Expected a single release checkpoint load")
        fix_order(model, checkpoint_version)
        models = model if isinstance(model, (list, tuple)) else [model]
        # The optimizer refreshes its master weights immediately after this hook.
        experts.repack(models)
        kv_only_adapter.repack_attention(models, Qwen35SelfAttention)
        repacked = True

    @wraps(setup)
    def configure(*pos, **kw):
        checkpointing._load_base_checkpoint = load
        checkpointing.fix_query_key_value_ordering = repack
        try:
            result = setup(*pos, **kw)
        finally:
            checkpointing._load_base_checkpoint = base_load
            checkpointing.fix_query_key_value_ordering = fix_order
        if not repacked:
            raise RuntimeError("Checkpoint setup did not repack weights; refusing to train")
        models = result[0]
        projections.attach(models if isinstance(models, (list, tuple)) else [models])
        return result

    with sampling.balance_packs(os.getenv("QWEN122B_COST_FILE", "none")):
        training.setup_model_and_optimizer = configure
        try:
            yield
        finally:
            training.setup_model_and_optimizer = setup
