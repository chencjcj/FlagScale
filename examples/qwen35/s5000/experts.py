# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Place logical experts once, before the CPU optimizer copies model weights."""

import json
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.plugin.mthreads.qwen35_moe.placement import Placement
from megatron.plugin.mthreads.transformer.moe import route_compaction


@torch.no_grad()
def move(linear, shape, p, group):
    params = [getattr(linear, "weight" + str(i)) for i in range(32)]
    if not all(
        tuple(w.shape) == shape and w.dtype == torch.bfloat16 and w.device.type == "musa"
        for w in params
    ):
        raise RuntimeError("unexpected local expert shard")
    src = torch.stack([w.detach() for w in params])
    mapped = p.exchange(src, group)
    back = p.inverse().exchange(mapped, group)
    if not torch.equal(src, back):
        raise RuntimeError("weight exchange not reversible")
    for w, val in zip(params, mapped.unbind()):
        w.copy_(val)
    if not torch.equal(torch.stack([w.detach() for w in params]), mapped):
        raise RuntimeError("copy failed")


def repack(models):
    """Attach routing permutations only to the actual benchmark model instances."""
    raw = json.loads(Path(__file__).with_name("fixed-plan.json").read_text())
    plans = {int(k): Placement.parse(v) for k, v in raw.items()}
    if set(plans) != set(range(1, 49)):
        raise ValueError("Expected a placement for each of the 48 layers")
    stage = ps.get_pipeline_model_parallel_rank()
    rank = dist.get_rank()
    offset, count = (0, 25) if stage == 0 else (25, 23)
    layers = sorted(
        [layer for mod in models for layer in mod.modules() if isinstance(layer, MoELayer)],
        key=lambda mod: mod.layer_number,
    )
    if [x.layer_number for x in layers] != list(range(offset + 1, offset + count + 1)):
        raise RuntimeError("MoE layer set mismatch")
    for layer in layers:
        d = layer.token_dispatcher
        group = d.ep_group
        p = plans[layer.layer_number]
        if (
            not d._dedup
            or not d._use_gather_sum
            or d.shared_experts is not None
            or d.num_local_experts != 32
            or d.ep_size != 8
            or d.tp_size != 1
            or d.ep_rank != rank % 8
            or list(d.local_expert_indices) != list(range(32 * (rank % 8), 32 * (rank % 8 + 1)))
            or dist.get_process_group_ranks(group)
            != list(range(8 * (rank // 8), 8 * (rank // 8 + 1)))
        ):
            raise RuntimeError("EP group layout mismatch")
        move(layer.experts.linear_fc1, (2048, 3072), p, group)
        move(layer.experts.linear_fc2, (3072, 1024), p, group)
        ids = torch.tensor(
            p.logical_at_slot,
            device=layer.experts.linear_fc1.weight0.device,
            dtype=torch.long,
        )
        d.route_compactor = route_compaction
        layer.preprocess = routed_preprocess(layer.preprocess, p, ids)


def routed_preprocess(original, placement, ids):
    """Keep the router and auxiliary loss in logical order; only dispatch uses slots."""

    def preprocess(hidden_states, probs, routing_map, *args, **kwargs):
        mask, weights = placement.route(routing_map, probs, ids)
        return original(hidden_states, weights, mask, *args, **kwargs)

    return preprocess
