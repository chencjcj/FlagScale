# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enable the benchmark-only replay paths after optimizer initialization."""

from megatron.core import parallel_state as ps
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.plugin.mthreads.qwen35_moe import partial_moe, proj, shared_weight_adapter


def attach(models):
    """Require the exact two-stage layout before attaching the replay adapters."""
    stage = ps.get_pipeline_model_parallel_rank()
    offset, count = (0, 25) if stage == 0 else (25, 23)
    shared = [m for model in models for m in model.modules() if isinstance(m, SharedExpertMLP)]
    layers = [m for model in models for m in model.modules() if type(m) is TransformerLayer]
    if len(shared) != count or sorted(m.layer_number for m in layers) != list(
        range(offset + 1, offset + count + 1)
    ):
        raise RuntimeError("Unexpected decoder layers or shared experts for this stage")
    for module in shared:
        shared_weight_adapter.attach(module)
    partial_moe.install(layers)
    proj.install(layers)
