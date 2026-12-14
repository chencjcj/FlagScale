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

"""Centralized entrypoints for MUSA Megatron / TransformerEngine patches.

Environment variables (all optional; correctness patches apply automatically):

- ``FLAGSCALE_MUSA_S5000_OPT=1``:
    Preset enabling verified MTT S5000 throughput optimizations (pinned ``fla``
    GDN configs + unfused kkt/solve, in-kernel GDN fusion, fused gated RMSNorm,
    Triton SwiGLU, fused attention output gate, serialized TE TP collectives).
    Individual flags below override the preset when explicitly set (``0``/``1``).
- ``FLAGSCALE_MUSA_GDN_IMPL={torch,fla}`` (default: ``torch``)
- ``FLAGSCALE_MUSA_ATTN_BACKEND={sdpa,fla,fla_s5000}`` (default: ``sdpa``)
- ``FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE=1``
- ``FLAGSCALE_MUSA_CE_IMPL={native,triton,fused_output}`` (default: ``native``)
- ``FLAGSCALE_MUSA_CE_INPLACE=1``, ``FLAGSCALE_MUSA_CE_CHUNK_ROWS=2048``
- ``FLAGSCALE_MUSA_MOE_DEDUP_A2A=1``, ``FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM=1``
- ``FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE=1``
- ``FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU=1``
- ``FLAGSCALE_MUSA_EAGER_COMM_INIT=1``
- ``FLAGSCALE_MUSA_UB_SKIP=<comma-separated UB names>``
"""

import os


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes")


def apply_musa_gpt_patches():
    """Apply MUSA compatibility patches for GPT / GLM5 / DeepSeek-V3.2 training."""
    from flagscale.train.megatron.patches.musa.fused_ops import apply_musa_hadamard_patch
    from flagscale.train.megatron.patches.musa.te_compat import (
        apply_musa_te_fix_empty_bias_patch,
        apply_musa_te_grouped_linear_patch,
        apply_musa_te_layernorm_patch,
    )

    apply_musa_te_layernorm_patch()
    apply_musa_te_grouped_linear_patch()
    apply_musa_te_fix_empty_bias_patch()
    apply_musa_hadamard_patch()


def apply_musa_qwen35_patches():
    """Apply MUSA compatibility and opt-in throughput patches for Qwen3.5/3.6/3.8."""
    from flagscale.train.megatron.patches.musa.attention import apply_musa_attention_patch
    from flagscale.train.megatron.patches.musa.collectives import (
        apply_musa_eager_comm_init_patch,
        apply_musa_uneven_reduce_scatter_patch,
    )
    from flagscale.train.megatron.patches.musa.cross_entropy import apply_musa_cross_entropy_patch
    from flagscale.train.megatron.patches.musa.fused_ops import apply_musa_triton_swiglu_patch
    from flagscale.train.megatron.patches.musa.gdn import (
        apply_musa_gdn_fused_patch,
        apply_musa_gdn_patch,
    )
    from flagscale.train.megatron.patches.musa.moe import (
        apply_musa_moe_dedup_alltoall_patch,
        apply_musa_moe_sort_chunks_patch,
        apply_musa_moe_unpermute_patch,
    )
    from flagscale.train.megatron.patches.musa.te_compat import (
        apply_musa_te_extra_state_patch,
        apply_musa_te_grouped_linear_patch,
        apply_musa_te_layernorm_patch,
        apply_musa_te_rmsnorm_zero_centered_patch,
        apply_musa_ub_saved_ln_out_fix,
        apply_musa_ub_skip_patch,
    )

    s5000_opt = _env_flag("FLAGSCALE_MUSA_S5000_OPT", False)

    # Always-on correctness / compatibility fixes for MT-TE and flagcx.
    apply_musa_te_layernorm_patch()
    apply_musa_te_rmsnorm_zero_centered_patch()
    apply_musa_te_extra_state_patch()
    apply_musa_te_grouped_linear_patch()
    apply_musa_uneven_reduce_scatter_patch()
    apply_musa_ub_saved_ln_out_fix()
    apply_musa_ub_skip_patch()

    # Bit-identical MoE chunk sort optimization.
    apply_musa_moe_sort_chunks_patch()

    # Attention & GDN backends.
    apply_musa_attention_patch()
    apply_musa_gdn_patch(
        pin_fla_configs=_env_flag("FLAGSCALE_MUSA_FLA_CONFIGS", s5000_opt),
        unfused_kkt_solve=_env_flag("FLAGSCALE_MUSA_FLA_UNFUSED_KKT_SOLVE", s5000_opt),
    )
    apply_musa_gdn_fused_patch(
        in_kernel=_env_flag("FLAGSCALE_MUSA_GDN_IN_KERNEL_FUSE", s5000_opt),
        fused_gated_norm=_env_flag("FLAGSCALE_MUSA_GDN_FUSED_GATED_NORM", s5000_opt),
    )

    # Opt-in MoE optimizations.
    if _env_flag("FLAGSCALE_MUSA_MOE_DEDUP_A2A", False):
        apply_musa_moe_dedup_alltoall_patch(
            use_gather_sum=_env_flag("FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM", False)
        )
    if _env_flag("FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE", False):
        apply_musa_moe_unpermute_patch()

    # Opt-in Triton SwiGLU & Cross Entropy.
    weighted_swiglu = _env_flag("FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU", False)
    if _env_flag("FLAGSCALE_MUSA_TRITON_SWIGLU", s5000_opt) or weighted_swiglu:
        apply_musa_triton_swiglu_patch(weighted=weighted_swiglu)
    apply_musa_cross_entropy_patch()

    # Opt-in eager MCCL communicator init.
    if _env_flag("FLAGSCALE_MUSA_EAGER_COMM_INIT", False):
        apply_musa_eager_comm_init_patch()


def apply_musa_qwen35_model_patches():
    """Apply MUSA patches that target modules imported during model construction."""
    from flagscale.train.megatron.patches.musa.collectives import apply_musa_serial_tp_comm_patch
    from flagscale.train.megatron.patches.musa.fused_ops import (
        apply_musa_fused_attn_output_gate_patch,
    )
    from flagscale.train.megatron.patches.musa.te_compat import apply_musa_te_fix_empty_bias_patch

    s5000_opt = _env_flag("FLAGSCALE_MUSA_S5000_OPT", False)

    # Always-on MT-TE bug fix: skip phantom bias-grad kernel for 0-element bias.
    apply_musa_te_fix_empty_bias_patch()
    if _env_flag("FLAGSCALE_MUSA_SERIAL_TP_COMM", s5000_opt):
        apply_musa_serial_tp_comm_patch()
    if _env_flag("FLAGSCALE_MUSA_FUSED_ATTN_GATE", s5000_opt):
        apply_musa_fused_attn_output_gate_patch()


__all__ = [
    "apply_musa_gpt_patches",
    "apply_musa_qwen35_model_patches",
    "apply_musa_qwen35_patches",
]
