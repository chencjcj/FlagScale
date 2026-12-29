# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in backend replacements for one benchmark worker, never for ordinary training."""

import os


def install(args) -> None:
    import fla

    # Keep the previous recipe flags at the example boundary only.
    for old, new in (
        ("QWEN122B_TEFL_PACKED_FLA", "FLAGSCALE_MUSA_TEFL_PACKED_FLA"),
        ("QWEN122B_GEMS_CHUNK_ROWS", "FLAGSCALE_MUSA_GEMS_CHUNK_ROWS"),
    ):
        if old in os.environ:
            os.environ.setdefault(new, os.environ[old])

    if fla.__version__ != "0.6.0":
        raise RuntimeError("The S5000 benchmark needs the fla-core 0.6.0 chunk API")
    from megatron.plugin.mthreads.qwen35_moe import reuse

    if reuse.source.ChunkGatedDeltaRuleFunction is not reuse.original:
        raise RuntimeError("FLA chunk implementation was already replaced")
    if args.enable_flag_gems:
        import flag_gems

        from megatron.plugin.mthreads.qwen35_moe import bucket_norm, te_gemm
        from megatron.plugin.mthreads.transformer.moe import route_compaction

        if os.getenv("QWEN122B_GEMS_BUCKET_NORM") == "1":
            bucket_norm.install(flag_gems)
        if os.getenv("QWEN122B_GEMS_MM_SINGLE_STAGE") == "1":
            te_gemm.pin_s5000_gems_mm()
        # The dispatcher relies on integer route counts for allocation sizes.
        route_compaction.install_bool_sum_guard(flag_gems)
        if args.flag_gems_log_path:
            args.flag_gems_log_path = args.flag_gems_log_path.replace("{rank}", os.environ["RANK"])
    if os.getenv("QWEN122B_GEMS_COVERAGE_OPS") == "1":
        if not args.enable_flag_gems or args.te_fl_prefer != "flagos":
            raise ValueError("Coverage kernels require FlagGems and the FlagOS TE backend")
        from megatron.plugin.mthreads.qwen35_moe import coverage_ops

        coverage_ops.install()
    reuse.source.ChunkGatedDeltaRuleFunction = reuse.Select
