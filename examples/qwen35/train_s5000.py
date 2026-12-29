# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the fixed-topology Qwen3.5-122B-A10B BF16 throughput benchmark."""

import os

from s5000.benchmark import benchmark_setup, validate


def main() -> None:
    if os.environ.get("QWEN122B_CPU_AFFINITY") == "1":
        from megatron.plugin.mthreads.qwen35_moe import worker_affinity

        worker_affinity.install()

    import torch.distributed as dist
    from s5000.text_processor_compat import register

    from megatron.plugin.platform import get_platform

    if get_platform().platform_name() != "musa":
        raise RuntimeError("The S5000 benchmark requires the Megatron MUSA plugin")
    register()
    from flagscale.train.megatron import train_qwen35 as qwen

    args = qwen.parse_and_validate_args(
        extra_args_provider=qwen.add_qwen35_extra_args,
        args_defaults={"tokenizer_type": "HFTokenizerFS"},
    )
    validate(args)
    config = qwen.pretrain_cfg_container_from_args(args)
    provider = qwen.train_valid_test_datasets_provider_gpt
    provider.is_distributed = True
    with benchmark_setup(args):
        qwen.pretrain(
            config,
            provider,
            qwen.model_provider,
            qwen.ModelType.encoder_or_decoder,
            qwen.forward_step_text,
            get_embedding_ranks=qwen.get_embedding_ranks,
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
