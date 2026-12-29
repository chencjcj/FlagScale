# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register metadata-only Qwen3.5 text configuration for vendored Swift.

This class is never used to construct the training model. The tokenizer files
are copied unchanged; the model itself remains Megatron Qwen3.5-122B-A10B.
"""

from transformers import AutoConfig, PretrainedConfig


class Qwen35TextMetadata(PretrainedConfig):
    model_type = "qwen3_5_moe_text"


def register():
    # Never replace a native Transformers implementation on a newer install.
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if Qwen35TextMetadata.model_type not in CONFIG_MAPPING:
        AutoConfig.register(Qwen35TextMetadata.model_type, Qwen35TextMetadata)
