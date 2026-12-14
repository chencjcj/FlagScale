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

"""Runtime Megatron / TransformerEngine patches for FlagScale training."""

from flagscale.train.megatron.patches.common import apply_common_patches
from flagscale.train.megatron.patches.musa import (
    apply_musa_gpt_patches,
    apply_musa_qwen35_model_patches,
    apply_musa_qwen35_patches,
)

__all__ = [
    "apply_common_patches",
    "apply_musa_gpt_patches",
    "apply_musa_qwen35_model_patches",
    "apply_musa_qwen35_patches",
]
