# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("device, major", [("cuda", 7), ("cuda", 8), ("musa", 3), ("kunlunxin", 3)])
def test_grouped_gemm_capability(monkeypatch, device, major):
    pytest.importorskip("megatron.core")
    import megatron

    # Resolve FlagScale's training package alongside the installed Megatron Core.
    source = Path(__file__).resolve().parents[4] / "flagscale/train/megatron"
    monkeypatch.setattr(megatron, "__path__", [str(source), *megatron.__path__])
    from megatron.training import arguments

    platform = Mock()
    platform.platform_name.return_value = device
    platform.device_name.return_value = "cuda" if device == "kunlunxin" else device
    platform.get_device_capability.return_value = (major, 0)
    monkeypatch.setattr(arguments, "cur_platform", platform)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        "train --num-layers 1 --hidden-size 64 --num-attention-heads 1 --seq-length 128 "
        "--max-position-embeddings 128 --micro-batch-size 1 --moe-grouped-gemm --mock-data "
        "--bf16".split(),
    )
    args = arguments.parse_args()
    expected = nullcontext()
    if device == "cuda" and major < 8:
        expected = pytest.raises(AssertionError, match="Unsupported compute capability")
    with expected:
        arguments.validate_args(args)
    assert platform.get_device_capability.called == (device == "cuda")
