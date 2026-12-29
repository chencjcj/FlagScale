# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("with_hook,cpu_only", [(False, False), (True, False), (True, True)])
def test_optional_runtime_hook(monkeypatch, with_hook, cpu_only):
    pytest.importorskip("megatron.core")
    import megatron

    source = Path(__file__).resolve().parents[4] / "flagscale/train/megatron"
    monkeypatch.setattr(megatron, "__path__", [str(source), *megatron.__path__])
    from megatron.training import initialize

    platform = Mock(
        spec=["is_available", "apply_runtime_patches"] if with_hook else ["is_available"]
    )
    platform.is_available.return_value = True
    monkeypatch.setattr(initialize, "cur_platform", platform)
    monkeypatch.setattr(initialize, "get_args", Mock(side_effect=RuntimeError("stop before setup")))
    with pytest.raises(RuntimeError, match="stop before setup"):
        initialize.initialize_megatron(allow_no_cuda=cpu_only)
    if with_hook:
        assert platform.apply_runtime_patches.call_count == int(not cpu_only)
