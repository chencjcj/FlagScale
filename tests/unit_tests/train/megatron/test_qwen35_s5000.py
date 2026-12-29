# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The benchmark configuration and pack/layout contracts do not require a cluster."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

EXAMPLE = Path(__file__).resolve().parents[4] / "examples/qwen35"


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from s5000 import benchmark

    return benchmark


def test_cross_epoch_batch_membership(benchmark):
    from s5000.order import layout_epoch

    costs = benchmark.sampling.load_costs(EXAMPLE / "s5000/cost.json")
    for size in (8, 120, 128, 136, len(costs)):
        original, balanced = [], []
        for epoch in range(4):
            order = list(range(size))[::-1]
            original.extend(order)
            balanced.extend(layout_epoch(order, epoch, costs[:size]))
        for i in range(0, len(original), 128):
            assert sorted(original[i : i + 128]) == sorted(balanced[i : i + 128])


@pytest.mark.parametrize("costs", [[], [1, 2], [0] * 7 + [-1], [None] * 8])
def test_reject_invalid_pack_costs(benchmark, tmp_path, costs):
    path = tmp_path / "cost.json"
    path.write_text(json.dumps(costs))
    with pytest.raises(ValueError, match="pack costs"):
        benchmark.sampling.load_costs(path)


def test_repack_stage_boundary(benchmark, monkeypatch):
    from s5000 import layout

    def stage(start):
        shard = {"other": start}
        for i in range(24):
            prefix = f"{layout.PREFIX}{i}."
            attn = "linear_qkv" if (start + i + 1) % 4 == 0 else "in_proj"
            shard[prefix + f"self_attention.{attn}.weight"] = start + i
            for fc in (1, 2):
                for j in range(32):
                    shard[prefix + f"mlp.experts.linear_fc{fc}.weight{j}"] = start + i
        return shard

    first, second = stage(0), stage(24)
    monkeypatch.setattr(layout, "read", lambda ep, pp: second)
    left, right = layout.remap(first, 0, 0), layout.remap(second, 1, 0)
    assert left["other"] == 0 and right["other"] == 24
    for fc in (1, 2):
        for j in range(32):
            assert [
                shard[f"{layout.PREFIX}{i}.mlp.experts.linear_fc{fc}.weight{j}"]
                for shard, size in ((left, 25), (right, 23))
                for i in range(size)
            ] == list(range(48))


def test_fixed_plan_covers_all_layers(benchmark):
    plan = json.loads((EXAMPLE / "s5000/fixed-plan.json").read_text())
    assert set(map(int, plan)) == set(range(1, 49))
    for slots in plan.values():
        assert sorted(slots) == list(range(256))


def test_benchmark_limits(benchmark):
    cfg = OmegaConf.load(EXAMPLE / "conf/train/122b_a10b_s5000.yaml")
    data = OmegaConf.to_container(cfg, resolve=False)
    args = SimpleNamespace(
        **data["system"],
        **data["model"],
        **data["data"],
        world_size=64,
        data_parallel_size=8,
        save=None,
        load="release",
        finetune=True,
        ckpt_format="torch",
        no_load_optim=True,
        no_load_rng=True,
        load_main_params_from_ckpt=False,
        enable_vision=False,
        fp8=None,
        fp4=None,
        data_sharding=False,
    )
    benchmark.validate(args)
    for key, value in (
        ("save", "out"),
        ("train_iters", 101),
        ("world_size", 32),
        ("no_load_optim", False),
        ("fp8", "hybrid"),
        ("expert_model_parallel_size", 4),
    ):
        with pytest.raises(ValueError):
            benchmark.validate(SimpleNamespace(**{**vars(args), key: value}))


@pytest.mark.parametrize("disable", [True, False])
def test_runner_save_is_opt_out(disable):
    from flagscale.runner.runner_train import _get_args_megatron

    cfg = OmegaConf.create(
        {
            "experiment": {"task": {"backend": "megatron"}, "disable_checkpoint_save": disable},
            "train": {
                "system": {"checkpoint": {"save": "out", "load": "src"}},
                "model": {},
                "data": {},
            },
        }
    )
    args = _get_args_megatron(cfg)
    assert ("--save" in args) is not disable
    assert args[args.index("--load") + 1] == "src"
    assert cfg.train.system.checkpoint.save == "out"
