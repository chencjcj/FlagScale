# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional DP balancing for packed samples with explicit per-pack costs."""

import json
import math
from contextlib import contextmanager
from pathlib import Path

from .order import layout_epoch


def load_costs(path: str) -> list:
    costs = json.loads(Path(path).read_text())
    if (
        not isinstance(costs, list)
        or not costs
        or len(costs) % 8
        or any(type(c) not in (float, int) or not math.isfinite(c) or c < 0 for c in costs)
    ):
        raise ValueError("Expected a nonempty DP8-aligned list of finite nonnegative pack costs")
    return costs


@contextmanager
def balance_packs(path: str):
    """Use the upstream sampler unless the user provides dataset-specific costs."""
    if path == "none":
        yield
        return
    import torch

    from megatron.training.datasets import data_samplers as samplers

    costs = load_costs(path)
    original = samplers.MegatronPretrainingRandomSampler

    class BalancedSampler(original):
        def __iter__(self):
            if (
                self.total_samples != len(costs)
                or self.micro_batch_size != 1
                or (self.data_sharding or self.data_parallel_size != 8 or self.consumed_samples % 8)
            ):
                raise ValueError("Pack costs require the matching dataset, MBS1 and unsharded DP8")
            self.epoch, offset = divmod(self.consumed_samples, self.total_samples)
            if isinstance(self.dataset, samplers.RandomSeedDataset):
                self.dataset.set_epoch(self.epoch)
            generator = torch.Generator().manual_seed(self.epoch)
            perm = torch.randperm(self.total_samples, generator=generator).tolist()
            order = layout_epoch(perm, self.epoch, costs)
            for idx in order[offset + self.data_parallel_rank :: self.data_parallel_size]:
                self.consumed_samples += self.data_parallel_size
                yield [idx]

    samplers.MegatronPretrainingRandomSampler = BalancedSampler
    try:
        yield
    finally:
        samplers.MegatronPretrainingRandomSampler = original
