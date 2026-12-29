# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Balance eight DP lanes while preserving the membership of every global batch."""

from collections import Counter


def arrange(batch, cost):
    if not batch or len(batch) > 128 or len(batch) % 8:
        raise ValueError("expected 1..16 whole microbatches")
    num = len(batch) // 8
    ranked = sorted(batch, key=lambda i: -cost[i])
    lanes = [[] for _ in range(4)]
    work = [0] * 8
    for pair in range(len(batch) // 2):
        lane = pair % 4 if pair // 4 % 2 == 0 else 3 - pair % 4
        a, b = ranked[pair * 2 : pair * 2 + 2]
        k = lane * 2
        if work[k] > work[k + 1]:
            a, b = b, a
        lanes[lane].append((a, b))
        work[k] += cost[a]
        work[k + 1] += cost[b]
    # Place the heaviest cycles together in the middle, with lightest at both boundaries.
    positions = sorted(range(num), key=lambda j: abs(2 * j - num + 1))
    idx = sorted(range(num), key=lambda j: positions[j])
    out = [x for j in idx for lane in lanes for x in lane[j]]
    if Counter(batch) != Counter(out):
        raise RuntimeError("membership changed")
    return out


def layout_epoch(perm, epoch, cost):
    size = len(cost)
    if not size or size % 8 or len(perm) != size or sorted(perm) != list(range(size)) or epoch < 0:
        raise ValueError("Expected an aligned epoch permutation matching the packed costs")
    cursor = 0
    out = []
    while cursor < size:
        # A global batch can straddle an epoch boundary. Do not move samples across it.
        count = min(128 - (size * epoch + cursor) % 128, size - cursor)
        out.extend(arrange(perm[cursor : cursor + count], cost))
        cursor += count
    return out
