# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""In-memory TP4 release checkpoint view. No changes to source files or optimizer state."""

from pathlib import Path

import torch

PREFIX = "language_model.decoder.layers."


def shard(ep, stage):
    from megatron.training.global_vars import get_args

    return (
        Path(get_args().load)
        / "release"
        / f"mp_rank_{ep % 4:02d}_{stage:03d}_{ep:03d}"
        / "model_optim_rng.pt"
    )


def read(ep, stage):
    data = torch.load(shard(ep, stage), map_location="cpu", mmap=True, weights_only=True)
    if data["checkpoint_version"] != 3.0 or data["iteration"] != 0:
        raise ValueError("Wrong checkpoint")
    return data["model"]


def layer(k):
    if not k.startswith(PREFIX):
        return None, None
    i, s = k[len(PREFIX) :].split(".", 1)
    return int(i), s


def remap(local, stage, ep):
    if stage not in (0, 1) or ep not in range(8):
        raise ValueError("Wrong stage or expert rank")
    if {layer(k)[0] for k in local if k.startswith(PREFIX)} != set(range(24)):
        raise ValueError("Expected original 24-layer state")
    out = {}
    if not stage:
        out.update(local)
        other = read(ep, 1)
        for k, v in other.items():
            i, s = layer(k)
            if i == 0:
                out[PREFIX + "24." + s] = v
    else:
        for k, v in local.items():
            i, s = layer(k)
            if i is None:
                out[k] = v
            elif i > 0:
                out[PREFIX + str(i - 1) + "." + s] = v
    count = 25 if stage == 0 else 23
    offset = 25 * stage
    if {layer(k)[0] for k in out if k.startswith(PREFIX)} != set(range(count)):
        raise ValueError("Missing local layers")
    for i in range(count):
        p = PREFIX + str(i) + "."
        att = (offset + i + 1) % 4 == 0
        if (p + "self_attention.linear_qkv.weight" in out) != att or (
            p + "self_attention.in_proj.weight" in out
        ) == att:
            raise ValueError("Unexpected attention pattern")
        for fc in (1, 2):
            if not all(p + f"mlp.experts.linear_fc{fc}.weight{j}" in out for j in range(32)):
                raise ValueError("Missing experts")
    return out
