# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only HF -> native torch release for Qwen35Model, TP4 PP2 EP8 ETP1, no VPP/MTP/vision."""

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/checkpoint/qwen35"))
from qwen35.attention import merge_attention_qkv, split_attention_qkv
from qwen35.converter import MoEConverter
from qwen35.gdn import _merge_gdn_conv1d, _shard_gdn_conv1d, merge_gdn_in_proj, split_gdn_in_proj

# Only feed the non-routed weights of one PP stage to the stock converter.
# Stage 1 starts on the same 4-layer pattern boundary as stage 0.
CFG = SimpleNamespace(
    tp=4,
    pp=2,
    ep=8,
    num_layers=24,
    linear_attention_freq=4,
    hidden_size=3072,
    num_attention_heads=32,
    num_query_groups=2,
    kv_channels=256,
    attention_output_gate=True,
    linear_num_key_heads=16,
    linear_num_value_heads=64,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    qk_dim=2048,
    v_dim=8192,
    moe_shared_expert_intermediate_size=1024,
    is_moe=True,
    num_experts=0,
    enable_vision=False,
    mtp_num_layers=0,
    untie=True,
)
CONVERTER = MoEConverter(CFG)
LAYERS = "model.language_model.layers."
DEC = "language_model.decoder.layers."
EXPERTS = ["gate_up_proj", "down_proj"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def expert_block(sd, layer, rank, fc, weight):
    # Expert rank % 4 == TP rank (tp-cp-ep-dp-pp, ETP=1). Never TP-split these.
    # Clone the local block once: torch.save serializes the entire underlying storage.
    block = weight[rank * 32 : (rank + 1) * 32].clone(memory_format=torch.contiguous_format)
    for i, expert in enumerate(block.unbind()):
        sd[f"{DEC}{layer}.mlp.experts.linear_fc{fc}.weight{i}"] = expert


def self_test():
    c = SimpleNamespace(**{**vars(CFG), "hidden_size": 2})

    def seq(n, offset=0):
        return torch.arange(offset, offset + 2 * n).reshape(n, 2)

    qkvza = [seq(n, i * 100000) for i, n in enumerate([12288, 8192, 64, 64])]
    fused = merge_gdn_in_proj(*qkvza, c)
    check(all(torch.equal(a, b) for a, b in zip(qkvza, split_gdn_in_proj(fused, c))), "GDN inverse")
    conv = qkvza[0].unsqueeze(1)
    parts = _shard_gdn_conv1d(conv, c)
    check(torch.equal(_merge_gdn_conv1d(parts, c), conv), "conv inverse")
    q, k, v = seq(16384), seq(512, 40000), seq(512, 50000)
    full = merge_attention_qkv(q, k, v, c)
    check(
        all(torch.equal(a, b) for a, b in zip([q, k, v], split_attention_qkv(full, c))),
        "QKV inverse",
    )
    gathered = full.view(2, 34, 256, 2)
    experts = seq(256 * 4).reshape(256, 4, 2)
    for r in range(4):
        channels = [x.chunk(4)[r] for x in [*qkvza[0].split([2048, 2048, 8192]), *qkvza[1:]]]
        check(torch.equal(fused.chunk(4)[r], torch.cat(channels)), "GDN rank order")
        check(torch.equal(parts[r].squeeze(1), torch.cat(channels[:3])), "GDN conv alignment")
        # Simulate runtime attention.py's activation all-gather and per-rank slicing.
        g = gathered[r // 2]
        i = r % 2 * 8
        ref = q.view(32, 2, 256, 2)[8 * r : 8 * r + 8]
        check(
            torch.equal(g[i : i + 8], ref[:, 0]) and torch.equal(g[16 + i : 24 + i], ref[:, 1]),
            "Q/gate",
        )
        check(
            torch.equal(g[32], k.chunk(2)[r // 2]) and torch.equal(g[33], v.chunk(2)[r // 2]), "KV"
        )
    for r in range(8):
        sd = {}
        expert_block(sd, 0, r, 1, experts)
        check(torch.equal(torch.stack(list(sd.values())), experts.chunk(8)[r]), "EP order")
    print("PASS synthetic TP4 GDN, conv, gated QKV/KV2, EP8 ETP1")


def dense_stage(get, pp, keys):
    sd = {}
    for k in keys:
        if k.startswith(LAYERS) and ".mlp.experts." not in k:
            layer, suffix = k[len(LAYERS) :].split(".", 1)
            if int(layer) // 24 == pp:
                sd[f"{LAYERS}{int(layer) % 24}.{suffix}"] = get(k)
    for k in (
        ["model.language_model.embed_tokens.weight"]
        if pp == 0
        else ["lm_head.weight", "model.language_model.norm.weight"]
    ):
        sd[k] = get(k)
    meg = {}
    CONVERTER._convert_llm_hf2meg(sd, meg)
    return CONVERTER._split_tp(meg)


def finish(sd, pp, rank, get):
    sd = {k: v.clone(memory_format=torch.contiguous_format) for k, v in sd.items()}
    for i in range(24):
        for fc, name in enumerate(EXPERTS, 1):
            expert_block(sd, i, rank, fc, get(f"{LAYERS}{pp * 24 + i}.mlp.experts.{name}"))
    # Installed TE base module accepts None for BF16, but deserializes even empty byte tensors.
    for k in CONVERTER._add_extra_states(sd):
        if k.endswith("._extra_state"):
            sd[k] = None
    for i in range(3, 24, 4):
        sd[f"{DEC}{i}.self_attention.core_attention._extra_state"] = None
    if pp:
        sd["language_model.output_layer._extra_state"] = None
    return sd


def expected(pp):
    result = (
        {
            "language_model.output_layer.weight": (62080, 3072),
            "language_model.decoder.final_layernorm.weight": (3072,),
        }
        if pp
        else {"language_model.embedding.word_embeddings.weight": (62080, 3072)}
    )
    for i in range(24):
        p = f"{DEC}{i}."
        result.update(
            {
                p + "pre_mlp_layernorm.weight": (3072,),
                p + "mlp.router.weight": (256, 3072),
                p + "mlp.shared_experts.linear_fc1.weight": (512, 3072),
                p + "mlp.shared_experts.linear_fc2.weight": (3072, 256),
                p + "mlp.shared_experts.gate_weight": (1, 3072),
            }
        )
        for j in range(32):
            result[p + f"mlp.experts.linear_fc1.weight{j}"] = (2048, 3072)
            result[p + f"mlp.experts.linear_fc2.weight{j}"] = (3072, 1024)
        attn = (
            {
                "linear_qkv.layer_norm_weight": (3072,),
                "linear_qkv.weight": (4352, 3072),
                "linear_proj.weight": (3072, 2048),
                "q_layernorm.weight": (256,),
                "k_layernorm.weight": (256,),
            }
            if i % 4 == 3
            else {
                "in_proj.layer_norm_weight": (3072,),
                "in_proj.weight": (5152, 3072),
                "conv1d.weight": (3072, 1, 4),
                "out_proj.weight": (3072, 2048),
                "out_norm.weight": (128,),
                "A_log": (16,),
                "dt_bias": (16,),
            }
        )
        result.update({p + "self_attention." + k: v for k, v in attn.items()})
    return result


def validate(sd, pp, device):
    shapes = expected(pp)
    check({k for k in sd if not k.endswith("._extra_state")} == set(shapes), "wrong state keys")
    for k, shape in shapes.items():
        t = sd[k]
        check(
            tuple(t.shape) == shape and t.device.type == device and t.is_contiguous(),
            f"{k}: {t.shape} vs {shape}",
        )
        check(
            t.dtype
            == (torch.float32 if k.endswith(("out_norm.weight", "A_log")) else torch.bfloat16),
            f"{k}: {t.dtype}",
        )
    return sum(sd[k].nbytes for k in shapes)


def save_rank(root, pp, rank, dense, get):
    start = time.monotonic()
    sd = finish(dense, pp, rank, get)
    size = validate(sd, pp, "cpu")
    path = (
        root / "release" / f"mp_rank_{rank % CFG.tp:02d}_{pp:03d}_{rank:03d}" / "model_optim_rng.pt"
    )
    path.parent.mkdir()
    tmp = path.with_suffix(".partial")
    torch.save({"checkpoint_version": 3.0, "iteration": 0, "model": sd}, tmp)
    check(size <= tmp.stat().st_size < size + 4_000_000, "storage size mismatch")
    loaded = torch.load(tmp, map_location="cpu", mmap=True, weights_only=True)["model"]
    validate(loaded, pp, "cpu")
    for k, t in sd.items():
        if t is not None:
            check(torch.equal(t, loaded[k]), "serialization mismatch " + k)
    tmp.rename(path)
    print(
        f"PASS {path.parent.name} {size:,} bytes, saved & compared ({time.monotonic() - start:.1f}s)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local HF Qwen3.5-122B-A10B")
    parser.add_argument(
        "--output", type=Path, help="Create a new release. Omit for metadata checks only."
    )
    args = parser.parse_args()
    hf, root = args.model.resolve(), args.output
    if root is not None and root.exists():
        parser.error("Output directory already exists; choose a new path")
    torch.set_num_threads(4)
    self_test()
    text_config = json.loads((hf / "config.json").read_text())["text_config"]
    check(text_config["model_type"] == "qwen3_5_moe_text", "Expected Qwen3.5 MoE text weights")
    index = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(
        k for k in index if k.startswith("model.language_model.") or k == "lm_head.weight"
    )
    check(len(keys) == 36 * 18 + 12 * 15 + 3, f"unexpected text tensor count {len(keys)}")
    with ExitStack() as stack:
        for name in {index[k] for k in keys}:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid HF shard name: {name}")
        files = {
            f: stack.enter_context(safe_open(hf / f, framework="pt", device="cpu"))
            for f in sorted({index[k] for k in keys})
        }

        def get(k):
            return files[index[k]].get_tensor(k)

        meta = {}
        for k in keys:
            s = files[index[k]].get_slice(k)
            meta[k] = torch.empty(
                s.get_shape(),
                dtype={"F32": torch.float32, "BF16": torch.bfloat16}[s.get_dtype()],
                device="meta",
            )
            if ".mlp.experts." in k:
                check(meta[k].size(0) == 256, k)
        size = 0
        for pp in range(2):
            dense = dense_stage(meta.__getitem__, pp, keys)
            for r in range(8):
                size += validate(finish(dense[r % CFG.tp], pp, r, meta.__getitem__), pp, "meta")
        print(
            f"PASS {len(keys)} text tensors -> 16 shards (all metadata), {size:,} bytes", flush=True
        )
        if root is None:
            return
        check(shutil.disk_usage(root.parent).free > size + 2**30, "not enough space")
        root.mkdir()
        processor = root / "text_processor"
        processor.mkdir()
        for name in (
            "chat_template.jinja",
            "merges.txt",
            "vocab.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            shutil.copyfile(hf / name, processor / name)
        (processor / "config.json").write_text(json.dumps(text_config, indent=2) + "\n")
        (root / "release").mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for pp in range(2):
                print(f"Converting stage {pp}", flush=True)
                dense = dense_stage(get, pp, keys)
                futures = [
                    pool.submit(save_rank, root, pp, r, dense[r % CFG.tp], get) for r in range(8)
                ]
                for job in futures:
                    job.result()
                del dense
        tracker = root / "latest_checkpointed_iteration.txt"
        tracker.with_suffix(".partial").write_text("release\n")
        tracker.with_suffix(".partial").rename(tracker)
        print("Published", root)


if __name__ == "__main__":
    main()
