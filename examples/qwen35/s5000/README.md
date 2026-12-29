# Qwen3.5-122B-A10B on MTT S5000 (experimental throughput benchmark)

This is a **text-only, model-only BF16 benchmark**, not a resumable training recipe. Run in a fresh worker process. The regular Qwen entrypoint does not import these adapters. The benchmark reorders weights and expert slots **in memory**; never save this layout as a standard checkpoint. Optimizer/RNG resume, training checkpoint writes, evaluation, FP8, shared-expert overlap and more than 100 steps are unsupported.

## Prerequisites

- Eight hosts, eight S5000s each, shared checkout, model, dataset and output paths, working MCCL and SSH. TP4 / PP2 / CP1 / DP8 / EP8 / expert TP1, contiguous TP4 and EP8 groups, first PP stage ranks 0–31. MBS1, GBS128, sequence length 65536. The source release has 24/24 layers; runtime uses 25/23.
- Use FlagScale and the companion Megatron-LM-FL sources with `megatron.plugin.mthreads.qwen35_moe` and the MUSA initialization hook. `MEGATRON_HOME` defaults to the sibling `Megatron-LM-FL` checkout. Use matching PyTorch/torch_musa, Triton, MT-TE and Swift training dependencies. The experiment uses the FLA 0.6.0 chunk API, **not** the generic development pin. Keep the extra dependencies isolated from other workloads.
- Start from the FlagScale root. Provide a local Qwen3.5-122B-A10B HF snapshot, a Swift-compatible SFT JSONL file, a hostfile with eight distinct `HOST slots=8 type=gpu` lines, and a fresh output directory. Use absolute paths available on every host. Set `QWEN122B_IFNAME`, `QWEN122B_SSH_PORT` and `QWEN122B_MASTER_PORT` as needed.

```bash
export MEGATRON_HOME=/path/to/Megatron-LM-FL
export QWEN122B_MODEL_PATH=/path/to/Qwen3.5-122B-A10B
export QWEN122B_CHECKPOINT_PATH=/path/to/new-release
export QWEN122B_DATA_PATH=/path/to/train.jsonl
export QWEN122B_HOSTFILE=/path/to/hosts
export QWEN122B_OUTPUT_DIR=/path/to/new-run
export QWEN122B_DEPS=$PWD/examples/qwen35/.deps
python -m pip install --no-deps --target "$QWEN122B_DEPS" -r examples/qwen35/requirements-122b.txt
```

## Prepare weights and tokenizer

```bash
# Read-only: synthetic mapping tests and metadata checks for all 16 shards.
python examples/qwen35/s5000/prepare_checkpoint.py --model "$QWEN122B_MODEL_PATH"
# Optional one-time conversion: needs a new directory, ample host RAM and >257 GB free.
python examples/qwen35/s5000/prepare_checkpoint.py --model "$QWEN122B_MODEL_PATH" \
  --output "$QWEN122B_CHECKPOINT_PATH"
```

Use a **new, nonexistent** destination. The converter keeps expert weights whole (ETP1), checks saved tensors and writes the `release` tracker last. It copies tokenizer assets and extracts `text_config` to `text_processor/` under the new release. To use a compatible pre-existing release, skip conversion and set `QWEN122B_PROCESSOR_PATH` if its text processor is located elsewhere. Do not use a release that has already been redistributed to 25/23 layers or repacked for KV-only TP.

## Validate before running

```bash
python run.py --config-path examples/qwen35/conf --config-name train_122b_a10b_s5000 \
  action=dryrun train.model.train_iters=2
```

Check the eight worker scripts for `train_s5000.py`, `--finetune`, `--no-load-optim`, `--no-load-rng` and **no** `--save` argument. Dry run generates scripts; it does not reserve devices or run training. After confirming host availability, use a fresh output directory and change `action=dryrun` to `action=run` for the two-step smoke test. Check all ranks and finite LM loss, gradient norms and memory usage before using the 100-step default. This runner may return before workers exit.

## Optional tuning and verification

- Stable routing compaction, deduplicated EP dispatch, expert placement, GDN intermediate reuse, paired KV repacking, shared-weight gathering, projection/AllGather reuse and partial MoE replay are coupled in this example. The `fixed-plan.json` arrays map physical slots to logical experts for each layer. The inverse is derived, and the weight exchange checks its round trip. This does not certify throughput or convergence on another dataset.
- The normal sampler is the default. Set `QWEN122B_COST_FILE` to an absolute JSON file of nonnegative per-pack costs in the exact order of the packed dataset, with a multiple of eight entries. The bundled `cost.json` is only for the original 568-pack workload; matching length alone does not establish dataset identity. Rebalancing preserves global batch membership, not individual rank order or bitwise equivalence.
- CPU affinity is off by default. For identical dual-NUMA hosts, provide eight comma-separated PCI addresses in **visible local rank order** via `QWEN122B_PCI_DEVICES` and set `QWEN122B_CPU_AFFINITY=1`. Four devices per NUMA node are required. No training node addresses or host PCI numbers are bundled.
- Optional FlagGems/TE-FL substitutions are separate experiments, not part of the vendor baseline. The worker checks their prerequisites before installation. Never enable coverage-only settings when comparing the vendor recipe.
- For an A/B comparison fix the data, pack order, seed, workload and parallelism. Compare logits/loss, router assignments, input and parameter gradients, and one optimizer update against a reference with weights restored to logical order. Report warmup exclusion, samples and actual tokens per step alongside throughput. A CPU layout check or short run does not validate distributed convergence.
