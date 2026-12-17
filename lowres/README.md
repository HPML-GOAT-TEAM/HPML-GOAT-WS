# lowres: SSD without a GPU cluster (plan Parts A and B)

Plan: `../../ssd_low_resource_plan.md`. GPU steps run on Colab through `colab.sh`; analysis runs locally.

```
lowres/prompts.py         the exact prompts of `bench.py --all` (raw text, no chat template, no BOS)
lowres/gen_targets.py     [GPU] target greedy outputs, 512 tokens, ignore_eos (vLLM)
lowres/collect_traces.py  [GPU] draft teacher forcing -> rank of each target token + draft top-32 probs
lowres/sim.py             replay SD / SSD rounds and cache hits from the ranks
lowres/latency.py         Theorem-7 latency model, fitted to the paper's H100 numbers, scaled to other GPUs
lowres/fanout.py          fan-out allocations (uniform, geometric, empirical, adaptive) + assumption checks
lowres/run_model.py       Part A driver  -> model.json, F1, F4
lowres/run_fanout.py      Part B driver  -> fanout.json, F2, F3, recommended --flh/--flm
```

## Setup

```bash
cd HPML-GOAT-WS/lowres
uv sync                 # local venv: numpy/scipy/matplotlib (+ torch/transformers/pytest for tests)
uv run pytest -q        # CPU tests, includes an end-to-end run of both drivers on synthetic traces
colab whoami            # sign in with the Colab Pro account; the token lasts ~1 h, so re-run it before a long session
# smoke test without GPU cost: ./colab.sh up smoke CPU (vllm install is slow there), then ./colab.sh down smoke
```

## Colab runbook

One H100 session does both model pairs. Check the VM shape it prints before step 3.

```bash
# 1. VM + code + requirements + HF token (Llama is gated)
./colab.sh up ssd-h100 H100 --high-mem

# 2. Qwen3-32B / Qwen3-0.6B   (32B bf16 = 64 GB: fits on one 80 GB H100)
./colab.sh bg   ssd-h100 gen_qwen gen_targets --model Qwen/Qwen3-32B --out /content/out/targets_qwen.jsonl
./colab.sh tail ssd-h100 gen_qwen          # repeat until [not running] and "wrote ..."
./colab.sh py   ssd-h100 collect_traces --draft Qwen/Qwen3-0.6B \
                --targets /content/out/targets_qwen.jsonl --out /content/out/traces_qwen.npz

# 2b. No H100 quota? Colab A100 is 40 GB / 83 GB RAM: ./colab.sh up ssd-a100 A100 (no --high-mem: 503),
#     then the same gen_targets with --cpu_offload_gb 34 --n 32. Offload costs ~3 s per decode step:
#     128 prompts ~2 h, 512 prompts ~7 h. Llama-70B does not fit on that VM.

# 3. Llama-3.1-70B / Llama-3.2-1B   (70B bf16 = 141 GB: offload ~75 GB of weights to host RAM)
#    Needs `free -g` >= ~110 GB and `df -h /content` >= ~160 GB free. If not, add
#    `--quantization fp8_per_tensor` instead of the offload, and label the results FP8.
./colab.sh bg   ssd-h100 gen_llama gen_targets --model meta-llama/Llama-3.1-70B-Instruct \
                --cpu_offload_gb 75 --out /content/out/targets_llama.jsonl
./colab.sh tail ssd-h100 gen_llama
./colab.sh py   ssd-h100 collect_traces --draft meta-llama/Llama-3.2-1B-Instruct \
                --targets /content/out/targets_llama.jsonl --out /content/out/traces_llama.npz

# 4. Bring results home, release the VM
mkdir -p results
for p in qwen llama; do
  ./colab.sh get ssd-h100 /content/out/traces_$p.npz results/traces_$p.npz
  ./colab.sh get ssd-h100 /content/out/targets_$p.jsonl results/targets_$p.jsonl
done
./colab.sh down ssd-h100
```

## Analysis (local, seconds)

```bash
for p in qwen llama; do
  uv run python -m lowres.run_model  --traces results/traces_$p.npz --pair $p --out results/$p
  uv run python -m lowres.run_fanout --traces results/traces_$p.npz --model results/$p/model.json --out results/$p
done
```

Read first: `model.json` -> `fit.rel_resid` and `lodo` (is the model within ~10% of the paper?).
Only then use `predictions`, `best_uniform` and `fanout.json` -> `recommended` (ready-made `--k/--flh/--flm` flags).
`--g` (draft cost per extra cache branch) can't be fitted from published numbers: rerun `run_model` with
`--g 0.02` and `--g 0.05` and report the spread. With `g = 0` a bigger cache is free, so F4 can't pick F.

## Proposal 3: draft distillation (Colab A100 40 GB, ~1 h)

```bash
./colab.sh up distill A100
colab upload -s distill <run>/targets_qwen.jsonl /content/out/targets_qwen.jsonl        # bf16 eval targets
# training data: int4 target (fits on 40 GB, ~100x faster than bf16+offload); same distribution as bf16
./colab.sh bg distill gen_train gen_targets --model Qwen/Qwen3-32B-AWQ --split train --n 1000 \
              --out /content/out/targets_train.jsonl                                      # ~25 min
./colab.sh bg distill tr_train collect_traces --draft Qwen/Qwen3-0.6B \
              --targets /content/out/targets_train.jsonl --out /content/out/traces_train.npz  # v3 weights
./colab.sh bg distill v1 distill --data /content/out/targets_train.jsonl --variant v1 --out /content/out/draft_v1
#   (one training job at a time: each uses ~23 GB)
./colab.sh bg distill v3 distill --data /content/out/targets_train.jsonl --variant v3 \
              --base_traces /content/out/traces_train.npz --out /content/out/draft_v3
for v in v1 v3; do ./colab.sh py distill collect_traces --draft /content/out/draft_$v \
              --targets /content/out/targets_qwen.jsonl --out /content/out/traces_$v.npz; done
# download traces_v*.npz and draft_*/distill_log.json, then ./colab.sh down distill
uv run python -m lowres.eval_draft --model <run>/analysis_v2/g0.02/model.json --out <run>/distill \
    --traces base=<run>/traces_qwen.npz v1=<run>/distill/traces_v1.npz v3=<run>/distill/traces_v3.npz
```
Watch jobs with one poller only: the VM has a single ssh slot, and two pollers keep evicting each other.
