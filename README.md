# HPML GOAT: Fan-Out Allocation for SSD

This repository evaluates equal-budget fan-out policies for asynchronous
Speculative Speculative Decoding (SSD). The experiment uses Qwen3-32B as the
target model and Qwen3-0.6B as the draft model. General SSD documentation is
available in [`ssd/README.md`](ssd/README.md).

The committed reference results are in
[`artifacts/full_20261218_153656/`](artifacts/full_20261218_153656/).

## 6. How to Reproduce

### 6.1 Environment

```
git clone --branch alternative-fanout-strategy \
  https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS.git
cd HPML-GOAT-WS/ssd

# Optional: pin the exact implementation used for the archived results.
git checkout c54f79d55fccd02d9ca56d5853811648c3828b09

curl -LsSf https://astral.sh/uv/install.sh | sh  # skip if uv is installed
export PATH="$HOME/.local/bin:$PATH"
uv sync --extra scripts
source .venv/bin/activate
```

Set the model, dataset, and GPU paths:

```
export SSD_HF_CACHE=/path/to/huggingface/hub
export HF_DATASETS_CACHE=/path/to/huggingface-datasets
export SSD_DATASET_DIR="$HF_DATASETS_CACHE/processed_datasets"
export SSD_CUDA_ARCH=8.0
export CUDA_VISIBLE_DEVICES=0,1,2
export PYTHONPATH="$PWD"
```

**Requirements:** Python 3.11 or 3.12, CUDA 12.8 or newer, and three
A100-class GPUs. The target uses two GPUs with tensor parallelism and the draft
uses the third GPU. The reference run used CUDA architecture 8.0. Dependencies
are pinned by `ssd/uv.lock`.

### 6.2 Data

Download the Qwen3 models and preprocess the datasets:

```python
python scripts/download_from_hf.py qwen
python scripts/get_data_from_hf.py --num-samples 10000
```

The models and datasets are not committed. They are downloaded from Hugging
Face into `$SSD_HF_CACHE` and `$SSD_DATASET_DIR`.

| Dataset | Source | License |
|---|---|---|
| HumanEval | [`openai/openai_humaneval`](https://huggingface.co/datasets/openai/openai_humaneval) | MIT |
| Alpaca | [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca) | CC BY-NC 4.0 |
| GSM8K | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | MIT |
| UltraFeedback | [`openbmb/UltraFeedback`](https://huggingface.co/datasets/openbmb/UltraFeedback) | MIT |

Every research command uses `--strict_dataset`, so a missing or malformed
dataset fails instead of silently using random prompts.

Create a fresh output directory before running the experiment:

```
export WORKSPACE_ROOT="$(cd .. && pwd)"
export RUN_DIR="$WORKSPACE_ROOT/results/fanout_allocation/reproduction_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/trace" "$RUN_DIR/comparison" "$RUN_DIR/profiling"
```

### 6.3 Calibration and CPU Replay

The calibration and replay results are already committed, so they do not need to
be regenerated before running the full GPU experiment. These two commands show
how we derived the empirical allocation.

First, run GPU calibration with 32 prompts from each dataset. The uniform
allocation has eight entries that sum to the fixed budget `M=24`.

```python
python bench/bench.py \
  --qwen --size 32 --gpus 3 \
  --spec --async --k 7 --f 3 \
  --b 1 --temp 0 \
  --all --numseqs 32 --prompt_offset 0 --output_len 128 \
  --strict_dataset \
  --flh 3 3 3 3 3 3 3 3 \
  --flm 3 3 3 3 3 3 3 3 \
  --trace_dir "$RUN_DIR/trace" \
  --trace_rank_depth 24 \
  --name full_calibration \
  --dump_outputs "$RUN_DIR/calibration.jsonl" \
  --dump_summary "$RUN_DIR/calibration_summary.json"
```

Second, replay the new target and draft traces on CPU:

```python
python ssd/simulator/trace_replay.py \
  "$RUN_DIR/trace/target_events.jsonl" \
  "$RUN_DIR/trace/draft_events.jsonl" \
  --K 7 --R 24 --M 24 --seed 17 \
  --out "$RUN_DIR/replay.csv"
```

The reference replay produces the empirical allocation
`[6,5,4,2,2,1,2,2]`. It contains 3,352 calibration rounds, 1,082 held-out
rounds, and zero logged-policy replay disagreements.

Because our calibration is already committed, the same CPU result can be
reproduced without rerunning the GPU calibration:

```python
python ssd/simulator/trace_replay.py \
  "$WORKSPACE_ROOT/artifacts/full_20261218_153656/trace/target_events.jsonl" \
  "$WORKSPACE_ROOT/artifacts/full_20261218_153656/trace/draft_events.jsonl" \
  --K 7 --R 24 --M 24 --seed 17 \
  --out /tmp/fanout_replay.csv
```

```
diff -u \
  "$WORKSPACE_ROOT/artifacts/full_20261218_153656/replay.csv" \
  /tmp/fanout_replay.csv
```

An empty `diff` reproduces the committed CPU result exactly.

### 6.4 Full GPU Evaluation

The full run can use the committed calibration immediately. Set its path:

```
export CALIBRATION_OUTPUTS="$WORKSPACE_ROOT/artifacts/full_20261218_153656/calibration.jsonl"
```

If the optional calibration in Section 6.3 was rerun, use its output instead:

```
export CALIBRATION_OUTPUTS="$RUN_DIR/calibration.jsonl"
```

Run the full three-repetition GPU comparison:

```python
python bench/run_fanout_experiment.py \
  --empirical 6 5 4 2 2 1 2 2 \
  --out "$RUN_DIR/comparison" \
  --dataset all --numseqs 8 --prompt_offset 32 --output_len 128 \
  --repetitions 3 --gpus 3 --K 7 --M 24 --f 3 \
  --calibration-outputs "$CALIBRATION_OUTPUTS" \
  --execute
```

Remove `--execute` to print and inspect all generated benchmark commands without
launching the models.

This runs three repetitions of four equal-budget SSD policies and one
target-only autoregressive reference. Calibration uses dataset rows 0-31;
evaluation uses disjoint rows 32-39. Final throughput runs automatically disable
research tracing and profiling variables.

The authoritative output is:

```text
$RUN_DIR/comparison/experiment_summary.json
```

The archived mean throughputs were 43.917 tok/s for uniform, 44.212 tok/s for
geometric, 44.205 tok/s for static DP, and 44.285 tok/s for empirical DP.

All 12 SSD runs produced identical outputs to each other, but only 13 of 32
prompts exactly matched the target-only AR reference. The strict correctness
gate therefore writes `throughput_results_valid: false` and the driver exits
with `RuntimeError` after saving all artifacts. This is the expected outcome for
the archived run and must not be reported as a passing correctness result.

### 6.5 Profiling

Profiling is optional and is not used to compute the final throughput table.
This example captures warm uniform SSD steps 15-45 with existing NVTX ranges:

```
SSD_NVTX=1 SSD_PROFILE_WINDOW=14:45 \
nsys profile \
  --trace=cuda,nvtx \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --trace-fork-before-exec=true \
  --sample=none --cpuctxsw=none \
  --force-overwrite=false \
  --output "$RUN_DIR/profiling/uniform_warm" \
  python bench/bench.py \
    --qwen --size 32 --gpus 3 \
    --spec --async --k 7 --f 3 \
    --b 1 --temp 0 \
    --all --numseqs 1 --prompt_offset 32 --output_len 128 \
    --strict_dataset \
    --flh 3 3 3 3 3 3 3 3 \
    --flm 3 3 3 3 3 3 3 3
```

Use `SSD_PROFILE_WINDOW=0:3` to capture prefill, the first SSD decode, and the
following transition step. Do not set `SSD_PROFILE`, `SSD_PROFILE_DRAFT`, or
`SSD_PROFILE_TARGET` during Nsight runs because those timer modes add CUDA
synchronizations. Existing profiling results and methodology are documented in
[`results/profiling_qwen32b/README.md`](results/profiling_qwen32b/README.md).
