# HPML Final Project: A Comparison of Ways to Use the Verifier's Time in Speculative Speculative Decoding

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 37
- **Team Name (optional):** HPML GOAT
- **Members:**
  - Anibal Jose Angulo (aja2253, GitHub: [@ajac-zero](https://github.com/ajac-zero)): cloud GPU infrastructure and CUDA environment setup
  - Begum Cicekdag (bc2975, GitHub: [@bcicekdag](https://github.com/bcicekdag)): n-gram fallback on a cache miss [confirm]
  - Bartu Koksal (bk3024, GitHub: [@T-I-C-E2002](https://github.com/T-I-C-E2002)): adaptive fan-out at scale, independent hit-rate simulator [confirm]
  - Jason Lin (jl7677, GitHub: [@jaxon3062](https://github.com/jaxon3062)): SSD reproduction on 4 x A100, suffix decoding in SSD, agent-trace benchmark, fan-out policy runs, result analysis and report
  - Jack Lee (jl7748, GitHub: [@jacklee5](https://github.com/jacklee5)): Profiling and analysis of traces

### Contribution Statements

*Each member writes their own statement (2 to 4 sentences: what you built or measured, which files, which workflow steps you led).*

- **Anibal Jose Angulo:** I built and maintained the shared cloud GPU infrastructure used throughout the project, including VM provisioning, team access, GPU usage monitoring, automated shutdown, and budget tracking. I configured the CUDA and Python environment and resolved cloud and environment setup issues so the team could run the SSD experiments. The infrastructure source is included under `infra/` in the project repository.
- **Begum Cicekdag:** I looked into alternative fast speculators as an a replacement to random selection at high batch sizes, specifically the Infini-gram paper. I realized while implementing that indexing just the prompt and accepted tokens was nearly the same as Suffix Decode. On the other hand, building a global index increased memory requirements and speculation time making this approach not very useful.
- **Bartu Koksal:** I have written adaptive fan-out tests for all 4 different policy testing and the browser interface for representation showing the token differences for different policies against autoregression. I helped with theoretical and mathematical analysis of why SSD works and how we can work with geometric distribution as well.
- **Jason Lin:** I reproduced the AR, SD and SSD baselines on our 4 x A100 setup, then integrated suffix decoding into SSD's draft process (fan-out nomination, drafting on a miss, drafting always) and tested it. I built the agent-trace benchmark (`build_agent_dataset.py`, `run_agent_bench.py`) and wired the other fan-out strategies into the engine through `run_policy_bench.py`, and ran those experiments. I led the result comparison and analysis (workflow steps 06 to 08) and wrote the report.
- **Jack Lee:** I have worked extensively to do profiling and getting the traces and do the measurements for idle time and cache-misses for the SSD runs. 

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS |
| Experiment-tracking dashboard | [W&B Dashboard](https://forge.coreweave.com/wandb/HPML-GOAT/ssd/reports/SSD-on-Qwen3-32B-results-update-Dec-2026---VmlldzoxODQ1Njg2MQ) |
| Final report | [`deliverables/Team37_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team37_HPML_Final_Presentation.pptx`](deliverables/) |
| Concept demo (interactive) | [`deliverables/demo/concept-visualization.html`](deliverables/demo/concept-visualization.html) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We study **inference**: single-request (batch 1) decoding latency of a 32B model with speculative decoding. In synchronous speculative decoding (SD) the draft model idles while the target verifies. Speculative speculative decoding (SSD) fills that time by pre-drafting the next round for guessed verification outcomes (fan-out). Starting from SSD, we compare what else can be done in that time: (RQ1) better fan-out allocations and budgets, (RQ2) replacing or supplementing the draft model with a model-free suffix tree, and (RQ3) whether one cost model explains the trade-offs. The bottleneck we target is the target model's **wait for the next speculation**, which profiling shows is mostly the cost of cache misses.

---

## 2. Model and Setup

- **Model:** target Qwen3-32B (tensor parallel 2), draft Qwen3-0.6B.
- **Framework:** the SSD research engine (`ssd/`: PyTorch 2.8, Triton 3.4, FlashInfer 0.5.2, CUDA graphs); Arctic Inference's suffix cache for the suffix modes.
- **Datasets:** HumanEval, GSM8K, Alpaca and UltraFeedback (32 prompts each, after an offset of 32); an agent-trace workload of 5 x 40 prompts built from OpenHands, SWE-agent, APIGen-MT, Hermes function-calling and AgentInstruct traces (private Hugging Face dataset, because one source is CC-BY-NC). See the report, Appendix A.
- **Changes from the upstream implementation:**
  - `ssd/bench/run_policy_bench.py`: runs pre-drafting policies as fan-out lists, with repetitions, and writes `results.csv` / `summary.txt`.
  - `ssd/bench/bench_helpers.py`: `--prompt_offset` for held-out prompts.
  - Suffix-tree modes inside SSD's draft process (fan-out nomination, draft on a miss, draft always).
  - Agent-trace benchmark: `offline_suffix_proxy.py`, `build_agent_dataset.py`, `bench.py --agent`, `run_agent_bench.py`.
  - `lowres/`: CPU replay of recorded draft ranks that predicts the hit rate of any fan-out list.
  - `ssd/ssd/simulator/` (branch `alternative-fanout-strategy`, Bartu): synthetic context-aware allocation study, target-aware oracle bounds, and a held-out replayer for recorded verification traces (`trace_events.py`).
- **Hardware:** Azure A100 80 GB (2 GPUs for AR and SD, 3 for SSD).
- **Software environment:** Ubuntu 24.04.5 LTS, NVIDIA driver 580.178.04, Python 3.12.3, PyTorch 2.8.0+cu128 (CUDA runtime 12.8), Triton 3.4.0, FlashInfer 0.5.2.
- **CUDA toolkits:** CUDA 12.8 (`nvcc` 12.8.93) and CUDA 13.0 (`nvcc` 13.0.88) are installed. `/usr/local/cuda` points to CUDA 13.0. The SSD PyTorch environment uses CUDA 12.8.
- **Environment check:** Read directly from the shared GPU VM and `/data/ssd/.venv`. Dependency pins are in [`ssd/uv.lock`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/blob/main/ssd/uv.lock).

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** SSD with uniform fan-out F=3, K=7: **105.0 tok/s** (AR 37.6, SD K=5 73.1).
- **Bottleneck:** after the overlap, verification time is constant (28 ms) and only the wait for the next speculation varies. A cache hit costs about 2 ms of waiting and a miss about 21 ms, so the wait is mostly miss cost. An Nsight Systems profile shows SSD waiting for draft tokens 10.2 ms per step against 22.3 ms for SD.

| Hypothesis | Option | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Covering only some outcomes lowers the hit rate | accept-only, one branch | lower throughput | 81.4 and 91.1 tok/s (hit 0.20, 0.45) |
| Spending slots where outcomes are likely raises the hit rate | static DP list at budget 24 | replay: hit 0.78 vs 0.75 | **107.0 tok/s (+1.9%)** |
| A larger budget raises the hit rate | uniform F=4, 5, 6 | replay: hit 0.80, 0.83, 0.85 | F=4 +1.1%; F=5, 6 **-12%** (draft step +4 ms) |
| A suffix tree drafts cheaply after a miss | suffix on a miss | small gain where text repeats | -0.6% on paper prompts; +0.9 to +2.6% on agent traces (single runs) |
| A suffix tree can replace the draft model | suffix always | | -15.7% |

---

## 4. Results Summary

| Metric | Baseline (SSD uniform) | Best option (static DP) | Change | Source |
| --- | --- | --- | --- | --- |
| Decode throughput | 105.0 tok/s | 107.0 tok/s | +1.9% | `results/policy/summary.txt` |
| Cache hit rate | 0.74 | 0.77 | +3 pts | `results/policy/summary.txt` |
| Mean wait per round | 6.8 ms | 6.3 ms | -0.5 ms | `results/policy/summary.txt` |
| Throughput per GPU | 35.0 tok/s | 35.7 tok/s | | SD K=5: 36.6 tok/s |

**Measurement method:** 128 prompts, 512 output tokens, greedy, batch 1. Core options repeated 3 times (rep-to-rep spread at most 0.5 tok/s); budget sweep 1 to 2 repetitions. Metrics are the engine's own decode-throughput, hit-rate, wait and draft-step logs.

**Headline result:** Inside one SSD engine, better fan-out allocations gain at most 1.9%, a larger budget turns into a 12% loss past 32 slots, and a suffix tree does not use the verifier's time better than the draft model; one cost model with a fixed hit cost (about 2 ms) and miss cost (about 21 ms) explains these results.

---

## 5. Repository Structure

```
.
├── README.md
├── ssd/                        # SSD engine (upstream) plus our changes
│   ├── ssd/                    # engine: model runner, draft runner, async speculation, suffix modes
│   ├── bench/                  # bench.py, run_policy_bench.py, run_agent_bench.py,
│   │                           # offline_suffix_proxy.py, build_agent_dataset.py, suffix_replay.py
│   ├── scripts/                # model and dataset download helpers
│   ├── tests/                  # unit tests (policy runner, agent bench, suffix modes)
│   ├── pyproject.toml, uv.lock # pinned dependencies
│   └── LICENSE                 # MIT
├── lowres/                     # CPU replay and latency model (own pyproject, tests)
├── results/                    # logs, results.csv and summary.txt per experiment
│   ├── policy/                 # policy comparison and budget sweep
│   ├── agent_qwen32_*/         # agent-trace runs
│   └── *.log                   # baseline and suffix-mode runs
└── deliverables/               # final report PDF and presentation
```

---

## 6. How to Reproduce

### 6.1 Environment

Use separate clones for the two experiment suites. This prevents environments
and result directories from being overwritten when switching branches.

```
git clone --branch alternative-fanout-strategy \
  https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS.git HPML-GOAT-WS-fanout
git clone --branch main \
  https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS.git HPML-GOAT-WS-main

cd HPML-GOAT-WS-fanout/ssd

# Optional: pin the exact implementation used for the archived results.
git checkout c54f79d55fccd02d9ca56d5853811648c3828b09

curl -LsSf https://astral.sh/uv/install.sh | sh  # skip if uv is installed
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --extra scripts
source .venv/bin/activate
```

Git worktrees are also safe when disk space is limited: keep one checkout on
`alternative-fanout-strategy` and add `origin/main` to a different directory
with `git worktree add ../HPML-GOAT-WS-main origin/main`. Do not run both branches
from one shared result directory.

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

Every empirical-DP command on `alternative-fanout-strategy` uses
`--strict_dataset`, so a missing or malformed dataset fails instead of silently
using random prompts.

Create a fresh output directory before running the experiment:

```
export WORKSPACE_ROOT="$(cd .. && pwd)"
export RUN_DIR="$WORKSPACE_ROOT/results/fanout_allocation/reproduction_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/trace" "$RUN_DIR/comparison" "$RUN_DIR/profiling"
```

### 6.3 Baseline and Optimized Runs

#### Empirical-DP Calibration

The empirical-DP workflow has three distinct data stages:

| Stage | Prompts | Purpose |
|---|---:|---|
| GPU trace collection | 128: rows 0-31 from each of four datasets | Record actual SSD verification outcomes and candidate rankings |
| CPU replay split | 96 calibration and 32 held-out prompts | Fit and evaluate allocations on prompt-disjoint subsets of the trace |
| Independent GPU evaluation | 32: rows 32-39 from each dataset | Compare policies on prompts never used in GPU trace collection |

The calibration and replay artifacts are committed, so they do not need to be
regenerated before the full GPU comparison. The commands below document how the
empirical allocation was obtained.

First, collect actual SSD verification events using 32 prompts per dataset. The
logged uniform allocation has eight entries and budget `M=24`.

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

Second, replay the aligned target and draft streams on CPU. The replay uses a
prompt-disjoint split, verifies that the logged allocation reproduces every
recorded hit/miss outcome, and aborts on unexplained disagreements.

```python
python ssd/simulator/trace_replay.py \
  "$RUN_DIR/trace/target_events.jsonl" \
  "$RUN_DIR/trace/draft_events.jsonl" \
  --K 7 --R 24 --M 24 --seed 17 \
  --out "$RUN_DIR/replay.csv"
```

The archived replay contains 3,352 calibration outcomes and 1,082 held-out
outcomes with zero replay disagreements. It produced the empirical allocation
`[6,5,4,2,2,1,2,2]`.

The CPU result can be reproduced directly from the committed traces without a
GPU:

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

An empty `diff` reproduces the archived CPU replay. If calibration is
regenerated, read the `empirical_prefix_dp` allocation from the new `replay.csv`
and pass that vector to `--empirical`; do not assume it must equal the archived
vector.

The static-DP vector has a different provenance. It comes from the
teacher-forced rank collection and fixed-budget optimization under `lowres/` on
`main`, not from actual SSD verification outcomes. The hardcoded vector is
committed, but the original rank traces, generated `fanout.json`, and exact run
metadata are not. The static-DP calibration therefore cannot currently be
reproduced exactly from committed artifacts.

#### Four-Policy GPU Comparison

At `K=7` and `M=24`, the comparison uses:

| Policy | Allocation |
|---|---|
| Uniform | `[3,3,3,3,3,3,3,3]` |
| Geometric | `[4,4,3,3,2,2,2,4]` |
| Static DP | `[6,5,3,3,2,2,1,2]` |
| Empirical DP | `[6,5,4,2,2,1,2,2]` |

`ssd/bench/run_fanout_experiment.py` defines the first three allocations
internally. Only the empirical vector is supplied on the command line. The
runner executes twelve SSD runs (four policies times three repetitions) and one
target-only AR run. It alternates policy order, validates equal budgets and
prompt hashes, and disables tracing/profiling controls for throughput runs.

Use the committed calibration outputs:

```
export CALIBRATION_OUTPUTS="$WORKSPACE_ROOT/artifacts/full_20261218_153656/calibration.jsonl"
```

If Section 6.3 was regenerated, use `CALIBRATION_OUTPUTS="$RUN_DIR/calibration.jsonl"`
and replace the empirical vector below with the one in the new replay.

```python
python bench/run_fanout_experiment.py \
  --empirical 6 5 4 2 2 1 2 2 \
  --out "$RUN_DIR/comparison" \
  --dataset all --numseqs 8 --prompt_offset 32 --output_len 128 \
  --repetitions 3 --gpus 3 --K 7 --M 24 --f 3 \
  --calibration-outputs "$CALIBRATION_OUTPUTS" \
  --execute
```

Remove `--execute` to print all generated commands without launching models.
Always use a fresh output directory.

#### Experiments on `main`

The `main` branch has a separate policy suite implemented by
[`ssd/bench/run_policy_bench.py`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/blob/main/ssd/bench/run_policy_bench.py).
Its committed outputs are under
[`results/policy/`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/tree/main/results/policy),
including `results.csv`, `summary.txt`, generated-token JSONL files, and logs.
Run these commands from the `ssd/` directory of the separate `main` clone.
Reuse the model and dataset environment variables from Section 6.1 and set
`SSD_CUDA_ARCH` for the available GPU:

```
git checkout ea2b0cf3ce9f6db2e038749f0b1472cbdc4ab581
uv sync --frozen --extra scripts
source .venv/bin/activate
export MAIN_RUN_DIR="$(cd .. && pwd)/results/policy_reproduction_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$MAIN_RUN_DIR"
```

All archived policy runs use Qwen3-32B, batch size one, greedy decoding, 32
prompts per dataset at offset 32, and 512 output tokens. AR uses two target GPUs;
synchronous SD uses two GPUs; asynchronous SSD uses two target GPUs and one
draft GPU. The following commands reproduce the archived repetition counts:

```python
# AR: two repetitions.
python bench/run_policy_bench.py \
  --policies ar --reps 2 \
  --numseqs 32 --prompt_offset 32 --output_len 512 \
  --out "$MAIN_RUN_DIR"

# Three repetitions each.
python bench/run_policy_bench.py \
  --policies sd_k5 sd_k7 accept_only one_branch uniform geometric static_dp \
  --reps 3 --numseqs 32 --prompt_offset 32 --output_len 512 \
  --out "$MAIN_RUN_DIR"

# One repetition each.
python bench/run_policy_bench.py \
  --policies uniform_f1 uniform_f2 accept_only_f1 static_dp_f2 \
  --reps 1 --numseqs 32 --prompt_offset 32 --output_len 512 \
  --out "$MAIN_RUN_DIR"

# Two repetitions each.
python bench/run_policy_bench.py \
  --policies uniform_f4 uniform_f5 uniform_f6 \
  --reps 2 --numseqs 32 --prompt_offset 32 --output_len 512 \
  --out "$MAIN_RUN_DIR"
```

The suffix policy requires `arctic-inference`. `main:ssd/pyproject.toml` declares
that optional dependency, but it is unversioned and absent from the committed
`uv.lock`; the exact suffix environment is therefore not fully reproducible.
The non-suffix policies use the locked core environment. After obtaining a
compatible `arctic-inference` installation, the suffix command is:

```python
python bench/run_policy_bench.py \
  --policies suffix --reps 3 \
  --numseqs 32 --prompt_offset 32 --output_len 512 \
  --out "$MAIN_RUN_DIR"
```

The budget-sweep labels correspond to uniform budgets 8, 16, 32, 40, and 48
for F=1, 2, 4, 5, and 6; accept-only F=1 has budget 8; and `static_dp_f2` uses
`[4,3,2,2,1,1,1,2]` at budget 16. The archived policy summary reports only
5/128 exact speculative-output matches against AR for most policies, so these
results also must not be described as correctness-validated speedups.

The static-DP and cost-model code is under
[`lowres/`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/tree/main/lowres).
`lowres.run_model`, `lowres.run_fanout`, and `lowres.bench_adaptive` implement
the latency model, fixed-budget optimization, and adaptive-cost benchmark. The
local analysis environment is locked, but the GPU target-generation environment
uses unpinned `vllm` and `datasets`. Together with the missing original traces
and `fanout.json`, this prevents exact regeneration of the archived static-DP
vectors.

Agent experiments use the existing
[`run_agent_bench.py`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/blob/main/ssd/bench/run_agent_bench.py):

```python
python bench/run_agent_bench.py \
  --qwen --size 32 --gpus 3 --k 7 --f 3 --temp 0 \
  --numseqs 40 --output_len 512 --max_model_len 16384 \
  --agent_data jaxon3062/ssd-agent-workloads \
  --modes base fanout sdraft \
  --out "$MAIN_RUN_DIR/agent_qwen32_o512"
```

The agent dataset was publicly accessible without authentication when this
documentation was audited, but its revision is not pinned. The archived
OpenHands runs failed and are absent from the aggregate agent CSV, so the
archived agent result does not contain all five advertised workloads. The
archived agent logs also predate the current prompt-reservation behavior, so
they are not exact outputs of the pinned `main` tip.

### 6.4 Evaluation

#### Archived Artifacts

The committed empirical-DP run is under
`artifacts/full_20261218_153656/`:

| Path | Contents |
|---|---|
| `replay.csv` | CPU replay split, allocations, hit rates, exclusions, and validation status |
| `calibration_summary.json` | GPU trace-collection settings and engine metrics |
| `calibration.jsonl` | Calibration prompts and generated token IDs |
| `trace/target_events.jsonl` | Raw target verification and lifecycle events |
| `trace/draft_events.jsonl` | Raw predictions, candidate rankings, lookups, and trace overhead events |
| `comparison/experiment_summary.json` | Run list, policy aggregates, invariants, output comparisons, and correctness gate |
| `comparison/*_r?.summary.json` | Per-run wall time, throughput, and engine metrics |
| `comparison/*.jsonl` | Generated token IDs for all SSD runs and the AR reference |
| `comparison/viewer/*.jsonl` | Prompt-enriched copies for the policy viewer |

The comparison runner also writes one `.log` per benchmark when a new run is
executed. Those logs are not committed in the archived directory and remain a
reproducibility gap. The absolute remote paths embedded in
`experiment_summary.json` are historical; use the archived files with matching
basenames instead.

#### Throughput Definitions

End-to-end throughput is requested output tokens divided by wall time around
`llm.generate()`. It includes prefill, the cold first SSD decode, scheduling,
decode, and postprocessing, but excludes model loading and process startup. The
archived policy means are:

| Policy | End-to-end tok/s |
|---|---:|
| Uniform | 43.917 |
| Geometric | 44.212 |
| Static DP | 44.205 |
| Empirical DP | 44.285 |

Warm decode throughput is a separate post-hoc metric. In
`engine_metrics.target_step_times`, values are seconds, index 0 is prefill,
index 1 is the approximately 49-second cold first SSD decode, and index 2 onward
contains warm decode steps. The accepted-suffix array is offset by one relative
to target step times. This command derives the report values from the committed
summaries without changing the benchmark:

```python
python - <<'PY'
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import math
import os

root = (Path(os.environ["WORKSPACE_ROOT"]) /
        "artifacts/full_20261218_153656/comparison")
by_policy = defaultdict(list)

for path in sorted(root.glob("*_r?.summary.json")):
    summary = json.loads(path.read_text())
    metrics = summary["engine_metrics"]
    steps = metrics["target_step_times"]  # seconds
    accepted = metrics["accepted_suffix_lens_with_recovery"]
    assert len(steps) == len(accepted) + 1
    assert summary["metrics"]["total_tokens"] == (
        summary["num_prompts"] * summary["output_length"])

    warm_seconds = math.fsum(steps[2:])
    warm_tokens = summary["metrics"]["total_tokens"] - accepted[0]
    policy = summary["run_name"].rsplit("_r", 1)[0]
    by_policy[policy].append(warm_tokens / warm_seconds)

for policy, values in sorted(by_policy.items()):
    print(f"{policy:12s} mean={mean(values):.3f} runs=" +
          ", ".join(f"{value:.3f}" for value in values))
PY
```

Expected warm means are 96.585 tok/s for uniform, 97.589 for geometric, 98.390
for static DP, and 98.091 for empirical DP. Do not substitute
`target_verify_times`; that excludes handshake and postprocessing. Do not sum
the accepted suffix lengths for the numerator because final suffixes are stored
before per-request output truncation.

#### Correctness

All twelve SSD runs produced identical generated token IDs across policies.
Only 13 of 32 prompts exactly matched the target-only AR reference. Therefore:

- `correctness_gate.passed` is `false`.
- `engine_invariants.autoregressive_exact_match` is `false`.
- `throughput_results_valid` is `false`.
- The runner saves all artifacts and then exits with `RuntimeError`.

The throughput table is a diagnostic measurement, not a correctness-validated
speedup over AR. Numerical precision is one possible explanation for the
AR/SSD discrepancies, but it has not been established as the cause.

### 6.5 Profiling

Profiling is optional and is not used to compute the final throughput table.
The original profiling study under `ssd/profiling/` compares target-only AR,
synchronous SD at `K=5`, and uniform SSD at `K=7`, `F=3`. Its committed results
and timelines are documented in
[`results/profiling_qwen32b/README.md`](results/profiling_qwen32b/README.md).
That study is distinct from the newer fan-out-policy profiling example below.

Do not run `ssd/profiling/run_qwen32b_profiling.sh` wholesale on a shared host.
It has cluster-specific paths, force-overwrites reports, and terminates matching
benchmark processes with `pkill`. Its synchronized `SSD_PROFILE` timer runs are
useful for phase breakdowns but are not valid throughput measurements.

For Nsight Systems, enable NVTX and CUDA profiler windows but leave
`SSD_PROFILE`, `SSD_PROFILE_DRAFT`, and `SSD_PROFILE_TARGET` unset. This avoids
the per-phase CUDA synchronizations that alter asynchronous overlap. The example
captures warm uniform SSD steps 15-45 into a fresh report:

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
following transition step. Static-DP and empirical-DP captures use the same
command with their respective `--flh` and `--flm` vectors and unique output
names. Never reuse a report path or profile concurrently with a throughput run.

The rendered original timelines are committed, but their raw `.nsys-rep` files
are only referenced through W&B and a user-specific gpubox path. They are not
present in this repository.

---

## 7. Experiment Tracking

- **Dashboard:** [W&B report: SSD on Qwen3-32B](https://forge.coreweave.com/wandb/HPML-GOAT/ssd/reports/SSD-on-Qwen3-32B-results-update-Dec-2026---VmlldzoxODQ1Njg2MQ)
- **Platform:** Weights & Biases (CoreWeave Forge)
- **Raw data:** every run's log, generated tokens, `results.csv` and `summary.txt` are committed under `results/`.

---

## 8. Correctness, Trade-offs and Observations

**Correctness check:** we compared the generated token ids of every run. Within a measurement session, all SD and SSD options produce identical tokens on all 128 prompts. Outputs differ between sessions, and AR differs from both SD and SSD, so we claim identical output across options within a session, not exact equality with AR.

**Observations:**

- **Fan-out allocation:** the static DP list gains 1.9% because it raises the hit rate by 3 points; the gain matches what the cost model predicts.
- **Fan-out budget:** gains up to 32 slots, then -12%: the draft step grows by about 4 ms and the target waits even after a hit. The cause of the step is not yet identified.
- **Suffix tree:** the tokens it can copy are mostly ones the draft already predicts, so it does not raise the hit rate; drafting from it always loses 15.7%.
- **Trade-offs:** SSD needs a third GPU; per GPU it does not exceed SD (35.0 vs 36.6 tok/s at batch 1).
- **What did not work:** larger budgets beyond 32 slots, and suffix drafting on the paper's prompts.

Figures: see the final report (Figs. 2 to 6).

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

Team members used Claude Code, ChatGPT and OpenCode. The team set the research direction, the questions, the experiments and the structure of the report, and made each decision through discussion, with the tools as working partners. At the team's request, the tools helped formulate the allocation method, implemented and reviewed code, and drafted the interpretation of results and the report text. The team ran every GPU experiment: all reported numbers come from those runs and their recorded traces, and negative results and correctness failures are kept. The team reviewed all AI-generated code and text and takes responsibility for the implementation, results and conclusions.

---

## 10. License and Citation

The SSD engine is released under the MIT License (see [`ssd/LICENSE`](ssd/LICENSE)); our additions use the same license.

```bibtex
@misc{team37_2026hpml,
  title  = {A Comparison of Ways to Use the Verifier's Time in Speculative Speculative Decoding},
  author = {Angulo, Anibal Jose and Cicekdag, Begum and Koksal, Bartu and Lin, Jason and Lee, Jack},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS}
}
```

**Contact:** open a GitHub Issue.
