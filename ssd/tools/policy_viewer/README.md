# SSD policy viewer

Offline tooling for inspecting paired SSD policy outputs and clearly separating measured results from replay, synthetic experiments, and offline oracles. The browser reads local files only; it is not a model server and uploads nothing.

## Current architecture

- `index.html` is a dependency-free local viewer. It pairs output records by exact, type-preserving `prompt_ids` or `prompt_id`; positional fallback is disabled.
- `ssd/bench/bench.py` owns model setup, prompt generation, generation, throughput reporting, and optional W&B logging.
- `ssd/bench/bench_helpers.py` loads datasets but currently falls back to random tokens on errors.
- `ssd/ssd/engine/model_runner.py` validates non-uniform fan-out length and derives `MQ_LEN` from `fan_out_list`; hit and miss allocations must have the same fixed budget.
- `ssd/ssd/simulator/trace_replay.py` is CPU-only held-out replay of pre-verification rankings. It does not measure GPU throughput or model outputs.

`bench.py` provides structured output/summary dumping, forwards prompt offsets into dataset loaders, and supports strict dataset loading. This directory does not patch benchmark or engine files.

`apply_local_patches.py` is retained only as a safe compatibility command for old links:

```bash
python3 ssd/tools/policy_viewer/apply_local_patches.py /path/to/HPML-GOAT-WS
```

It performs read-only checks and always states that no files were modified. Add `--require-runner` to make missing paired-run prerequisites an error.

## Provenance

Every displayed result should use exactly one of these labels:

- `gpu-measured`: outputs or throughput directly collected from an actual GPU run.
- `cpu-replayed`: counterfactual evaluation over recorded traces, including `trace_replay.py` results.
- `synthetic`: invented demo data or generated probabilistic studies without recorded model execution.
- `oracle`: target-aware or otherwise unavailable-information upper bounds; never an implementable policy result.

Output JSONL may set `result_provenance` on each row. The viewer also accepts `provenance`, nested metadata, and a manual per-file override for legacy files. Unknown or absent provenance stays visibly `Unspecified`; it is never guessed from a filename.

`run_gpu_pair.sh` adds `result_provenance: "gpu-measured"` and run metadata to every accepted output row. It also creates `summary.json` with the same provenance. CPU and oracle tools must write their own accurate labels rather than reusing that manifest.

## Viewer

Open `index.html` directly in a current Chrome, Firefox, or Safari browser. A web server is not required.

1. Load the reference JSONL and comparison JSONL.
2. Optionally load a structured JSON/JSONL summary.
3. Select a matched prompt.
4. Navigate long token sequences by window, first/next mismatch, or a direct zero-based position.

Decoded text and token windows expand in normal page flow. Token windows are rendering windows, not truncation: all positions remain reachable. Both sides always show the same range, and a missing token on the shorter side is explicit.
Measured comparisons require identical `prompt_ids`/`prompt_id` sets on both sides; positional fallback is intentionally disabled.

Accepted output fields are:

```json
{
  "prompt_ids": [10, 11, 12],
  "prompt_text": "optional decoded input prompt",
  "output_ids": [20, 21, 22],
  "text": "optional decoded text",
  "policy": "reference",
  "dataset": "gsm",
  "dataset_row": 4,
  "split": "unspecified",
  "result_provenance": "gpu-measured"
}
```

`token_ids` and `output.token_ids` are accepted aliases for `output_ids`. `prompt` and `input_text` are accepted aliases for `prompt_text`. A full JSON array of records is also accepted, although JSONL is preferred for benchmark output. The prompt selector and comparison panels show `dataset`, `dataset_row`, and non-default `split` values; `--all` benchmark outputs retain the actual HumanEval, Alpaca, GSM8K, or UltraFeedback source for each prompt rather than collapsing every row to `all`.

Older GPU output files that only contain `prompt_ids` can be copied into viewer-ready JSONL files without modifying the measured originals:

```bash
python enrich_prompt_text.py comparison/*.jsonl \
  --model /path/to/model/snapshot --output-dir comparison/viewer
```

### Structured summaries

The optional summary input accepts one object, an array of objects, or JSONL. Primitive values under `metrics` are displayed. Top-level `runs` or `records` arrays are expanded as additional entries. A minimal example is:

```json
{
  "title": "Held-out allocation replay",
  "result_provenance": "cpu-replayed",
  "metrics": {"heldout_hit_rate": 0.625},
  "notes": "No GPU throughput was measured."
}
```

The summary is independent of paired outputs and cannot silently substitute for them.

## Paired GPU run

The runner compares allocation lists while retaining the engine's existing candidate ranker. It alternates run order across repetitions, requires equal `F * (K + 1)` budgets, and uses the same allocation for hit and miss paths.

```bash
export SSD_REPO=/path/to/HPML-GOAT-WS
export SSD_DATASET_DIR=/path/to/processed_datasets
export OURS_F='6 5 3 3 2 2 1 2' # placeholder, not a learned claim
export REPS=3
bash ssd/tools/policy_viewer/run_gpu_pair.sh
```

Important runner behavior:

- `REFERENCE_F` and `OURS_F` must each contain `K + 1` non-negative integers and each sum to `(K + 1) * F`.
- `DATASET` is one of `all`, `humaneval`, `alpaca`, `c4`, `ultrafeedback`, or `gsm`; it defaults to `all`.
- Strict dataset mode is mandatory. Every selected JSONL is checked for valid `text` rows and enough rows for `OFFSET + NUMSEQS`. Any benchmark log indicating random fallback invalidates the run.
- `SSD_NVTX`, all `SSD_PROFILE*` controls, and `SSD_TRACE_DIR` are unset. Throughput runs therefore do not double as profiling or tracing runs.
- Python optimization is not used, so benchmark assertions remain active.
- Outputs are written to absolute paths under `OUT` (default `./gpu_comparison`) as `reference_rN.jsonl`, `ours_rN.jsonl`, matching logs, and `summary.json`.
- Every output is validated and annotated as GPU-measured only after the benchmark succeeds. Expected row counts are `NUMSEQS` for one dataset and `4 * NUMSEQS` for `all`.

Do not use throughput runs to collect detailed verifier traces. Trace instrumentation and synchronization can alter timing. Collect traces in a separate run and label downstream replay as `cpu-replayed`.

## Interpretation

- An allocation study compares the existing ranker under two fixed, equal-budget allocation lists.
- A CPU replay estimates counterfactual coverage on recorded pre-verification rankings; it does not model policy-induced context changes, staleness, logit drift, or latency.
- An oracle may use target outcomes only as a labeled upper bound.
- Output differences alone do not prove a correctness failure. BF16 and execution paths can diverge; validate invariants, greedy accuracy, and positive-temperature distributions separately.
- Matching final tokens do not prove that decode rounds, candidate preparation, cache behavior, or sampling distributions matched.

## Demo

Load `reference_demo.jsonl` and `ours_demo.jsonl`. They are explicitly synthetic and should show two matched prompts, one identical output, and first mismatch index 2 for prompt 1. Load `summary_demo.json` to exercise synthetic, CPU-replayed, and oracle summary badges. None of the demo values are research results.
