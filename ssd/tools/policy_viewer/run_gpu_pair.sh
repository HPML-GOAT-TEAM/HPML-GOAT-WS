#!/usr/bin/env bash
# Paired GPU benchmark launcher. Run from any directory; no tracing is collected.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${SSD_REPO:?Set SSD_REPO to the HPML-GOAT-WS repository root}"
: "${SSD_DATASET_DIR:?Set SSD_DATASET_DIR to the processed dataset directory}"
: "${OURS_F:?Set OURS_F to K+1 space-separated learned fan-outs}"

REFERENCE_F="${REFERENCE_F:-4 4 3 3 2 2 2 4}"
K="${K:-7}"
F="${F:-3}"
NUMSEQS="${NUMSEQS:-8}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
OFFSET="${OFFSET:-32}"
REPS="${REPS:-1}"
DATASET="${DATASET:-all}"
OUT="${OUT:-$(pwd)/gpu_comparison}"
PYTHON="${PYTHON:-python3}"

fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }
for value_name in K F NUMSEQS OUTPUT_LEN OFFSET REPS; do
  value="${!value_name}"
  [[ "$value" =~ ^[0-9]+$ ]] || fail "$value_name must be a non-negative integer (got '$value')"
done
(( K >= 1 && F >= 1 && NUMSEQS >= 1 && OUTPUT_LEN >= 1 && REPS >= 1 )) || fail "K, F, NUMSEQS, OUTPUT_LEN, and REPS must be positive"

read -r -a REF_LIST <<< "$REFERENCE_F"
read -r -a OUR_LIST <<< "$OURS_F"
expected_length=$((K + 1))
expected_budget=$((expected_length * F))

validate_allocation() {
  local name="$1"
  shift
  local -a values=("$@")
  local sum=0 value
  [[ "${#values[@]}" -eq "$expected_length" ]] || fail "$name must contain $expected_length entries (got ${#values[@]})"
  for value in "${values[@]}"; do
    [[ "$value" =~ ^[0-9]+$ ]] || fail "$name entries must be non-negative integers (got '$value')"
    sum=$((sum + value))
  done
  [[ "$sum" -eq "$expected_budget" ]] || fail "$name must sum to $expected_budget (got $sum)"
}
validate_allocation REFERENCE_F "${REF_LIST[@]}"
validate_allocation OURS_F "${OUR_LIST[@]}"

case "$DATASET" in
  all) dataset_args=(--all); datasets=(humaneval/humaneval_data_10000.jsonl alpaca/alpaca_data_10000.jsonl gsm8k/gsm8k_data_10000.jsonl ultrafeedback/ultrafeedback_data_10000.jsonl); expected_rows=$((NUMSEQS * 4)) ;;
  humaneval|alpaca|c4|ultrafeedback) dataset_args=("--$DATASET"); expected_rows="$NUMSEQS"; datasets=("$DATASET/${DATASET}_data_10000.jsonl") ;;
  gsm) dataset_args=(); expected_rows="$NUMSEQS"; datasets=(gsm8k/gsm8k_data_10000.jsonl) ;;
  *) fail "DATASET must be one of: all, humaneval, alpaca, c4, ultrafeedback, gsm" ;;
esac

"$PYTHON" "$SCRIPT_DIR/apply_local_patches.py" --require-runner "$SSD_REPO"

# Strict mode: validate every selected source and requested slice before any GPU starts.
dataset_paths=()
for relative in "${datasets[@]}"; do dataset_paths+=("$SSD_DATASET_DIR/$relative"); done
"$PYTHON" - "$OFFSET" "$NUMSEQS" "${dataset_paths[@]}" <<'PY'
import json
import math
import sys
from pathlib import Path

offset, count = map(int, sys.argv[1:3])
for name in sys.argv[3:]:
    path = Path(name)
    if not path.is_file():
        raise SystemExit(f"Strict dataset check failed: missing {path}")
    rows = 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"Strict dataset check failed: {path}:{line_number}: {error}")
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise SystemExit(f"Strict dataset check failed: {path}:{line_number} lacks string field 'text'")
            rows += 1
    if rows < offset + count:
        raise SystemExit(f"Strict dataset check failed: {path} has {rows} rows; need {offset + count}")
    print(f"Strict dataset OK: {path} ({rows} rows)")
PY

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

# Throughput runs must not inherit profiler/tracing settings from the shell.
unset SSD_NVTX SSD_PROFILE SSD_PROFILE_DRAFT SSD_PROFILE_TARGET SSD_PROFILE_WINDOW SSD_TRACE_DIR

annotate_output() {
  local path="$1" policy="$2" allocation="$3"
  "$PYTHON" - "$path" "$policy" "$allocation" "$DATASET" "$expected_rows" <<'PY'
import json
import os
import sys
from pathlib import Path

path, policy, allocation, dataset, expected_rows = sys.argv[1:]
path = Path(path)
if not path.is_file():
    raise SystemExit(f"Missing benchmark output: {path}")
records = []
for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    record = json.loads(line)
    output_ids = record.get("output_ids")
    if (not isinstance(output_ids, list) or
            any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in output_ids)):
        raise SystemExit(f"{path}:{line_number} lacks a valid output_ids integer array")
    record["result_provenance"] = "gpu-measured"
    metadata = record.setdefault("run_metadata", {})
    if not isinstance(metadata, dict):
        raise SystemExit(f"{path}:{line_number} run_metadata must be an object")
    metadata.update({"policy": policy, "allocation": [int(x) for x in allocation.split()], "dataset": dataset, "tracing": False})
    records.append(record)
if len(records) != int(expected_rows):
    raise SystemExit(f"{path} contains {len(records)} outputs; expected {expected_rows}")
temporary = path.with_suffix(path.suffix + ".tmp")
with temporary.open("w", encoding="utf-8") as destination:
    for record in records:
        destination.write(json.dumps(record, separators=(",", ":")) + "\n")
os.replace(temporary, path)
print(f"GPU-measured output: {path}")
PY
}

for ((rep=1; rep<=REPS; rep++)); do
  if (( rep % 2 == 1 )); then policies=(reference ours); else policies=(ours reference); fi
  for policy in "${policies[@]}"; do
    if [[ "$policy" == reference ]]; then allocation=("${REF_LIST[@]}"); else allocation=("${OUR_LIST[@]}"); fi
    output_path="$OUT/${policy}_r${rep}.jsonl"
    run_summary_path="$OUT/${policy}_r${rep}.summary.json"
    log_path="$OUT/${policy}_r${rep}.log"
    [[ ! -e "$output_path" && ! -e "$run_summary_path" && ! -e "$log_path" ]] || fail "refusing to overwrite outputs in $OUT; choose a new OUT"
    printf 'Round %d: %s F=[%s]\nOutput: %s\nProvenance: GPU-measured\n' "$rep" "$policy" "${allocation[*]}" "$output_path"
    (
      cd "$SSD_REPO/ssd/bench"
      "$PYTHON" bench.py --qwen --size 32 --gpus 3 --spec --async \
        --k "$K" --f "$F" --b 1 --temp 0 "${dataset_args[@]}" \
        --numseqs "$NUMSEQS" --prompt_offset "$OFFSET" --output_len "$OUTPUT_LEN" --strict_dataset \
        --flh "${allocation[@]}" --flm "${allocation[@]}" \
        --name "${policy}_r${rep}" --dump_outputs "$output_path" \
        --dump_summary "$run_summary_path"
    ) 2>&1 | tee "$log_path"
    if grep -Eqi 'falling back to random|adding random tokens|dataset loading failed' "$log_path"; then
      fail "strict dataset mode detected fallback in $log_path; outputs are not accepted"
    fi
    annotate_output "$output_path" "$policy" "${allocation[*]}"
  done
done

summary_path="$OUT/summary.json"
"$PYTHON" - "$summary_path" "$OUT" "$REPS" "$K" "$F" "$NUMSEQS" "$OUTPUT_LEN" "$OFFSET" "$DATASET" "$REFERENCE_F" "$OURS_F" <<'PY'
import json
import math
import sys
from statistics import mean, pstdev
from pathlib import Path

summary_path, out, reps, k, f, numseqs, output_len, offset, dataset, reference, ours = sys.argv[1:]
out = Path(out)
runs = []
for rep in range(1, int(reps) + 1):
    for policy, allocation in (("reference", reference), ("ours", ours)):
        run_summary = out / f"{policy}_r{rep}.summary.json"
        measured = json.loads(run_summary.read_text(encoding="utf-8"))
        expected_allocation = [int(x) for x in allocation.split()]
        expected = {
            "result_provenance": "gpu-measured",
            "run_name": f"{policy}_r{rep}",
            "dataset": dataset,
            "prompt_offset": int(offset),
            "num_prompts": int(numseqs) * (4 if dataset == "all" else 1),
            "K": int(k),
            "allocation_hit": expected_allocation,
            "allocation_miss": expected_allocation,
            "temperature": 0,
            "tracing_enabled": False,
        }
        for key, value in expected.items():
            if measured.get(key) != value:
                raise SystemExit(f"{run_summary}: {key}={measured.get(key)!r}, expected {value!r}")
        throughput = measured.get("metrics", {}).get("throughput_tokens_per_second")
        if (not isinstance(throughput, (int, float)) or isinstance(throughput, bool) or
                not math.isfinite(throughput) or throughput <= 0):
            raise SystemExit(f"No valid throughput measurement found in {run_summary}")
        runs.append({
            "name": f"{policy}_r{rep}",
            "result_provenance": "gpu-measured",
            "metrics": {"throughput_tokens_per_second": throughput},
            "output": str(out / f"{policy}_r{rep}.jsonl"),
            "allocation": expected_allocation,
            "summary": str(run_summary),
        })
aggregates = {}
for policy in ("reference", "ours"):
    values = [run["metrics"]["throughput_tokens_per_second"] for run in runs if run["name"].startswith(policy + "_r")]
    aggregates[policy] = {
        "repetitions": len(values),
        "mean_throughput_tokens_per_second": mean(values),
        "population_stddev_throughput_tokens_per_second": pstdev(values),
    }
summary = {
    "schema_version": 1,
    "title": "Paired SSD GPU comparison",
    "result_provenance": "gpu-measured",
    "metrics": {"repetitions": int(reps), "K": int(k), "F": int(f), "prompts_per_dataset": int(numseqs), "output_length": int(output_len), "prompt_offset": int(offset)},
    "dataset": dataset,
    "tracing": False,
    "runs": runs,
    "policy_aggregates": aggregates,
}
Path(summary_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"Structured GPU-measured summary: {summary_path}")
PY

printf 'Complete. Load %s/reference_r1.jsonl and %s/ours_r1.jsonl in index.html.\n' "$OUT" "$OUT"
printf 'Optional structured summary: %s\n' "$summary_path"
