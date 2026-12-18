"""Prepare or run a small trace-on/trace-off overhead comparison.

This is intentionally separate from final policy throughput measurements.
Commands are printed unless --execute is supplied.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, pstdev
import subprocess
import sys


def command(args, name: str, summary: Path, trace_dir: Path | None) -> list[str]:
    values = [
        sys.executable, "bench.py", "--qwen", "--size", "32", "--gpus", str(args.gpus),
        "--spec", "--async", "--k", "7", "--f", "3", "--b", "1", "--temp", "0",
        "--all", "--strict_dataset", "--numseqs", str(args.numseqs),
        "--prompt_offset", str(args.prompt_offset), "--output_len", str(args.output_len),
        "--flh", *(str(value) for value in args.allocation),
        "--flm", *(str(value) for value in args.allocation),
        "--name", name, "--dump_summary", str(summary),
    ]
    if trace_dir is not None:
        values.extend([
            "--trace_dir", str(trace_dir), "--trace_rank_depth", "24",
            "--trace_run_id", name,
        ])
    return values


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=int, nargs=8, default=[3] * 8)
    parser.add_argument("--out", type=Path, default=Path("../../results/fanout_allocation/trace_overhead"))
    parser.add_argument("--numseqs", type=int, default=2)
    parser.add_argument("--prompt_offset", type=int, default=0)
    parser.add_argument("--output_len", type=int, default=64)
    parser.add_argument("--gpus", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def clean_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for variable in (
        "SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_PROFILE_TARGET",
        "SSD_PROFILE_WINDOW", "SSD_NVTX", "SSD_TRACE_DIR",
    ):
        environment.pop(variable, None)
    return environment


def load_summary(path: Path, tracing_enabled: bool, run_name: str) -> dict:
    summary = json.loads(path.read_text())
    if (summary.get("result_provenance") != "gpu-measured" or
            summary.get("run_name") != run_name or
            summary.get("tracing_enabled") is not tracing_enabled):
        raise ValueError(f"invalid trace-overhead summary metadata: {path}")
    throughput = summary.get("metrics", {}).get("throughput_tokens_per_second")
    if (not isinstance(throughput, (int, float)) or isinstance(throughput, bool) or
            not math.isfinite(throughput) or throughput <= 0):
        raise ValueError(f"invalid trace-overhead throughput: {path}")
    return summary


def main():
    args = parse_args()
    if (len(args.allocation) != 8 or sum(args.allocation) != 24 or
            any(value < 0 for value in args.allocation)):
        raise ValueError("allocation must have eight nonnegative entries summing to 24")
    if args.repetitions < 2:
        raise ValueError("at least two repetitions are required to alternate execution order")
    args.out.mkdir(parents=True, exist_ok=True)
    bench_dir = Path(__file__).resolve().parent
    environment = clean_environment()
    runs = []
    for repetition in range(1, args.repetitions + 1):
        modes = [False, True] if repetition % 2 else [True, False]
        for order, tracing_enabled in enumerate(modes, 1):
            label = "trace_on" if tracing_enabled else "trace_off"
            run_name = f"trace_overhead_{'on' if tracing_enabled else 'off'}_r{repetition}"
            summary_path = (args.out / f"{label}_r{repetition}.summary.json").resolve()
            trace_dir = ((args.out / f"trace_events_r{repetition}").resolve()
                         if tracing_enabled else None)
            values = command(args, run_name, summary_path, trace_dir)
            print(f"{label}_r{repetition}: " + " ".join(values), flush=True)
            if args.execute:
                with (args.out / f"{label}_r{repetition}.log").open("w") as log:
                    subprocess.run(
                        values, cwd=bench_dir, env=environment,
                        stdout=log, stderr=subprocess.STDOUT, check=True)
                summary = load_summary(summary_path, tracing_enabled, run_name)
                runs.append({
                    "repetition": repetition,
                    "execution_order": order,
                    "tracing_enabled": tracing_enabled,
                    "throughput_tokens_per_second": summary["metrics"][
                        "throughput_tokens_per_second"],
                    "summary_path": str(summary_path),
                    "trace_dir": str(trace_dir) if trace_dir else None,
                })
    if not args.execute:
        print("Dry run only. Use --execute for the small paired measurement.")
        return

    overhead_events = []
    for run in runs:
        if not run["tracing_enabled"]:
            continue
        draft_events = Path(run["trace_dir"]) / "draft_events.jsonl"
        for line in draft_events.read_text().splitlines():
            event = json.loads(line)
            if event.get("event_type") == "trace_overhead":
                overhead_events.append(event)
    off_by_repetition = {
        run["repetition"]: run["throughput_tokens_per_second"]
        for run in runs if not run["tracing_enabled"]}
    on_by_repetition = {
        run["repetition"]: run["throughput_tokens_per_second"]
        for run in runs if run["tracing_enabled"]}
    paired_deltas = [
        100 * (on_by_repetition[index] / off_by_repetition[index] - 1)
        for index in sorted(off_by_repetition)
    ]
    off_values = list(off_by_repetition.values())
    on_values = list(on_by_repetition.values())
    serialization = [event["serialization_ms"] for event in overhead_events]
    result = {
        "schema_version": 1,
        "result_provenance": "gpu-measured",
        "title": "SSD trace overhead smoke comparison",
        "metrics": {
            "mean_trace_off_throughput_tokens_per_second": mean(off_values),
            "mean_trace_on_throughput_tokens_per_second": mean(on_values),
            "mean_paired_throughput_delta_percent": mean(paired_deltas),
            "population_stddev_paired_delta_percent": pstdev(paired_deltas),
            "mean_trace_serialization_ms": (
                sum(serialization) / len(serialization) if serialization else None),
        },
        "runs": runs,
        "notes": (
            "Small alternating-order overhead measurement only; final policy throughput "
            "runs keep tracing disabled."),
    }
    path = args.out / "trace_overhead_summary.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
