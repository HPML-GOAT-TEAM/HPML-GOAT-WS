"""Run equal-budget allocation policies and build a structured GPU summary.

Commands are printed by default. Pass --execute only after models, datasets, and
GPUs are confirmed available. Tracing is intentionally disabled in these final
throughput commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, pstdev
import subprocess
import sys
from typing import Iterable


UNIFORM = [3, 3, 3, 3, 3, 3, 3, 3]
GEOMETRIC = [4, 4, 3, 3, 2, 2, 2, 4]
STATIC_DP = [6, 5, 3, 3, 2, 2, 1, 2]


def validate_allocation(name: str, allocation: Iterable[int], K: int, M: int) -> list[int]:
    values = list(allocation)
    if len(values) != K + 1:
        raise ValueError(f"{name} must contain K+1={K+1} entries")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values):
        raise ValueError(f"{name} must contain nonnegative integers")
    if sum(values) != M:
        raise ValueError(f"{name} must sum to M={M}; got {sum(values)}")
    return values


def prompt_hash(prompt_ids: list[int]) -> str:
    payload = ",".join(str(token) for token in prompt_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def load_output_rows(path: Path, expected_count: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty output file: {path}")
    hashes = []
    for row in rows:
        prompt_ids, output_ids = row.get("prompt_ids"), row.get("output_ids")
        if not isinstance(prompt_ids, list) or not isinstance(output_ids, list):
            raise ValueError(f"invalid prompt/output row in {path}")
        if any(not isinstance(token, int) or isinstance(token, bool) or token < 0
               for token in prompt_ids + output_ids):
            raise ValueError(f"non-integer token ID in {path}")
        hashes.append(prompt_hash(prompt_ids))
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"{path} has {len(rows)} rows; expected {expected_count}")
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"duplicate prompt hashes in {path}")
    return rows


def load_run_summary(
    path: Path,
    allocation: list[int] | None,
    repetition: int,
    order: int,
    expected: dict | None = None,
) -> dict:
    summary = json.loads(path.read_text())
    if summary.get("result_provenance") != "gpu-measured":
        raise ValueError(f"invalid GPU provenance in {path}")
    metrics = summary.get("metrics")
    throughput = metrics.get("throughput_tokens_per_second") if isinstance(metrics, dict) else None
    if (not isinstance(throughput, (int, float)) or isinstance(throughput, bool) or
            not math.isfinite(throughput) or throughput <= 0):
        raise ValueError(f"missing throughput metrics in {path}")
    if summary.get("tracing_enabled") is not False:
        raise ValueError(f"throughput summary must have tracing disabled: {path}")
    if summary.get("allocation_hit") != allocation or summary.get("allocation_miss") != allocation:
        raise ValueError(f"summary allocation does not match requested policy: {path}")
    if expected is not None:
        for key, value in expected.items():
            if summary.get(key) != value:
                raise ValueError(
                    f"summary {key}={summary.get(key)!r} does not match "
                    f"expected {value!r}: {path}")
    return {
        "name": summary.get("run_name", path.stem),
        "result_provenance": "gpu-measured",
        "allocation": allocation,
        "repetition": repetition,
        "execution_order": order,
        "metrics": metrics,
        "summary_path": str(path.resolve()),
    }


def aggregate_policy_runs(runs: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[float]] = {}
    for run in runs:
        policy = run["name"].rsplit("_r", 1)[0]
        grouped.setdefault(policy, []).append(
            run["metrics"]["throughput_tokens_per_second"])
    return {
        policy: {
            "repetitions": len(values),
            "mean_throughput_tokens_per_second": mean(values),
            "population_stddev_throughput_tokens_per_second": pstdev(values),
        }
        for policy, values in grouped.items()
    }


def validate_runner_settings(K: int, M: int, fan_out: int) -> None:
    if M != fan_out * (K + 1):
        raise ValueError(f"M must equal f * (K+1)={fan_out * (K + 1)}; got {M}")


def validate_gpu_topology(total_gpus: int) -> int:
    if not 2 <= total_gpus <= 8:
        raise ValueError("async SSD requires 2 to 8 total GPUs")
    target_tp = total_gpus - 1
    if 8 % target_tp:
        raise ValueError(
            "Qwen3-32B target tensor parallelism must divide its 8 KV heads; "
            f"unsupported total GPU count {total_gpus}")
    return target_tp


def assert_disjoint_prompts(calibration: Path, heldout: Path) -> None:
    calibration_hashes = {prompt_hash(row["prompt_ids"]) for row in load_output_rows(calibration)}
    heldout_hashes = {prompt_hash(row["prompt_ids"]) for row in load_output_rows(heldout)}
    overlap = calibration_hashes & heldout_hashes
    if overlap:
        raise ValueError(f"calibration and held-out prompts overlap ({len(overlap)} hashes)")


def common_prefix(left: list[int], right: list[int]) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        count += 1
    return count


def compare_outputs(reference: list[dict], candidate: list[dict]) -> dict:
    reference_by_prompt = {prompt_hash(row["prompt_ids"]): row for row in reference}
    candidate_by_prompt = {prompt_hash(row["prompt_ids"]): row for row in candidate}
    if reference_by_prompt.keys() != candidate_by_prompt.keys():
        raise ValueError("policy runs do not contain identical prompt hashes")
    identical = 0
    prefix_fractions = []
    discrepancies = []
    for identity, left in reference_by_prompt.items():
        right = candidate_by_prompt[identity]
        left_ids, right_ids = left["output_ids"], right["output_ids"]
        prefix = common_prefix(left_ids, right_ids)
        if left_ids == right_ids:
            identical += 1
        else:
            discrepancies.append({
                "prompt_hash": identity,
                "first_mismatch": prefix,
                "reference_length": len(left_ids),
                "candidate_length": len(right_ids),
            })
        denominator = max(len(left_ids), len(right_ids), 1)
        prefix_fractions.append(prefix / denominator)
    return {
        "matched_prompts": len(reference_by_prompt),
        "identical_outputs": identical,
        "mean_common_prefix_fraction": sum(prefix_fractions) / len(prefix_fractions),
        "discrepancies": discrepancies,
        "interpretation": "diagnostic_only_investigate_discrepancies",
    }


def evaluate_ar_correctness(
    reference: list[dict], candidates: dict[str, list[dict]],
) -> dict:
    comparisons = compare_output_sets(reference, candidates)
    expected_count = len(reference)
    passed = all(
        comparison["matched_prompts"] == expected_count and
        comparison["identical_outputs"] == expected_count and
        not comparison["discrepancies"]
        for comparison in comparisons.values()
    )
    return {
        "passed": passed,
        "reference": "target_only_autoregressive_greedy",
        "requirement": "exact_output_token_match_for_every_prompt_and_ssd_run",
        "comparisons": comparisons,
    }


def compare_output_sets(reference: list[dict], candidates: dict[str, list[dict]]) -> dict:
    comparisons = {}
    for run_name, rows in candidates.items():
        try:
            comparisons[run_name] = compare_outputs(reference, rows)
        except ValueError as error:
            comparisons[run_name] = {
                "matched_prompts": 0,
                "identical_outputs": 0,
                "mean_common_prefix_fraction": 0.0,
                "discrepancies": [],
                "gate_error": str(error),
                "interpretation": "invalid_prompt_set",
            }
    return comparisons


def build_command(args, name: str, allocation: list[int], output: Path, summary: Path) -> list[str]:
    command = [
        sys.executable, "bench.py", "--qwen", "--size", "32", "--gpus", str(args.gpus),
        "--spec", "--async", "--k", str(args.K), "--f", str(args.f), "--b", "1",
        "--temp", "0", "--numseqs", str(args.numseqs), "--prompt_offset",
        str(args.prompt_offset), "--output_len", str(args.output_len), "--strict_dataset",
        "--flh", *(str(value) for value in allocation),
        "--flm", *(str(value) for value in allocation),
        "--name", name, "--dump_outputs", str(output), "--dump_summary", str(summary),
    ]
    command.append(f"--{args.dataset}")
    return command


def build_ar_command(args, output: Path, summary: Path, ar_gpus: int) -> list[str]:
    command = [
        sys.executable, "bench.py", "--qwen", "--size", "32", "--gpus", str(ar_gpus),
        "--k", str(args.K), "--b", "1", "--temp", "0",
        "--numseqs", str(args.numseqs), "--prompt_offset", str(args.prompt_offset),
        "--output_len", str(args.output_len), "--strict_dataset",
        "--name", "autoregressive_reference", "--dump_outputs", str(output),
        "--dump_summary", str(summary),
    ]
    command.append(f"--{args.dataset}")
    return command


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--empirical", type=int, nargs=8, required=True)
    parser.add_argument("--out", type=Path, default=Path("../../results/fanout_allocation/gpu"))
    parser.add_argument("--dataset", choices=["all", "humaneval", "alpaca", "c4", "ultrafeedback"], default="all")
    parser.add_argument("--numseqs", type=int, default=8)
    parser.add_argument("--prompt_offset", type=int, default=32)
    parser.add_argument("--output_len", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--gpus", type=int, default=3)
    parser.add_argument("--K", type=int, default=7)
    parser.add_argument("--M", type=int, default=24)
    parser.add_argument("--f", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--calibration-outputs", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.prompt_offset < 0 or args.repetitions < 1:
        raise ValueError("prompt_offset must be nonnegative and repetitions positive")
    validate_runner_settings(args.K, args.M, args.f)
    ar_gpus = validate_gpu_topology(args.gpus)
    policies = {
        "uniform": validate_allocation("uniform", UNIFORM, args.K, args.M),
        "geometric": validate_allocation("geometric", GEOMETRIC, args.K, args.M),
        "static_dp": validate_allocation("static_dp", STATIC_DP, args.K, args.M),
        "empirical_dp": validate_allocation("empirical_dp", args.empirical, args.K, args.M),
    }
    if args.execute:
        args.out.mkdir(parents=True, exist_ok=True)
    bench_dir = Path(__file__).resolve().parent
    environment = os.environ.copy()
    for variable in (
        "SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_PROFILE_TARGET",
        "SSD_PROFILE_WINDOW", "SSD_NVTX", "SSD_TRACE_DIR",
    ):
        environment.pop(variable, None)

    outputs_by_run = {}
    measured_runs = []
    expected_count = args.numseqs * (4 if args.dataset == "all" else 1)
    ar_output = (args.out / "autoregressive_reference.jsonl").resolve()
    ar_summary = (args.out / "autoregressive_reference.summary.json").resolve()
    for repetition in range(1, args.repetitions + 1):
        names = list(policies)
        if repetition % 2 == 0:
            names.reverse()
        for order, name in enumerate(names, 1):
            run_name = f"{name}_r{repetition}"
            output = (args.out / f"{run_name}.jsonl").resolve()
            summary = (args.out / f"{run_name}.summary.json").resolve()
            command = build_command(args, run_name, policies[name], output, summary)
            print(" ".join(command), flush=True)
            if args.execute:
                log_path = args.out / f"{run_name}.log"
                with log_path.open("w") as log:
                    subprocess.run(
                        command, cwd=bench_dir, env=environment,
                        stdout=log, stderr=subprocess.STDOUT, check=True)
                outputs_by_run[run_name] = load_output_rows(output, expected_count)
                measured_run = load_run_summary(
                    summary, policies[name], repetition, order, expected={
                        "run_name": run_name,
                        "model_family": "qwen",
                        "model_size": "32",
                        "gpus": args.gpus,
                        "speculative_decoding": True,
                        "async_speculative_decoding": True,
                        "batch_size": 1,
                        "output_length": args.output_len,
                        "K": args.K,
                        "dataset": args.dataset,
                        "prompt_offset": args.prompt_offset,
                        "num_prompts": expected_count,
                        "temperature": 0,
                    })
                measured_run["output_path"] = str(output)
                measured_runs.append(measured_run)

    ar_command = build_ar_command(args, ar_output, ar_summary, ar_gpus)
    print(" ".join(ar_command), flush=True)
    ar_run = None
    ar_rows = None
    if args.execute:
        with (args.out / "autoregressive_reference.log").open("w") as log:
            subprocess.run(
                ar_command, cwd=bench_dir, env=environment,
                stdout=log, stderr=subprocess.STDOUT, check=True)
        ar_rows = load_output_rows(ar_output, expected_count)
        ar_run = load_run_summary(
            ar_summary, None, repetition=1, order=0, expected={
                "run_name": "autoregressive_reference",
                "model_family": "qwen",
                "model_size": "32",
                "gpus": ar_gpus,
                "speculative_decoding": False,
                "async_speculative_decoding": False,
                "batch_size": 1,
                "output_length": args.output_len,
                "K": args.K,
                "dataset": args.dataset,
                "prompt_offset": args.prompt_offset,
                "num_prompts": expected_count,
                "temperature": 0,
            })
        ar_run["output_path"] = str(ar_output)

    if not args.execute:
        print("Dry run only. Re-run with --execute after reviewing commands.")
        return

    correctness_gate = evaluate_ar_correctness(ar_rows, outputs_by_run)
    first_uniform = outputs_by_run["uniform_r1"]
    comparisons = compare_output_sets(first_uniform, {
        run_name: rows for run_name, rows in outputs_by_run.items()
        if run_name != "uniform_r1"
    })
    if args.calibration_outputs is not None:
        for output_path in [
            *(args.out / f"{run_name}.jsonl" for run_name in outputs_by_run),
            ar_output,
        ]:
            assert_disjoint_prompts(args.calibration_outputs, output_path)
    result = {
        "schema_version": 1,
        "result_provenance": "gpu-measured",
        "runs": measured_runs,
        "autoregressive_reference": ar_run,
        "policy_aggregates": aggregate_policy_runs(measured_runs),
        "policies": policies,
        "settings": {
            "K": args.K, "M": args.M, "batch_size": 1, "temperature": 0,
            "dataset": args.dataset, "prompt_offset": args.prompt_offset,
            "tracing_enabled": False, "ssd_gpus": args.gpus,
            "ar_gpus": ar_gpus,
        },
        "engine_invariants": {
            "equal_budget": True,
            "same_prompt_hashes": (
                all(
                    comparison["matched_prompts"] == expected_count and
                    "gate_error" not in comparison
                    for comparison in comparisons.values()) and
                all(
                    comparison["matched_prompts"] == expected_count and
                    "gate_error" not in comparison
                    for comparison in correctness_gate["comparisons"].values())),
            "autoregressive_exact_match": correctness_gate["passed"],
            "positive_temperature_correctness": "not_evaluated",
        },
        "correctness_gate": correctness_gate,
        "throughput_results_valid": correctness_gate["passed"],
        "output_comparisons": comparisons,
        "counterfactual_replay_warning": (
            "CPU replay is exact for the recorded extended ranking only. Tied logits can "
            "make runtime torch.topk at a different fan-out select a different subset; "
            "replay also does not model policy-induced context, cache, scheduling, or "
            "numerical changes."),
    }
    result_path = args.out / "experiment_summary.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {result_path}")
    if not correctness_gate["passed"]:
        raise RuntimeError(
            f"AR correctness gate failed; throughput results are invalid (see {result_path})")


if __name__ == "__main__":
    main()
