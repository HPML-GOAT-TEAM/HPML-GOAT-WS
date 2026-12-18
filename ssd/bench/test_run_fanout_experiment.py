import json
from types import SimpleNamespace

import pytest

from run_fanout_experiment import (
    aggregate_policy_runs, assert_disjoint_prompts, build_ar_command, compare_outputs,
    compare_output_sets, evaluate_ar_correctness, load_output_rows, load_run_summary,
    validate_allocation, validate_gpu_topology, validate_runner_settings,
)


def _write(path, prompts):
    path.write_text("\n".join(json.dumps({
        "prompt_ids": prompt, "output_ids": prompt,
    }) for prompt in prompts))


def test_validate_allocation():
    assert validate_allocation("x", [3] * 8, 7, 24) == [3] * 8
    with pytest.raises(ValueError):
        validate_allocation("x", [4] * 8, 7, 24)
    validate_runner_settings(7, 24, 3)
    with pytest.raises(ValueError, match=r"f \* \(K\+1\)"):
        validate_runner_settings(7, 24, 4)
    assert [validate_gpu_topology(total) for total in (2, 3, 5)] == [1, 2, 4]
    with pytest.raises(ValueError, match="KV heads"):
        validate_gpu_topology(4)


def test_prompt_overlap_rejected(tmp_path):
    calibration, heldout = tmp_path / "cal.jsonl", tmp_path / "held.jsonl"
    _write(calibration, [[1, 2], [3]])
    _write(heldout, [[4], [1, 2]])
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_prompts(calibration, heldout)


def test_output_discrepancies_are_reported_not_rejected():
    reference = [{"prompt_ids": [1], "output_ids": [2, 3, 4]}]
    candidate = [{"prompt_ids": [1], "output_ids": [2, 8, 4]}]
    result = compare_outputs(reference, candidate)
    assert result["identical_outputs"] == 0
    assert result["discrepancies"][0]["first_mismatch"] == 1
    assert result["interpretation"] == "diagnostic_only_investigate_discrepancies"


def test_ar_correctness_gate_requires_exact_tokens_for_every_run():
    reference = [{"prompt_ids": [1], "output_ids": [2, 3]}]
    candidates = {
        "uniform_r1": [{"prompt_ids": [1], "output_ids": [2, 3]}],
        "empirical_dp_r1": [{"prompt_ids": [1], "output_ids": [2, 4]}],
    }
    failed = evaluate_ar_correctness(reference, candidates)
    assert failed["passed"] is False
    assert failed["comparisons"]["empirical_dp_r1"]["discrepancies"][0][
        "first_mismatch"] == 1
    candidates["empirical_dp_r1"][0]["output_ids"] = [2, 3]
    assert evaluate_ar_correctness(reference, candidates)["passed"] is True

    wrong_prompts = {"uniform_r1": [{"prompt_ids": [9], "output_ids": [2, 3]}]}
    prompt_failure = evaluate_ar_correctness(reference, wrong_prompts)
    assert prompt_failure["passed"] is False
    assert prompt_failure["comparisons"]["uniform_r1"]["interpretation"] == \
        "invalid_prompt_set"
    assert "gate_error" in compare_output_sets(reference, wrong_prompts)["uniform_r1"]


def test_ar_command_is_target_only(tmp_path):
    args = SimpleNamespace(
        K=7, numseqs=2, prompt_offset=4, output_len=16, dataset="all")
    command = build_ar_command(
        args, tmp_path / "ar.jsonl", tmp_path / "ar.json", ar_gpus=2)
    assert "--spec" not in command and "--async" not in command
    assert command[command.index("--gpus") + 1] == "2"


def test_duplicate_prompts_and_bad_summary_rejected(tmp_path):
    outputs = tmp_path / "outputs.jsonl"
    _write(outputs, [[1], [1]])
    with pytest.raises(ValueError, match="duplicate"):
        load_output_rows(outputs, expected_count=2)

    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({
        "result_provenance": "gpu-measured",
        "run_name": "run",
        "tracing_enabled": False,
        "allocation_hit": [3] * 8,
        "allocation_miss": [3] * 8,
        "metrics": {"throughput_tokens_per_second": 10.0},
    }))
    row = load_run_summary(summary, [3] * 8, repetition=1, order=2)
    assert row["metrics"]["throughput_tokens_per_second"] == 10.0
    assert row["execution_order"] == 2


def test_summary_metadata_mismatch_and_policy_aggregates(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({
        "result_provenance": "gpu-measured", "run_name": "uniform_r1",
        "tracing_enabled": False, "allocation_hit": [3] * 8,
        "allocation_miss": [3] * 8, "K": 7,
        "metrics": {"throughput_tokens_per_second": 10.0},
    }))
    with pytest.raises(ValueError, match="summary K"):
        load_run_summary(
            summary, [3] * 8, repetition=1, order=1, expected={"K": 8})
    aggregates = aggregate_policy_runs([
        {"name": "uniform_r1", "metrics": {"throughput_tokens_per_second": 10.0}},
        {"name": "uniform_r2", "metrics": {"throughput_tokens_per_second": 12.0}},
    ])
    assert aggregates["uniform"]["mean_throughput_tokens_per_second"] == 11.0
    assert aggregates["uniform"]["population_stddev_throughput_tokens_per_second"] == 1.0
    malformed = json.loads(summary.read_text())
    malformed["metrics"]["throughput_tokens_per_second"] = True
    summary.write_text(json.dumps(malformed))
    with pytest.raises(ValueError, match="throughput"):
        load_run_summary(summary, [3] * 8, repetition=1, order=1)
