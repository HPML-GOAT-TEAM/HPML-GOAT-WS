import json

import pytest

from run_fanout_experiment import (
    aggregate_policy_runs, assert_disjoint_prompts, compare_outputs, load_output_rows,
    load_run_summary, validate_allocation, validate_runner_settings,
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
