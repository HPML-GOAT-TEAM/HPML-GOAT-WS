import json
import math

import pytest

import run_trace_overhead


def test_clean_environment_removes_profiling_and_trace_controls(monkeypatch):
    for name in (
        "SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_PROFILE_TARGET",
        "SSD_PROFILE_WINDOW", "SSD_NVTX", "SSD_TRACE_DIR",
    ):
        monkeypatch.setenv(name, "1")
    environment = run_trace_overhead.clean_environment()
    assert not any(name.startswith("SSD_PROFILE") for name in environment)
    assert "SSD_NVTX" not in environment and "SSD_TRACE_DIR" not in environment


def test_load_summary_checks_trace_mode(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({
        "result_provenance": "gpu-measured",
        "run_name": "trace_overhead_on_r1",
        "tracing_enabled": True,
        "metrics": {"throughput_tokens_per_second": 10.0},
    }))
    assert run_trace_overhead.load_summary(
        path, True, "trace_overhead_on_r1")["tracing_enabled"] is True
    with pytest.raises(ValueError, match="metadata"):
        run_trace_overhead.load_summary(path, False, "trace_overhead_on_r1")
    summary = json.loads(path.read_text())
    summary["metrics"]["throughput_tokens_per_second"] = math.inf
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="throughput"):
        run_trace_overhead.load_summary(path, True, "trace_overhead_on_r1")
