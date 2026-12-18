import json
import math

import pytest

from ssd.trace_events import TraceEventWriter, prompt_metadata


def test_trace_writer_and_prompt_metadata(tmp_path):
    writer = TraceEventWriter(str(tmp_path), "events.jsonl", "run-1")
    writer.write("test_event", seq_id=3)
    writer.close()
    event = json.loads((tmp_path / "events.jsonl").read_text())
    assert event["run_id"] == "run-1"
    assert event["event_type"] == "test_event"
    assert prompt_metadata([1, 2], 0)["prompt_token_count"] == 2


def test_trace_envelope_and_prompt_identity_are_reserved(tmp_path):
    writer = TraceEventWriter(str(tmp_path), "events.jsonl", "run-1")
    writer.write("actual", run_id="not-the-run", schema_version=99)
    writer.close()
    event = json.loads((tmp_path / "events.jsonl").read_text())
    assert event["run_id"] == "run-1" and event["schema_version"] == 1
    with pytest.raises(ValueError, match="identity"):
        prompt_metadata([1], 0, {"request_id": "override"})


def test_trace_writer_rejects_nonstandard_numbers_and_bad_prompt_identity(tmp_path):
    writer = TraceEventWriter(str(tmp_path), "events.jsonl", "run-1")
    with pytest.raises(ValueError):
        writer.write("bad", score=math.nan)
    writer.close()
    with pytest.raises(ValueError, match="prompt_index"):
        prompt_metadata([1], -1)
    with pytest.raises(ValueError, match="token IDs"):
        prompt_metadata([True], 0)
