"""Versioned JSONL event writer for opt-in SSD research traces."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter, time_ns
from typing import Any


TRACE_SCHEMA_VERSION = 1


class TraceEventWriter:
    def __init__(self, trace_dir: str, filename: str, run_id: str):
        path = Path(trace_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.path = path / filename
        self.run_id = run_id
        self._file = self.path.open("w", buffering=1)

    def write(self, event_type: str, **payload: Any) -> float:
        start = perf_counter()
        record = {
            **payload,
            "schema_version": TRACE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "event_type": event_type,
            "timestamp_ns": time_ns(),
        }
        self._file.write(
            json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        return (perf_counter() - start) * 1000

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def prompt_metadata(prompt: str | list[int], prompt_index: int, metadata: dict | None = None) -> dict:
    """Build stable request metadata without requiring a tokenizer here."""
    import hashlib

    if (not isinstance(prompt_index, int) or isinstance(prompt_index, bool) or
            prompt_index < 0):
        raise ValueError("prompt_index must be a nonnegative integer")
    if isinstance(prompt, list):
        if any(not isinstance(token, int) or isinstance(token, bool) or token < 0
               for token in prompt):
            raise ValueError("prompt token IDs must be nonnegative integers")
        encoded = ",".join(str(token) for token in prompt).encode("ascii")
        token_count = len(prompt)
    else:
        encoded = prompt.encode("utf-8")
        token_count = None
    reserved = {
        "prompt_index", "prompt_hash", "prompt_token_count", "schema_version",
        "run_id", "event_type", "timestamp_ns", "seq_id", "request_id",
    }
    if metadata and reserved & metadata.keys():
        raise ValueError("request metadata cannot override prompt identity fields")
    result = {
        "prompt_index": prompt_index,
        "prompt_hash": hashlib.sha256(encoded).hexdigest(),
        "prompt_token_count": token_count,
    }
    if metadata:
        result = {**metadata, **result}
    return result
