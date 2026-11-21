"""CPU tests for bench/offline_suffix_proxy.py. Run from the repo root:

    python -m pytest tests/test_offline_suffix_proxy.py

The simulate test needs arctic_inference.suffix_decoding and is skipped without it.
"""
import importlib.util
from pathlib import Path

import pytest
import torch

_path = Path(__file__).resolve().parents[1] / "bench" / "offline_suffix_proxy.py"
_spec = importlib.util.spec_from_file_location("offline_suffix_proxy", _path)
px = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(px)


def test_fanout_sets_excludes_spec_and_forces_nomination():
    logits = torch.tensor([9.0, 8.0, 7.0, 6.0, 5.0, 0.0])
    plain, suf = px.fanout_sets(logits, spec=0, nom=5, F=3)
    assert plain == {1, 2, 3}
    assert suf == {5, 1, 2}
    # a nomination equal to the speculated token is wasted
    assert px.fanout_sets(logits, spec=0, nom=0, F=3) == ({1, 2, 3}, {1, 2, 3})


def test_simulate_rescues_copied_token():
    cache_cls = pytest.importorskip("arctic_inference.suffix_decoding").SuffixDecodingCache
    V = 50
    prompt = [10, 11, 12, 40, 1, 2]
    resp = [10, 11, 12, 40]  # copies the prompt; 40 is far down the draft ranking
    logits = torch.zeros(len(resp), V)
    for t, y in enumerate(resp):
        logits[t, (y + 1) % V] = 5.0  # draft is always wrong, so every position rejects
    logits[:, 40] = -5.0
    st = px.simulate(cache_cls, prompt, resp, logits, F=3, min_match=3)
    assert st["rej"] == 4
    assert st["nom_ok"] == 1  # only "10 11 12" is a 3-token match, nominating 40
    assert st["rescued"] == 1 and st["hit_plain"] == 0 and st["hit_suffix"] == 1


def test_normalize_merges_assistant_and_tool_call():
    msgs = [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "ok"},
            {"from": "function_call", "value": '{"name": "f"}'}, {"from": "observation", "value": "r"}]
    out = px._norm(msgs, "from", "value")
    assert [m["role"] for m in out] == ["user", "assistant", "tool"]
    assert out[1]["content"] == 'ok\n{"name": "f"}'
