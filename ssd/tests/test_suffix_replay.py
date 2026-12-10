"""CPU tests for bench/suffix_replay.py on hand-worked rounds. Needs arctic-inference.

    python -m pytest tests/test_suffix_replay.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from suffix_replay import replay, stats


# y repeats the prompt, so the suffix tree is right at every position after the first few tokens.
PROMPT = list(range(100, 120))
Y = list(range(100, 110))


def test_pure_ssd_rounds_and_hits():
    ranks = [0, 0, 0, 1, 0, 0, 5, 0, 0, 0]  # y[0] is from prefill; rejections at t=3 (rank 1) and t=6 (rank 5)
    r = replay(PROMPT, Y, ranks, K=7, F=3)
    assert [x["k"] for x in r] == [2, 2, 3]
    assert [x["hit"] for x in r] == [False, True, False]  # first round is JIT; rank 1 is in the top 3; rank 5 is not
    assert [x["jit"] for x in r] == [True, False, True]
    assert r[1]["nom"] == "rescue"  # the tree had the token (it is copied from the prompt) and the top 3 did not


def test_suffix_draft_on_a_miss_replaces_the_jit_draft():
    ranks = [0] + [9] * 9  # the draft is always wrong
    off = replay(PROMPT, Y, ranks, K=3, F=3)
    on = replay(PROMPT, Y, ranks, K=3, F=3, mode="miss")
    assert all(x["k"] == 0 and x["jit"] for x in off)
    assert any(x["sfx"] and not x["jit"] and x["k"] > 0 for x in on) and len(on) < len(off)


def test_full_acceptance_does_not_exclude_the_draft_argmax():
    r = replay(PROMPT, Y, [0] * 10, K=3, F=3)
    assert [x["k"] for x in r] == [3, 3, 1] and r[1]["hit"]


def test_force_miss_and_speed():
    r = replay(PROMPT, Y, [0] * 10, K=3, F=3, force_miss=1.0)
    assert not any(x["hit"] for x in r)
    assert stats(r, 0.5)["speed"] == 8 / (2 + 0.5 * 2)  # the cut-off last round is not counted
