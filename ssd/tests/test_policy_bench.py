"""CPU tests for bench/run_policy_bench.py (bench.py runs replaced by canned engine logs).

    python -m pytest tests/test_policy_bench.py
"""
import json
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"


@pytest.fixture
def pb(monkeypatch):
    monkeypatch.setenv("SSD_HF_CACHE", "/tmp")  # bench_paths requires these
    monkeypatch.setenv("SSD_DATASET_DIR", "/tmp")
    monkeypatch.syspath_prepend(str(BENCH))
    import run_policy_bench
    return run_policy_bench


def test_every_list_spends_its_stated_budget(pb):
    for name, (_, flags) in pb.POLICIES.items():
        if "--flh" not in flags:
            continue
        f = int(flags[flags.index("--f") + 1])
        for key in ("--flh", "--flm"):
            i = flags.index(key) + 1
            assert sum(map(int, flags[i:i + pb.K + 1])) == f * (pb.K + 1), name


def test_match_against(pb):
    same, total, prefix = pb.match_against([[1, 2, 3, 4], [5, 6, 7, 8]], [[1, 2, 3, 4], [5, 6, 0, 8]])
    assert (same, total, prefix) == (1, 2, 0.75)


def test_run_then_summarize_and_resume(pb, monkeypatch, tmp_path):
    ran = []

    def fake_run(cmd, log_path):
        ran.append(cmd)
        dump = cmd[cmd.index("--dump_outputs") + 1]
        Path(dump).write_text(json.dumps({"output_ids": [1, 2, 3]}) + "\n")
        tps = 40 if "--spec" not in cmd else 100
        log = f"Final Decode Throughput: {tps}.00tok/s\n"
        if "--async" in cmd:
            log += ("Avg Cache Hits: 0.75\nAvg wait for speculation on Cache Hit (ms): 4.00\n"
                    "Avg wait for speculation on Cache Miss (ms): 24.00\n")
        return log

    monkeypatch.setattr(pb, "run_one", fake_run)
    argv = ["--out", str(tmp_path), "--policies", "ar", "uniform"]
    pb.main(argv)
    pb.main(argv)  # second call skips both
    assert len(ran) == 2
    table = (tmp_path / "summary.txt").read_text().splitlines()
    uniform = next(l for l in table if l.startswith("uniform")).split()
    assert uniform[-2:] == ["1/1", "1.00"] and "9.0" in uniform  # 0.75*4 + 0.25*24
    with pytest.raises(AssertionError):
        pb.main(argv + ["--numseqs", "8"])


def test_prompt_offset_skips_the_first_prompts(pb, monkeypatch):
    import bench_helpers
    monkeypatch.setattr(bench_helpers, "load_dataset_token_ids",
                        lambda name, path, n, input_len, use_chat_template=False: [[i] for i in range(n)])
    assert bench_helpers.load_all_dataset_token_ids("m", 2, 8, offset=3) == [[3], [4]] * 4
