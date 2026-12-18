"""CPU tests for the agent-workload bench: the --agent prompt loader and
bench/run_agent_bench.py (with bench.py runs replaced by canned engine logs).

    python -m pytest tests/test_agent_bench.py
"""
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"


@pytest.fixture
def helpers(monkeypatch):
    monkeypatch.setenv("SSD_HF_CACHE", "/tmp")  # bench_paths requires these
    monkeypatch.setenv("SSD_DATASET_DIR", "/tmp")
    monkeypatch.syspath_prepend(str(BENCH))
    import bench_helpers
    return bench_helpers


class FakeTokenizer:
    """One token per character; the 'template' is role:content joined by '|'."""
    @staticmethod
    def from_pretrained(path):
        assert path == "target-model"
        return FakeTokenizer()

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize, enable_thinking):
        assert add_generation_prompt and not tokenize and enable_thinking is False
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|assistant:"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(ch) for ch in text]


def test_load_agent_token_ids_renders_with_target_template(helpers, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(helpers, "AutoTokenizer", FakeTokenizer)
    (tmp_path / "hermes_fc").mkdir()
    rows = [{"messages": [{"role": "user", "content": "hi"}]},                        # 15 chars
            {"messages": [{"role": "user", "content": "x" * 50}]},                    # too long
            {"messages": [{"role": "system", "content": "s"}, {"role": "tool", "content": "t"}]}]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "hermes_fc" / "test-00000-of-00001.parquet")
    got = helpers.load_agent_token_ids("hermes_fc", str(tmp_path), 3, 30, "target-model")
    assert ["".join(map(chr, p)) for p in got] == ["user:hi|assistant:", "system:s|tool:t|assistant:"]
    assert "skipped 1 of 3" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="no prompt fits"):
        helpers.load_agent_token_ids("hermes_fc", str(tmp_path), 3, 5, "target-model")


def test_parse_llama3_prompt(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from build_agent_dataset import parse_llama3_prompt
    h = lambda role: f"<|start_header_id|>{role}<|end_header_id|>\n\n"
    text = ("<|begin_of_text|>" + h("system") + "Cutting Knowledge Date: December 2023\nToday Date: 21 Nov 2026\n\n"
            + "<|eot_id|>" + h("user") + "run ls<|eot_id|>" + h("assistant") + "ls -la<|eot_id|>"
            + h("ipython") + '"a.py\\nb.py"<|eot_id|>' + h("assistant"))
    assert parse_llama3_prompt(text) == [  # date-only system block dropped, tool output JSON-decoded
        {"role": "user", "content": "run ls"}, {"role": "assistant", "content": "ls -la"},
        {"role": "tool", "content": "a.py\nb.py"}]


FAKE_LOG = """Final Prefill Throughput: 900tok/s
Final Decode Throughput: {tps}tok/s
[metrics] Avg Tokens per step (incl recovery): 3.50
[metrics] Avg Fraction of Speculated Tokens Accepted: 0.36
[metrics] Avg Cache Hits: 0.80
"""


@pytest.fixture
def driver(helpers):
    import run_agent_bench
    return run_agent_bench


def test_parse_args_defaults_and_smoke(driver):
    a = driver.parse_args(["--qwen"])
    assert (a.size, a.gpus, a.output_len, a.numseqs, a.agent) == ("32", 3, 512, 40, driver.AGENT_CONFIGS)
    assert driver.parse_args([]).gpus == 5  # Llama-70B: TP=4 + draft
    s = driver.parse_args(["--qwen", "--smoke"])
    assert (s.numseqs, s.agent, s.out) == (10, ["agentinstruct_os_db"], "agent_results/qwen32_o512_smoke")
    assert driver.parse_args(["--qwen", "--smoke", "--agent", "openhands", "swe_agent"]).agent == ["openhands"]


def test_build_cmd(driver):
    a = driver.parse_args(["--qwen", "--wandb", "--group", "g"])
    cmd = driver.build_cmd(a, "openhands", "sdraft")
    s = " ".join(cmd[2:])
    assert s.startswith(f"{driver.BENCH_DIR}/bench.py --qwen --size 32 --gpus 3 --spec --async --k 7 --f 3")
    assert "--agent openhands --suffix_draft miss" in s and "--output_len 512" in s and s.endswith("--wandb --group g")


def test_run_one_streams_and_saves(driver, tmp_path):
    out = driver.run_one([sys.executable, "-c", "print('Final Decode Throughput: 7tok/s')"], tmp_path / "x.log")
    assert driver.parse_metrics(out)["decode_tok_s"] == "7"
    assert (tmp_path / "x.log").read_text() == out


def test_main_collects_resumes_and_reports(driver, tmp_path, monkeypatch, capsys):
    calls = []
    def fake_run_one(cmd, log_path):
        calls.append(cmd)
        if "hermes_fc" in cmd and "--suffix" in cmd:
            return "Traceback: boom"
        return FAKE_LOG.format(tps=120 if "--suffix" in cmd else 100)
    monkeypatch.setattr(driver, "run_one", fake_run_one)
    argv = ["--qwen", "--agent", "openhands", "hermes_fc", "--modes", "base", "fanout", "--out", str(tmp_path)]
    with pytest.raises(SystemExit):  # hermes_fc/fanout fails
        driver.main(argv)
    rows = (tmp_path / "results.csv").read_text().splitlines()
    assert rows[0].startswith("workload,mode,numseqs,output_len,decode_tok_s")
    assert rows[1:] == ["openhands,base,40,512,100,3.50,0.36,0.80" + "," * 9, "openhands,fanout,40,512,120,3.50,0.36,0.80" + "," * 9,
                        "hermes_fc,base,40,512,100,3.50,0.36,0.80" + "," * 9]
    speed = (tmp_path / "speedup.txt").read_text()
    assert "1.200" in speed and "failed runs: hermes_fc/fanout" in capsys.readouterr().out
    calls.clear()
    with pytest.raises(SystemExit):  # rerun: only the failed run is retried
        driver.main(argv)
    assert len(calls) == 1 and "hermes_fc" in calls[0]
