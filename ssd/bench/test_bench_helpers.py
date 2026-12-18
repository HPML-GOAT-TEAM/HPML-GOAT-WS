from types import SimpleNamespace

import pytest

import bench_helpers


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def test_prompt_offset_and_strict_count(tmp_path, monkeypatch):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("".join(
        f'{{"text":"row-{index}"}}\n' for index in range(5)))
    monkeypatch.setitem(bench_helpers.DATASET_PATHS, "test", str(dataset))
    monkeypatch.setattr(bench_helpers.AutoTokenizer, "from_pretrained", lambda _: FakeTokenizer())
    rows = bench_helpers.load_dataset_token_ids(
        "test", "model", 2, 1, prompt_offset=2, strict=True)
    assert rows == [FakeTokenizer().encode("row-2"), FakeTokenizer().encode("row-3")]


def test_strict_mode_rejects_missing_and_short_data(tmp_path, monkeypatch):
    monkeypatch.setitem(bench_helpers.DATASET_PATHS, "missing", str(tmp_path / "missing.jsonl"))
    with pytest.raises(FileNotFoundError):
        bench_helpers.load_dataset_token_ids("missing", "model", 1, 1, strict=True)

    dataset = tmp_path / "short.jsonl"
    dataset.write_text('{"text":"only"}\n')
    monkeypatch.setitem(bench_helpers.DATASET_PATHS, "short", str(dataset))
    monkeypatch.setattr(bench_helpers.AutoTokenizer, "from_pretrained", lambda _: FakeTokenizer())
    with pytest.raises(ValueError, match="expected 2"):
        bench_helpers.load_dataset_token_ids("short", "model", 2, 1, strict=True)


def test_legacy_mode_keeps_random_fallback(monkeypatch):
    args = SimpleNamespace(
        example=False, random=False, chat_template=False, eagle=False, all=False,
        humaneval=False, alpaca=False, c4=False, ultrafeedback=False,
        numseqs=2, input_len=3, prompt_offset=0, strict_dataset=False,
    )
    monkeypatch.setitem(bench_helpers.DATASET_PATHS, "gsm", "/definitely/missing")
    _, token_ids, _ = bench_helpers.generate_benchmark_inputs(args, "model")
    assert len(token_ids) == 2 and all(len(row) == 3 for row in token_ids)


def test_all_dataset_legacy_mode_pads_short_sources(monkeypatch):
    monkeypatch.setattr(
        bench_helpers, "load_dataset_token_ids",
        lambda *args, **kwargs: [[1]],
    )
    rows = bench_helpers.load_all_dataset_token_ids(
        "model", num_prompts_per_dataset=2, input_len=3)
    assert len(rows) == 8
    assert all(len(row) == 3 for row in rows if row != [1])
