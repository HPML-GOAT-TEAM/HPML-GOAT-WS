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


def test_all_dataset_loader_preserves_actual_sources_and_rows(monkeypatch):
    monkeypatch.setattr(
        bench_helpers, "load_dataset_token_ids",
        lambda dataset, *args, **kwargs: [[len(dataset)], [len(dataset) + 1]],
    )
    prompts, metadata = bench_helpers.load_all_dataset_token_ids(
        "model", num_prompts_per_dataset=2, input_len=3,
        prompt_offset=4, strict=True, return_metadata=True)
    assert len(prompts) == 8
    assert [(row["dataset"], row["dataset_row"]) for row in metadata] == [
        ("humaneval", 4), ("humaneval", 5),
        ("alpaca", 4), ("alpaca", 5),
        ("gsm", 4), ("gsm", 5),
        ("ultrafeedback", 4), ("ultrafeedback", 5),
    ]


def test_generation_metadata_preserves_single_dataset_source(monkeypatch):
    args = SimpleNamespace(
        all=False, numseqs=2, input_len=3, prompt_offset=7, humaneval=True, alpaca=False,
        c4=False, ultrafeedback=False, random=False, example=False,
    )
    monkeypatch.setattr(
        bench_helpers, "load_dataset_token_ids",
        lambda *args, **kwargs: [[1], [2]],
    )
    _, prompts, _, metadata = bench_helpers.generate_benchmark_inputs(
        args, "model", return_metadata=True)
    assert prompts == [[1], [2]]
    assert metadata == [
        {"dataset": "humaneval", "dataset_row": 7, "split": "unspecified"},
        {"dataset": "humaneval", "dataset_row": 8, "split": "unspecified"},
    ]


def test_fallback_generation_is_labeled_random(monkeypatch):
    args = SimpleNamespace(
        all=False, numseqs=2, input_len=3, prompt_offset=0,
        humaneval=True, alpaca=False, c4=False, ultrafeedback=False,
        random=False, example=False, chat_template=False, eagle=False,
        strict_dataset=False,
    )
    monkeypatch.setattr(bench_helpers, "load_dataset_token_ids", lambda *args, **kwargs: None)
    _, _, _, metadata = bench_helpers.generate_benchmark_inputs(
        args, "model", return_metadata=True)
    assert metadata == [
        {"dataset": "random", "dataset_row": None, "split": "fallback"},
        {"dataset": "random", "dataset_row": None, "split": "fallback"},
    ]


def test_all_dataset_metadata_labels_padding_as_random(monkeypatch):
    monkeypatch.setattr(
        bench_helpers, "load_dataset_token_ids",
        lambda dataset, *args, **kwargs: [[1]] if dataset == "humaneval" else None,
    )
    prompts, metadata = bench_helpers.load_all_dataset_token_ids(
        "model", num_prompts_per_dataset=2, input_len=3, return_metadata=True)
    assert len(prompts) == len(metadata) == 8
    assert metadata[0] == {
        "dataset": "humaneval", "dataset_row": 0, "split": "unspecified",
    }
    assert all(row == {
        "dataset": "random", "dataset_row": None, "split": "fallback",
    } for row in metadata[1:])


def test_generation_rejects_conflicting_input_sources():
    args = SimpleNamespace(
        all=True, random=True, example=False, humaneval=False, alpaca=False,
        c4=False, ultrafeedback=False, prompt_offset=0,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        bench_helpers.generate_benchmark_inputs(args, "model")


def test_example_metadata_uses_actual_offset(monkeypatch):
    args = SimpleNamespace(
        all=False, random=False, example=True, humaneval=False, alpaca=False,
        c4=False, ultrafeedback=False, prompt_offset=2, numseqs=2,
    )
    monkeypatch.setattr(
        bench_helpers.AutoTokenizer, "from_pretrained", lambda _: FakeTokenizer())
    prompts, _, original, metadata = bench_helpers.generate_benchmark_inputs(
        args, "model", return_metadata=True)
    assert prompts == original == ["describe the color blue", "what are you doing?"]
    assert metadata == [
        {"dataset": "example", "dataset_row": 2, "split": "unspecified"},
        {"dataset": "example", "dataset_row": 3, "split": "unspecified"},
    ]
