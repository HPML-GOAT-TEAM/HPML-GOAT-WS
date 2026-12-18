import json

import enrich_prompt_text


class FakeTokenizer:
    def batch_decode(self, rows, **kwargs):
        assert kwargs == {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        return ["prompt " + " ".join(map(str, row)) for row in rows]


def test_enrich_rows_preserves_measurement_and_adds_prompt_text():
    rows = [{
        "prompt_ids": [1, 2], "output_ids": [3],
        "result_provenance": "gpu-measured",
    }]
    assert enrich_prompt_text.enrich_rows(rows, FakeTokenizer()) == [{
        "prompt_ids": [1, 2], "prompt_text": "prompt 1 2",
        "prompt_text_source": "tokenizer_decode", "output_ids": [3],
        "result_provenance": "gpu-measured",
    }]


def test_read_and_write_rows(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"prompt_ids": [4], "output_ids": [5]}) + "\n")
    rows = enrich_prompt_text.read_rows(source)
    destination = tmp_path / "viewer" / "input.jsonl"
    enrich_prompt_text.write_rows(destination, rows)
    assert json.loads(destination.read_text()) == rows[0]
