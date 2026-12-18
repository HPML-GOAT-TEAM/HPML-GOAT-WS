"""Create viewer-ready JSONL copies with prompts decoded from prompt token IDs."""

import argparse
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_ids = row.get("prompt_ids") if isinstance(row, dict) else None
            if (not isinstance(prompt_ids, list) or
                    any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                        for value in prompt_ids)):
                raise ValueError(f"{path}:{line_number} lacks valid prompt_ids")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def enrich_rows(rows: list[dict], tokenizer) -> list[dict]:
    prompts = tokenizer.batch_decode(
        [row["prompt_ids"] for row in rows],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [
        {**row, "prompt_text": prompt, "prompt_text_source": "tokenizer_decode"}
        for row, prompt in zip(rows, prompts)
    ]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        for row in rows:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path, nargs="+")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    for source in args.jsonl:
        destination = args.output_dir / source.name
        write_rows(destination, enrich_rows(read_rows(source), tokenizer))
        print(destination)


if __name__ == "__main__":
    main()
