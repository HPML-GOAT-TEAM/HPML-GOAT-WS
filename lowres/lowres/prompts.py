"""The exact prompts `ssd/bench/bench.py --all` feeds the engine.

bench.py reads the first N rows of each processed JSONL that
`ssd/scripts/get_data_from_hf.py` writes (same HF splits and fields, rows kept in order),
in the order humaneval, alpaca, gsm, ultrafeedback, and tokenizes the raw text with
`add_special_tokens=False`: no chat template, no BOS. Its `input_len` padding never
truncates, so the prompt is the full text.
"""
DATASETS = ["humaneval", "alpaca", "gsm", "ultrafeedback"]


def texts(name: str, n: int) -> list[str]:
    from datasets import load_dataset
    if name == "humaneval":
        return [r["prompt"] for r in load_dataset("openai/openai_humaneval", split="test").select(range(n))]
    if name == "alpaca":
        rows = load_dataset("tatsu-lab/alpaca", split="train").select(range(n))
        return [f"{r['instruction']}\n\n{r['input']}" if r.get("input", "").strip() else r["instruction"] for r in rows]
    if name == "gsm":
        return [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train").select(range(n))]
    if name == "ultrafeedback":
        return [r["instruction"] for r in load_dataset("openbmb/UltraFeedback", split="train").select(range(n))]
    raise ValueError(name)


def bench_prompts(tokenizer, n_per_dataset: int = 128) -> list[dict]:
    out = []
    for name in DATASETS:
        for i, t in enumerate(texts(name, n_per_dataset)):
            out.append({"dataset": name, "idx": i, "prompt_ids": tokenizer.encode(t, add_special_tokens=False)})
    return out


# ---- Training prompts for draft distillation (proposal 3): disjoint from every bench prompt. ----
EVAL_RESERVED = 128  # bench.py's largest n per dataset; training never uses these rows


def mbpp_prompt(r: dict) -> str | None:
    """MBPP in HumanEval's shape (signature + docstring with an example), so the target writes a body."""
    sig = next((l for l in r["code"].splitlines() if l.lstrip().startswith("def ")), None)
    if sig is None:
        return None
    return f'{sig.strip()}\n    """{r["text"]}\n    >>> {r["test_list"][0].removeprefix("assert ")}\n    """\n'


def train_texts(name: str, n: int) -> list[str]:
    from datasets import concatenate_datasets, load_dataset
    if name == "humaneval":  # code: HumanEval itself is the eval set, so use MBPP (all splits)
        ds = load_dataset("google-research-datasets/mbpp", "full")
        rows = concatenate_datasets([ds[s] for s in ds])
        return [p for p in map(mbpp_prompt, rows) if p][:n]
    skip = range(EVAL_RESERVED, EVAL_RESERVED + n)
    if name == "alpaca":
        rows = load_dataset("tatsu-lab/alpaca", split="train").select(skip)
        return [f"{r['instruction']}\n\n{r['input']}" if r.get("input", "").strip() else r["instruction"] for r in rows]
    if name == "gsm":
        return [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train").select(skip)]
    if name == "ultrafeedback":
        return [r["instruction"] for r in load_dataset("openbmb/UltraFeedback", split="train").select(skip)]
    raise ValueError(name)


def ngrams(ids: list[int], n: int = 8) -> set:
    return {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}


def train_prompts(tokenizer, n_per_dataset: int) -> list[dict]:
    """Training prompts, dropping any that equal or share an 8-gram with a reserved eval prompt."""
    banned = set()
    for r in bench_prompts(tokenizer, EVAL_RESERVED):
        banned |= ngrams(r["prompt_ids"]) or {tuple(r["prompt_ids"])}
    out = []
    for name in DATASETS:
        for i, t in enumerate(train_texts(name, n_per_dataset)):
            ids = tokenizer.encode(t, add_special_tokens=False)
            if not (ngrams(ids) or {tuple(ids)}) & banned:
                out.append({"dataset": name, "idx": i, "prompt_ids": ids})
    return out
