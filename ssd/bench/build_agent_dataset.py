"""Pack the offline-proxy samples (bench/offline_suffix_proxy.py output) into a
Hugging Face dataset: one config per agent workload, split "test".

Usage:
  python build_agent_dataset.py --proxy_dir DIR --out_dir DIR [--push REPO_ID] [--public]
--push uploads out_dir to a dataset repo (private unless --public); needs `hf auth login`.
"""
import argparse
import json
import os
import re

import pyarrow as pa
import pyarrow.parquet as pq

TOKENIZER = "meta-llama/Llama-3.2-1B-Instruct"  # the proxy's tokenizer and chat template (Llama-3.1)
CONFIGS = {  # proxy name -> (upstream dataset, upstream license, description)
    "openhands": ("thoughtworks/agentic-coding-trajectories (source nebius-swe-rebench-openhands)",
                  "see Nebius/SWE-rebench card", "Coding agent, OpenHands"),
    "swe_agent": ("nebius/SWE-agent-trajectories (shard 0)", "cc-by-4.0", "Coding agent, SWE-agent"),
    "apigen_mt": ("Salesforce/APIGen-MT-5k", "cc-by-nc-4.0", "Multi-turn tool use"),
    "hermes_fc": ("NousResearch/hermes-function-calling-v1 (func-calling.json)", "apache-2.0", "Function-call JSON"),
    "agentinstruct_os_db": ("zai-org/AgentInstruct (os + db)", "see zai-org/AgentInstruct card", "Bash / SQL agent"),
}
STAT_KEYS = ["n", "draft_ok", "rej", "nominated", "nom_ok", "hit_plain", "hit_suffix", "rescued", "lost"]


PROXY_DATE = "21 Nov 2026"  # date_string the Llama template stamped when the proxy ran


def parse_llama3_prompt(text):
    """Recover the message list from a Llama-3.1-templated prompt (generation header at the end)."""
    body = text.removeprefix("<|begin_of_text|>").removesuffix("<|start_header_id|>assistant<|end_header_id|>\n\n")
    msgs = []
    for role, content in re.findall(r"<\|start_header_id\|>(.*?)<\|end_header_id\|>\n\n(.*?)<\|eot_id\|>", body, re.S):
        if role == "system":
            content = content.removeprefix(f"Cutting Knowledge Date: December 2023\nToday Date: {PROXY_DATE}\n\n")
            if not content:  # the template adds a date-only system block when there was none
                continue
        if role == "ipython":  # the template tojson-encodes tool output
            role, content = "tool", json.loads(content)
        msgs.append({"role": role, "content": content})
    return msgs


def build_rows(name, path, tok):
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            e = json.loads(line)
            msgs = parse_llama3_prompt(e["text"])
            back = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, date_string=PROXY_DATE)
            assert back == e["text"], f"{name} row {i}: messages do not reproduce the proxy prompt"
            row = {"id": f"{name}-{i:02d}", "session_index": e["session"], "turn_index": e["turn"],
                   "messages": msgs, "reference": tok.decode(e["resp_ids"]),
                   "prompt_tokens_llama3": len(e["prompt_ids"]), "reference_tokens_llama3": len(e["resp_ids"])}
            row.update({f"proxy_{k}": e["stats"][k] for k in STAT_KEYS})
            rows.append(row)
    return rows


def card(summaries):
    yaml = "\n".join(f"  - config_name: {c}\n    data_files:\n      - split: test\n        path: {c}/test-00000-of-00001.parquet"
                     for c in CONFIGS)
    table = "\n".join(
        f"| `{c}` | {CONFIGS[c][2]} | {CONFIGS[c][0]} | {CONFIGS[c][1]} | {s['examples']} | {s['prompt_len_median']} "
        f"| {s['suffix_coverage']} | {s['fanout_hit_plain']} → {s['fanout_hit_suffix']} |"  # prompt_len_median is Llama-3 tokens
        for c, s in summaries.items())
    return f"""---
license: other
license_name: derivative-multi-source
language:
  - en
tags:
  - speculative-decoding
  - agentic
  - benchmarking
configs:
{yaml}
---

# SSD agent workloads

Agent-workload prompts for benchmarking speculative decoding (SSD with suffix-tree fan-out). There are 5 configs of 40 examples each. Every example is one assistant turn sampled from an agent trajectory (one turn per session, seed 0): the prompt is the conversation before that turn, and the reference is the recorded response.

| Config | Kind | Upstream | Upstream license | Rows | Median prompt (Llama-3 tokens) | Offline suffix coverage | Offline fan-out hit (plain → +suffix) |
|---|---|---|---|--:|--:|--:|--:|
{table}

## Columns

- `messages`: the conversation before the sampled assistant turn, as a list of `{{role, content}}` with roles `system`, `user`, `assistant` and `tool`. Render it with the target model's own chat template (`apply_chat_template(messages, add_generation_prompt=True)`). Assistant tool calls are inline text in `content`, as the upstream agent emitted them. Content is whitespace-trimmed.
- `reference`: the recorded assistant response for that turn, cut to 512 Llama-3 tokens. It was produced by the upstream agent's model.
- `prompt_tokens_llama3`, `reference_tokens_llama3`: lengths in Llama-3 tokens. Every prompt is at most 15,872 Llama-3 tokens; other tokenizers differ slightly (Qwen3: at most 16,084).
- `session_index`, `turn_index`: position in the upstream dataset as loaded (for `swe_agent`, shard 0 only).
- `proxy_*`: per-example counts from the offline proxy (Llama-3.2-1B draft teacher-forced over `reference`, fan-out 3, suffix `min_match_len` 3): response tokens `n`, draft-correct `draft_ok`, rejections `rej`, suffix nominations `nominated`, correct nominations `nom_ok`, fan-out hits without and with the suffix (`hit_plain`, `hit_suffix`), and hits gained (`rescued`) or displaced (`lost`) by the suffix.

## Licensing

This is a derivative dataset. Each config is governed by its upstream license (table above). `apigen_mt` is non-commercial.

Generated by `ssd/bench/build_agent_dataset.py` from the output of `ssd/bench/offline_suffix_proxy.py`.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proxy_dir", required=True, help="offline_suffix_proxy.py --out_dir")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--push", default=None, help="HF dataset repo id to upload to")
    p.add_argument("--public", action="store_true")
    a = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    summaries = {s["dataset"]: s for s in json.load(open(f"{a.proxy_dir}/summary.json"))["summaries"]}
    for name in CONFIGS:
        rows = build_rows(name, f"{a.proxy_dir}/{name}.jsonl", tok)
        os.makedirs(f"{a.out_dir}/{name}", exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), f"{a.out_dir}/{name}/test-00000-of-00001.parquet")
        print(name, len(rows), "rows")
    with open(f"{a.out_dir}/README.md", "w") as f:
        f.write(card({c: summaries[c] for c in CONFIGS}))

    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type="dataset", private=not a.public, exist_ok=True)
        api.upload_folder(repo_id=a.push, repo_type="dataset", folder_path=a.out_dir,
                          commit_message="Add SSD agent-workload prompts")
        print(f"pushed https://huggingface.co/datasets/{a.push}")


if __name__ == "__main__":
    main()
