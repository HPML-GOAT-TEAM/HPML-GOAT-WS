"""Offline (no target model) proxy for suffix-tree fan-out on candidate workloads.

For each sampled example (prompt context + one recorded assistant response), the
recorded response stands in for the target's greedy output. One teacher-forced
pass of the draft model gives its logits at every response position, which is
exact for greedy SSD: each draft-argmax mismatch is a rejection, and the
recovery token is the recorded token. At each rejection we check whether the
recovery token is in the fan-out set, built the same way as
get_forked_recovery_tokens_from_logits (top-F after excluding the speculated
token), with and without the suffix nomination of SuffixFanout.nominate.

Caveat: recorded responses come from other models, not the SSD target.

Usage:
  python offline_suffix_proxy.py --data_dir DIR --out_dir DIR [--n 40]
Needs torch, transformers, pyarrow, and arctic_inference.suffix_decoding.
"""
import argparse
import glob
import json
import os
import random

import pyarrow.parquet as pq
import torch

MAX_TREE_DEPTH = 64  # same as ssd/utils/suffix_fanout.py
ROLE = {"system": "system", "user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant",
        "ai": "assistant", "function_call": "assistant", "tool": "tool", "observation": "tool", "ipython": "tool"}


# ---------- loaders: each returns a list of sessions, a session = [{"role", "content"}] ----------

def _norm(msgs, role_key, text_key):
    out = []
    for m in msgs:
        role = ROLE[m[role_key]]
        text = m.get(text_key) or ""
        if m.get("tool_calls_json"):  # openhands: keep the tool call text the model generated
            text = (text + "\n" + m["tool_calls_json"]).strip()
        if out and out[-1]["role"] == role == "assistant":  # gpt + function_call in one turn
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    return out


def load_openhands(d):
    rows = pq.read_table(f"{d}/thoughtworks__agentic-coding-trajectories/sessions.parquet",
                         columns=["source_dataset", "messages_json"]).to_pylist()
    return [_norm(json.loads(r["messages_json"]), "role", "content")
            for r in rows if r["source_dataset"] == "nebius-swe-rebench-openhands"]


def load_swe_agent(d):
    rows = pq.read_table(glob.glob(f"{d}/nebius__SWE-agent-trajectories/data/*.parquet")[0],
                         columns=["trajectory"]).to_pylist()
    return [_norm(r["trajectory"], "role", "text") for r in rows]


def _sharegpt(rows, system_key=None):
    out = []
    for r in rows:
        s = _norm(r["conversations"], "from", "value")
        if system_key and r.get(system_key):
            s = [{"role": "system", "content": r[system_key] + "\n\nTools:\n" + r.get("tools", "")}] + s
        out.append(s)
    return out


def load_apigen(d):
    return _sharegpt(json.load(open(f"{d}/Salesforce__APIGen-MT-5k/apigen-mt_5k.json")), system_key="system")


def load_hermes(d):
    return _sharegpt(json.load(open(f"{d}/NousResearch__hermes-function-calling-v1/func-calling.json")))


def load_agentinstruct(d):
    rows = []
    for f in sorted(glob.glob(f"{d}/zai-org__AgentInstruct/data/*.parquet")):  # os + db
        rows += pq.read_table(f).to_pylist()
    return _sharegpt(rows)


def load_humaneval(d):
    rows = pq.read_table(glob.glob(f"{d}/openai__openai_humaneval/*/*.parquet")[0]).to_pylist()
    return [[{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["canonical_solution"]}]
            for r in rows]


def load_alpaca(d):
    rows = pq.read_table(glob.glob(f"{d}/tatsu-lab__alpaca/data/*.parquet")[0]).to_pylist()
    return [[{"role": "user", "content": (r["instruction"] + "\n\n" + r["input"]).strip()},
             {"role": "assistant", "content": r["output"]}] for r in rows]


LOADERS = {"openhands": load_openhands, "swe_agent": load_swe_agent, "apigen_mt": load_apigen,
           "hermes_fc": load_hermes, "agentinstruct_os_db": load_agentinstruct,
           "ctrl_humaneval": load_humaneval, "ctrl_alpaca": load_alpaca}


# ---------- sampling ----------

def sample(sessions, tok, n, max_prompt, max_resp, min_resp, rng):
    """One random assistant turn per session (calls from one session are correlated)."""
    order = list(range(len(sessions)))
    rng.shuffle(order)
    out = []
    for si in order:
        s = sessions[si]
        turns = [i for i, m in enumerate(s) if m["role"] == "assistant" and i > 0]
        rng.shuffle(turns)
        for i in turns:
            resp = tok.encode(s[i]["content"], add_special_tokens=False)[:max_resp]
            if len(resp) < min_resp:
                continue
            text = tok.apply_chat_template(s[:i], add_generation_prompt=True, tokenize=False)
            prompt = tok.encode(text, add_special_tokens=False)
            if len(prompt) > max_prompt:
                continue
            out.append({"session": si, "turn": i, "text": text, "prompt_ids": prompt, "resp_ids": resp})
            break
        if len(out) == n:
            break
    return out


# ---------- simulation ----------

@torch.no_grad()
def draft_logits(model, prompt, resp, chunk=2048):
    """Teacher-forced draft logits predicting each resp token: [len(resp), V]."""
    dev = model.device
    ids = torch.tensor([prompt + resp], device=dev)
    past, n_p = None, len(prompt)
    for s in range(0, n_p - 1, chunk):  # chunked prefill keeps attention memory small
        e = min(s + chunk, n_p - 1)
        past = model(ids[:, s:e], past_key_values=past, use_cache=True, logits_to_keep=1).past_key_values
    # positions n_p-1 .. n_p+len(resp)-2 predict resp[0..]
    out = model(ids[:, n_p - 1:-1], past_key_values=past, use_cache=True).logits[0]
    return out.float().cpu()


def fanout_sets(logits_t, spec, nom, F):
    """Fan-out candidates at one position, as get_forked_recovery_tokens_from_logits:
    nomination boosted to +inf first, then the speculated token excluded, then top-F."""
    base = logits_t.clone()
    base[spec] = float("-inf")
    plain = set(torch.topk(base, F).indices.tolist())
    if nom < 0:
        return plain, plain
    boosted = logits_t.clone()
    boosted[nom] = float("inf")
    boosted[spec] = float("-inf")  # a nomination equal to the spec token is wasted, as in SSD
    return plain, set(torch.topk(boosted, F).indices.tolist())


def simulate(cache_cls, prompt, resp, logits, F, min_match):
    cache = cache_cls(max_tree_depth=MAX_TREE_DEPTH, max_cached_requests=0)
    cache.start_request(0, prompt)
    ctx = list(prompt)
    st = dict(n=0, draft_ok=0, rej=0, nominated=0, nom_ok=0, hit_plain=0, hit_suffix=0, rescued=0, lost=0)
    for t, y in enumerate(resp):
        spec = int(logits[t].argmax())
        d = cache.speculate(0, ctx[-MAX_TREE_DEPTH:], max_spec_tokens=1, max_spec_factor=1.0,
                            max_spec_offset=1.0 - min_match)
        nom = d.token_ids[0] if d.token_ids else -1
        st["n"] += 1
        st["nominated"] += nom >= 0
        st["nom_ok"] += nom == y
        if spec == y:
            st["draft_ok"] += 1
        else:  # rejection: recovery token y must be in the fan-out set for a cache hit
            plain, suf = fanout_sets(logits[t], spec, nom, F)
            st["rej"] += 1
            st["hit_plain"] += y in plain
            st["hit_suffix"] += y in suf
            st["rescued"] += (y in suf) and (y not in plain)
            st["lost"] += (y in plain) and (y not in suf)
        ctx.append(y)
        cache.add_active_response(0, [y])
    cache.stop_request(0)
    return st


def summarize(name, stats):
    tot = {k: sum(s[k] for s in stats) for k in stats[0]}
    r = lambda a, b: round(a / b, 4) if b else 0.0
    return {"dataset": name, "examples": len(stats), "resp_tokens": tot["n"],
            "draft_acc": r(tot["draft_ok"], tot["n"]),
            "suffix_coverage": r(tot["nominated"], tot["n"]),
            "suffix_precision": r(tot["nom_ok"], tot["nominated"]),
            "rejections": tot["rej"],
            "fanout_hit_plain": r(tot["hit_plain"], tot["rej"]),
            "fanout_hit_suffix": r(tot["hit_suffix"], tot["rej"]),
            "hit_gain_pp": round(100 * (r(tot["hit_suffix"], tot["rej"]) - r(tot["hit_plain"], tot["rej"])), 2),
            "rescued_per_100_tok": r(100 * tot["rescued"], tot["n"]),
            "lost_per_100_tok": r(100 * tot["lost"], tot["n"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--datasets", default=",".join(LOADERS))
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--draft", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--max_prompt", type=int, default=15872)  # 16K max_model_len minus 512 new tokens
    p.add_argument("--max_resp", type=int, default=512)  # paper's new-token count
    p.add_argument("--min_resp", type=int, default=16)
    p.add_argument("--fan_out", type=int, default=3)  # Config.async_fan_out
    p.add_argument("--min_match", type=int, default=3)  # Config.suffix_min_match_len
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from arctic_inference.suffix_decoding import SuffixDecodingCache

    os.makedirs(a.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.draft)  # Llama 3.x share one tokenizer with the 70B target
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(a.draft, dtype=torch.bfloat16).to(dev).eval()

    summaries = []
    for name in a.datasets.split(","):
        ex = sample(LOADERS[name](a.data_dir), tok, a.n, a.max_prompt, a.max_resp, a.min_resp, random.Random(a.seed))
        stats = []
        for i, e in enumerate(ex):
            st = simulate(SuffixDecodingCache, e["prompt_ids"], e["resp_ids"],
                          draft_logits(model, e["prompt_ids"], e["resp_ids"]), a.fan_out, a.min_match)
            e["stats"] = st
            stats.append(st)
            print(f"[{name}] {i + 1}/{len(ex)} prompt={len(e['prompt_ids'])} resp={len(e['resp_ids'])} {st}", flush=True)
        s = summarize(name, stats)
        s["prompt_len_median"] = sorted(len(e["prompt_ids"]) for e in ex)[len(ex) // 2]
        summaries.append(s)
        print(json.dumps(s), flush=True)
        with open(f"{a.out_dir}/{name}.jsonl", "w") as f:  # "text" is the chat-templated prompt, as bench jsonl
            for e in ex:
                f.write(json.dumps(e) + "\n")
    with open(f"{a.out_dir}/summary.json", "w") as f:
        json.dump({"args": vars(a), "summaries": summaries}, f, indent=1)


if __name__ == "__main__":
    main()
