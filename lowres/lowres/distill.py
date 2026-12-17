"""[GPU, Colab] Distil the draft on the target's own greedy outputs (proposal 3).

  v1  sequence-level KD: cross-entropy on the target's tokens (output positions only)
  v3  SSD-aware: same, with weight 1 + lam on positions the *base* draft gets wrong (rank > 0 in
      `--base_traces`). Those positions end a round, and their token is what the SSD cache must hold.

Full fine-tune (Qwen3-0.6B fits easily): fp32 master weights, bf16 autocast, gradient checkpointing,
loss on output positions only, computed in chunks so the [tokens, vocab] logits never materialise.
Saves a bf16 HF checkpoint that collect_traces and the engine load with `--draft <dir>`.

  python -m lowres.distill --data /content/out/targets_train.jsonl --variant v1 --out /content/out/draft_v1
  python -m lowres.distill --data ... --variant v3 --base_traces /content/out/traces_train.npz --out ...
"""
import argparse
import json
import math
import time

import numpy as np


def token_weights(ranks: np.ndarray, variant: str, lam: float) -> np.ndarray:
    """Per output token loss weight [N, T]."""
    if variant == "v1":
        return np.ones(ranks.shape, np.float32)
    if variant == "v3":
        return (1 + lam * (ranks > 0)).astype(np.float32)
    raise ValueError(variant)


def make_batches(lengths: list[int], max_tokens: int, seed: int) -> list[list[int]]:
    """Length-sorted buckets of padded size <= max_tokens, in random order."""
    order = np.argsort(lengths)
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > max_tokens:
            batches.append(cur); cur = []
        cur.append(int(i))
    batches.append(cur)
    np.random.default_rng(seed).shuffle(batches)
    return batches


def chunked_loss(hidden, lm_head, targets, weights, chunk: int = 2048):
    """sum(w * CE) / sum(w) over selected positions, plus correct-argmax count; hidden [M, d]."""
    import torch
    import torch.nn.functional as F
    tot, hit = hidden.new_zeros((), dtype=torch.float32), 0
    for s in range(0, len(targets), chunk):
        logits = lm_head(hidden[s:s + chunk]).float()
        tot = tot + (F.cross_entropy(logits, targets[s:s + chunk], reduction="none") * weights[s:s + chunk]).sum()
        hit += int((logits.argmax(-1) == targets[s:s + chunk]).sum())
    return tot / weights.sum(), hit


def collate(rows, idx, W, device):
    """Right-padded input ids plus the flat (row, position) of every output-token prediction."""
    import torch
    seqs = [rows[i]["prompt_ids"] + rows[i]["output_ids"] for i in idx]
    L = max(map(len, seqs))
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    att = torch.zeros(len(seqs), L, dtype=torch.long)
    sel_b, sel_t, tgt, w = [], [], [], []
    for b, (i, s) in enumerate(zip(idx, seqs)):
        ids[b, :len(s)] = torch.tensor(s); att[b, :len(s)] = 1
        P, T = len(rows[i]["prompt_ids"]), len(rows[i]["output_ids"])
        sel_b += [b] * T; sel_t += list(range(P - 1, P - 1 + T))  # position P-1+t predicts output t
        tgt += rows[i]["output_ids"]; w.append(W[i])
    t = lambda x, dt: torch.tensor(np.asarray(x), dtype=dt, device=device)
    return (ids.to(device), att.to(device), t(sel_b, torch.long), t(sel_t, torch.long),
            t(tgt, torch.long), t(np.concatenate(w), torch.float32))


def evaluate(model, rows, idx_list, W, device, max_tokens):
    import torch
    model.eval()
    loss_sum, n, hit = 0.0, 0, 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for idx in make_batches([len(rows[i]["prompt_ids"]) + 512 for i in idx_list], max_tokens, 0):
            ids, att, sb, st, tgt, _ = collate(rows, [idx_list[j] for j in idx], W, device)
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[sb, st]
            l, k = chunked_loss(h, model.lm_head, tgt, torch.ones_like(tgt, dtype=torch.float32))
            loss_sum += float(l) * len(tgt); n += len(tgt); hit += k
    model.train()
    return {"loss": loss_sum / n, "argmax_acc": hit / n}


def wikitext_ppl(model, tok, device, n_tokens=65536, win=1024):
    """Control: perplexity on held-out generic text, so a collapse of general ability shows."""
    import torch
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = torch.tensor(tok.encode(text, add_special_tokens=False)[:n_tokens], device=device)
    nll, n = 0.0, 0
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for s in range(0, len(ids) - win, win):
            x = ids[s:s + win][None]
            nll += float(model(x, labels=x).loss) * (win - 1); n += win - 1
    model.train()
    return math.exp(nll / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", choices=["v1", "v3"], required=True)
    ap.add_argument("--base_traces", help="collect_traces output of the base draft on --data (v3 weights)")
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_tokens", type=int, default=16384, help="padded tokens per batch")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    dev = "cuda"
    rows = [json.loads(l) for l in open(a.data)]
    T = len(rows[0]["output_ids"])
    ranks = np.load(a.base_traces)["ranks"] if a.base_traces else np.zeros((len(rows), T), np.int32)
    assert a.variant == "v1" or a.base_traces, "v3 needs --base_traces"
    assert len(ranks) == len(rows), (len(ranks), len(rows))
    W = token_weights(ranks, a.variant, a.lam)

    perm = np.random.default_rng(0).permutation(len(rows))
    n_val = int(len(rows) * a.val_frac)
    val, train = perm[:n_val].tolist(), perm[n_val:].tolist()

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32).to(dev)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    log = {"args": vars(a), "n_train": len(train), "n_val": n_val,
           "before": {**evaluate(model, rows, val, W, dev, a.max_tokens), "wikitext_ppl": wikitext_ppl(model, tok, dev)}}
    print("before", log["before"], flush=True)

    lens = [len(rows[i]["prompt_ids"]) + T for i in train]
    steps = sum(len(make_batches(lens, a.max_tokens, e)) for e in range(a.epochs))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        for idx in make_batches(lens, a.max_tokens, ep + 1):
            ids, att, sb, st, tgt, w = collate(rows, [train[j] for j in idx], W, dev)
            with torch.autocast("cuda", torch.bfloat16):
                h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[sb, st]
                loss, _ = chunked_loss(h, model.lm_head, tgt, w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == steps:
                print(f"ep {ep} step {step}/{steps} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)
        log[f"epoch{ep}"] = evaluate(model, rows, val, W, dev, a.max_tokens)
        print(f"epoch {ep}", log[f"epoch{ep}"], flush=True)

    log["after"] = {**log[f"epoch{a.epochs - 1}"], "wikitext_ppl": wikitext_ppl(model, tok, dev)}
    log["train_seconds"] = time.time() - t0
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    json.dump(log, open(f"{a.out}/distill_log.json", "w"), indent=1)
    print("after", log["after"], "wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
