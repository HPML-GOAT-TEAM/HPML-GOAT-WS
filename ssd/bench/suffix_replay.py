"""Replay SSD + suffix tree offline (CPU) to see why the suffix tree does or does not help.

At temperature 0 and batch size 1, every SSD round is fixed by the target's output y and the
draft's rank of each y token (0 = draft's argmax). This replays the rounds with the engine's own
SuffixLookup, so each setting is an ablation without a GPU. Step times are not modelled, except
for one ratio: JIT_COST = (K draft steps on a miss) / (one target verify).

Usage:
  python suffix_replay.py --targets targets.jsonl --ranks ranks.npz --out DIR [--jit_cost 0.55]
targets: one {"dataset", "prompt_ids", "output_ids"} per line. ranks: npz with "ranks" [N, T].
Needs numpy, torch and arctic-inference.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "suffix_fanout", Path(__file__).resolve().parents[1] / "ssd" / "utils" / "suffix_fanout.py")
sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sf)  # by path: `import ssd` needs CUDA libs


def prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def replay(prompt, y, ranks, K=7, F=3, mode="off", min_score=1.0, min_match=3, oracle=False,
           force_miss=0.0, seed=0):
    """Rounds of one sequence. mode: off | miss | always (suffix_draft). oracle: use the suffix
    draft only when it loses no tokens to the draft model (hindsight, not achievable). force_miss: turn this share of hits into misses."""
    T, rng = len(y), np.random.default_rng(seed)
    look = sf.SuffixLookup(K, min_match)
    look.start(0, list(prompt))
    out, t, hit, first = [], 1, False, True  # y[0] comes from prefill and is the first recovery token
    while t < T:
        rec, future = y[t - 1], y[t:t + K]
        if not first:
            look.advance(0, out[-1]["k"])
        if hit and force_miss and rng.random() < force_miss:
            hit = False
        kd = prefix_len(ranks[t:t + K], [0] * K)         # tokens the draft model gets accepted
        toks, score = look.draft(0, rec)
        ks = prefix_len(toks, future) if toks else 0
        if toks and len(toks) < K and ks == len(toks):  # engine pads by repeating the last token
            ks = prefix_len(sf.pad_draft(toks, K), future)
        use = bool(toks) and score >= min_score and mode != "off" and (mode == "always" or not hit)
        if oracle:
            use = use and (ks > kd if hit else ks >= kd)  # on a miss a tie still saves the JIT draft
        k = ks if use else kd
        look.remember(0, rec, list(future))
        b = t + k                                        # position of the next recovery token
        r = dict(hit=hit, sfx=use, jit=not hit and not use, k=k, kd=kd, ks=ks, score=score,
                 has=bool(toks), first=first, last=b >= T)
        hit = False
        if b < T:
            rank = int(ranks[b])
            if k == K:
                hit = rank < F                           # nothing is excluded after the last token
            elif use:
                hit = rank < F   # excluded token is the suffix's; rank == F is ambiguous, counted as a miss
            else:
                hit = 1 <= rank <= F
            nom = look.nominate(0, rec, list(future) + [0] * (K - len(future)))[k]
            right, last_slot = nom == y[b], rank == (F - 1 if k == K else F)
            r["nom"] = ("none" if nom < 0 else "redundant" if right and hit else "rescue" if right
                        else "useless" if not hit else "displaces?" if last_slot else "harmless")
            r["next_hit"] = hit
        out.append(r)
        first, t = False, b + 1
    return out


def position_table(prompt, y, ranks, min_match=3):
    """Per output token: is the draft's argmax right, and is the suffix tree's token right / wrong / absent?"""
    look = sf.SuffixLookup(1, min_match)
    look.start(0, list(prompt))
    rows = []
    for t in range(1, len(y)):
        nom = look.nominate(0, y[t - 1], [0])[0]
        look.remember(0, y[t - 1], [])
        look.advance(0, 0)
        rows.append((ranks[t] == 0, 0 if nom < 0 else 2 if nom == y[t] else 1))
    return rows


def stats(rounds, jit_cost):
    m = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    R = [r for r in rounds if not r["last"]]             # the last round is cut off by the output length
    tok = [r["k"] + 1 for r in R]
    return dict(rounds=len(R), tok_per_round=m(tok), hit=m([r["hit"] for r in R]), sfx=m([r["sfx"] for r in R]),
                jit=m([r["jit"] for r in R]),
                tok_hit=m([r["k"] + 1 for r in R if r["hit"] and not r["sfx"]]),
                tok_miss=m([r["k"] + 1 for r in R if r["jit"]]),
                tok_sfx=m([r["k"] + 1 for r in R if r["sfx"]]),
                speed=float(np.sum(tok) / (len(R) + jit_cost * sum(r["jit"] for r in R))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", required=True)
    p.add_argument("--ranks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jit_cost", type=float, default=0.55)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.targets)]
    ranks = np.load(a.ranks)["ranks"]
    assert len(rows) == len(ranks)
    data = [(r["dataset"], r["prompt_ids"], r["output_ids"], rk[:len(r["output_ids"])].tolist())
            for r, rk in zip(rows, ranks)]
    names = list(dict.fromkeys(d[0] for d in data))

    def run(sel, **kw):
        return [r for i, (n, pr, y, rk) in enumerate(data) if n in sel for r in replay(pr, y, rk, seed=i, **kw)]

    res = {"jit_cost": a.jit_cost}
    for sel in [names] + [[n] for n in names]:
        tag = "ALL" if len(sel) > 1 or len(names) == 1 else sel[0]
        if tag in res:
            continue
        base = run(sel)
        s0 = stats(base, a.jit_cost)
        d = res[tag] = {"base": s0}

        pos = [x for n, pr, y, rk in data if n in sel for x in position_table(pr, y, rk)]
        n = len(pos)
        d["position_pct"] = {f"draft_{'right' if dr else 'wrong'}_suffix_{['none', 'wrong', 'right'][s]}":
                             100 * sum(1 for x in pos if x == (dr, s)) / n for dr in (True, False) for s in range(3)}

        R = [r for r in base if not r["last"]]
        d["nomination_pct_of_rounds"] = {c: 100 * np.mean([r["nom"] == c for r in R]) for c in
                                         ("none", "redundant", "harmless", "useless", "displaces?", "rescue")}

        # Paired: same rounds, what the draft got accepted vs what the suffix tree would have
        d["paired_tokens"] = {}
        for name, want in (("on_miss", False), ("on_hit", True)):
            for lo in (0.0, 1.0, 2.0, 4.0):
                P = [r for r in R if r["hit"] is want and r["has"] and r["score"] >= lo]
                if P:
                    d["paired_tokens"][f"{name}_score>={lo:g}"] = dict(
                        n=len(P), share=len(P) / len(R), draft=1 + np.mean([r["kd"] for r in P]),
                        suffix=1 + np.mean([r["ks"] for r in P]), suffix_wins=np.mean([r["ks"] > r["kd"] for r in P]))

        d["modes"] = {}
        for label, kw in [("miss", dict(mode="miss")), ("always", dict(mode="always")),
                          *[(f"miss_score{x:g}", dict(mode="miss", min_score=x)) for x in (0.1, 0.5, 2, 3, 4)],
                          ("oracle_miss", dict(mode="miss", min_score=0, oracle=True)),
                          ("oracle_always", dict(mode="always", min_score=0, oracle=True))]:
            s = stats(run(sel, **kw), a.jit_cost)
            d["modes"][label] = {**s, "speedup": s["speed"] / s0["speed"]}
        rescue = sum(r["nom"] == "rescue" for r in R) / len(R)
        d["ceilings"] = {  # speedup if ... (same tokens per round, fewer JIT rounds)
            "perfect_fanout_no_misses": (1 + a.jit_cost * s0["jit"]),
            "nomination_rescues_all_kept": (1 + a.jit_cost * s0["jit"]) / (1 + a.jit_cost * (s0["jit"] - rescue))}
        # Dose-response: how much suffix drafting gains as SSD's cache gets worse (1.0 = no SSD cache, like SD)
        d["dose"] = {}
        for fm in (0, 0.25, 0.5, 0.75, 1.0):
            b, s = (stats(run(sel, force_miss=fm, mode=m), a.jit_cost) for m in ("off", "miss"))
            d["dose"][f"{fm:g}"] = dict(hit=b["hit"], sfx=s["sfx"], speedup=s["speed"] / b["speed"])
    json.dump(res, open(os.path.join(a.out, "replay.json"), "w"), indent=1, default=float)

    f = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    for tag in res:
        if tag == "jit_cost":
            continue
        print(f"\n===== {tag}")
        for sec, v in res[tag].items():
            print(f"[{sec}]")
            for k, x in v.items():
                print("  ", k.ljust(30), {i: f(j) for i, j in x.items()} if isinstance(x, dict) else f(x))


if __name__ == "__main__":
    main()
