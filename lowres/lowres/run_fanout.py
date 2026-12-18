"""Part B driver (CPU): test Theorem 12's assumptions on real traces and compare fan-out allocations.

  python -m lowres.run_fanout --traces results/traces_llama.npz --model results/llama/model.json --out results/llama
Writes fanout.json, f2_assumptions.png, f3_hit_vs_budget.png.

Allocations are fitted on the even-indexed prompts and scored on the odd ones (and vice versa,
averaged), so the empirical optimum can't win by memorising the eval set.
At batch size 1 with the JIT backup, hit and miss speculations come from the same draft, so the
best `fan_out_list_miss` equals the best `fan_out_list`; we report one list and pass it as both.
"""
import argparse
import json
import os

import numpy as np

from lowres import fanout as FO
from lowres import latency as L
from lowres.run_model import COLORS, load
from lowres.sim import hits, rounds, summarize

FMAX = 30  # topp stores 32 probabilities; slot f at k < K needs choice f+1


def score(R, h):
    return summarize(R, h)["p_hit"]


def allocations(Rfit, Rev, topp_ev, B, fmin):
    K = Rfit.K
    a = FO.fit_a(Rfit)
    r, _, _ = FO.fit_r(FO.miss_curve(Rfit))
    F = {"uniform": FO.uniform(K, B), "geometric": FO.geometric(a, r, K, B, fmin),
         "empirical": FO.dp_alloc(FO.hit_counts(Rfit, FMAX), B, fmin)}
    out = {n: {"F": f, "p_hit": score(Rev, hits(Rev, f))} for n, f in F.items()}
    out["adaptive"] = {"F": None, "p_hit": score(Rev, FO.adaptive_hits(Rev, topp_ev, B, fmin))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--model", help="model.json from run_model, to convert hit rate into tok/s")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=L.SSD_K)
    ap.add_argument("--budgets", default="8,16,24,32,40,56")
    ap.add_argument("--bench", help="bench_adaptive.json: measured allocation overhead -> adaptive tok/s")
    ap.add_argument("--fmin", type=int, default=1, help="1 keeps every position in the cache (safe for the engine)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    ranks, topp, _ = load(args.traces)
    K = args.K
    R = rounds(ranks, K)
    even = np.arange(len(ranks)) % 2 == 0
    halves = [(rounds(ranks[even], K), rounds(ranks[~even], K), topp[~even]),
              (rounds(ranks[~even], K), rounds(ranks[even], K), topp[even])]

    # B1: assumptions of Theorem 12.
    C = FO.hit_counts(R, FMAX)
    miss_k = FO.miss_by_k(C, R)
    r_pooled, _, r2_pooled = FO.fit_r(FO.miss_curve(R))
    r_by_k = [FO.fit_r(miss_k[k, 1:17]) for k in range(K + 1)]
    b1 = {"acceptance_by_position": FO.acceptance_by_position(R).tolist(), "a_pooled": FO.fit_a(R),
          "r_pooled": r_pooled, "r2_pooled": r2_pooled,
          "r_by_k": [{"k": k, "r": x[0], "c": x[1], "r2": x[2]} for k, x in enumerate(r_by_k)],
          "p_k": [float(((R.r >= 0) & (R.k == k)).mean()) for k in range(K + 1)],
          "calibration": FO.calibration(ranks, topp)}

    # B2/B3: strategies vs budget, cross-fitted.
    budgets = [b for b in map(int, args.budgets.split(",")) if args.fmin * (K + 1) <= b <= FMAX * (K + 1)]
    curves = {}
    for B in budgets:
        runs = [allocations(*h, B, args.fmin) for h in halves]
        curves[B] = {n: {"p_hit": float(np.mean([r[n]["p_hit"] for r in runs])), "F_fold0": runs[0][n]["F"]} for n in runs[0]}

    # T1: recommended list per budget, fitted on all prompts, with predicted throughput.
    model = json.load(open(args.model)) if args.model else None
    E = summarize(R)["E"]
    rec = {}
    for B in budgets:
        F = FO.dp_alloc(C, B, args.fmin)
        row = {"flh": F, "cli": f"--k {K} --flh {' '.join(map(str, F))} --flm {' '.join(map(str, F))}",
               "p_hit_in_sample": score(R, hits(R, F)), "p_hit_uniform": score(R, hits(R, FO.uniform(K, B)))}
        if model:
            bt, bd = model["beta_floor"]["target"], model["beta_floor"]["draft"]
            p = L.Params(**model["params"])
            for gpu in ["H100-SXM", "A100-80G-PCIe"]:
                q = p.scaled((bt + 1) / 2, (bd + 1) / 2, L.BW["H100-SXM"] / L.BW[gpu])
                row[f"tok_s_{gpu}"] = q.ssd(E, row["p_hit_in_sample"], K, B)
                row[f"tok_s_uniform_{gpu}"] = q.ssd(E, row["p_hit_uniform"], K, B)
        rec[B] = row

    # B4: does adaptive still win once its measured cost is charged to the draft? (batch 1)
    cost = {}
    if model and args.bench:
        bench = {r["budget"]: r for r in json.load(open(args.bench))["rows"] if r["batch"] == 1}
        bt, bd = model["beta_floor"]["target"], model["beta_floor"]["draft"]
        base = L.Params(**{k: v for k, v in model["params"].items() if k != "eps"})
        for B in [b for b in budgets if b in bench]:
            ov = {m: bench[B][f"overhead_{m}_us"] * 1e-6 for m in ["graph", "eager"]}
            for gpu in ["H100-SXM", "A100-80G-PCIe"]:
                q = base.scaled((bt + 1) / 2, (bd + 1) / 2, L.BW["H100-SXM"] / L.BW[gpu])
                tok = lambda name, eps=0.0: L.Params(q.t_ar, q.s_v, q.t_d, q.g, eps).ssd(E, curves[B][name]["p_hit"], K, B)
                lo, hi = 0.0, 0.05  # break-even overhead vs the best static list, by bisection
                for _ in range(60):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if tok("adaptive", mid) >= tok("empirical") else (lo, mid)
                cost[f"{B}/{gpu}"] = {"uniform": tok("uniform"), "empirical": tok("empirical"),
                                      "adaptive_free": tok("adaptive"), "adaptive_graph": tok("adaptive", ov["graph"]),
                                      "adaptive_eager": tok("adaptive", ov["eager"]),
                                      "draft_slack_ms": 1e3 * (q.verify(K) - K * q.t_d * (1 + q.g * (B - 1))),
                                      "break_even_overhead_ms": 1e3 * lo, "measured_overhead_ms": {m: 1e3 * v for m, v in ov.items()}}

    # F2: acceptance by position; miss rate vs F per position (log-log).
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    acc = b1["acceptance_by_position"]
    ax[0].plot(range(K), acc, marker="o", color=COLORS[0], lw=2, label="replayed")
    ax[0].axhline(b1["a_pooled"], color="#8a8a8a", ls="--", lw=1, label="pooled a (Thm 12 assumes flat)")
    ax[0].set_xlabel("proposal position j"); ax[0].set_ylabel("P(accept j | accepted < j)"); ax[0].legend(fontsize=8)
    Fs = np.arange(1, 17)
    shown = [0, K // 2, K]
    for c, k in zip(COLORS, shown):
        ax[1].loglog(Fs, np.maximum(miss_k[k, 1:17], 1e-4), marker="o", ms=4, lw=2, color=c, label=f"k={k}, r={r_by_k[k][0]:.2f}")
    ax[1].set_xlabel("fan-out F at position k"); ax[1].set_ylabel("miss rate given k accepted"); ax[1].legend(fontsize=8)
    fig.suptitle("Theorem 12 assumptions on replayed traces", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{args.out}/f2_assumptions.png", dpi=150); plt.close(fig)

    # F3: hit rate vs budget.
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for c, n in zip(COLORS, ["uniform", "geometric", "empirical", "adaptive"]):
        ax.plot(budgets, [curves[B][n]["p_hit"] for B in budgets], marker="o", lw=2, color=c, label=n)
    ax.set_xlabel(f"cache budget B = sum F_k  (K={K})"); ax.set_ylabel("cache hit rate (held-out half)")
    ax.legend(fontsize=8); ax.set_title("Fan-out allocation vs budget", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{args.out}/f3_hit_vs_budget.png", dpi=150); plt.close(fig)

    res = {"traces": args.traces, "K": K, "fmin": args.fmin, "assumptions": b1, "curves": curves, "recommended": rec, "adaptive_cost": cost}
    json.dump(res, open(f"{args.out}/fanout.json", "w"), indent=1)
    print(json.dumps({"assumptions": {k: b1[k] for k in ["acceptance_by_position", "a_pooled", "r_pooled", "r2_pooled"]},
                      "curves": {B: {n: round(v["p_hit"], 4) for n, v in c.items()} for B, c in curves.items()},
                      "recommended": {B: r["cli"] for B, r in rec.items()},
                      "adaptive_cost": cost}, indent=1))


if __name__ == "__main__":
    main()
