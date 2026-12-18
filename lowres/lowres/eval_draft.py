"""Proposal 3 evaluation (CPU): compare drafts on the same bf16 target outputs.

  python -m lowres.eval_draft --model <base model.json> --out results/distill \
      --traces base=traces_qwen.npz v1=traces_v1.npz v3=traces_v3.npz
Every draft has the base architecture, so the base fit's latency parameters (t_d included) apply
unchanged; only acceptance and cache hits move. Writes distill_eval.json and f6_distill.png.

Gain split (SSD, paper setting K=7, F=3): tok/s(E_new, p_base) - base is the acceptance share,
the rest of tok/s(E_new, p_new) - base is the cache-hit share.
"""
import argparse
import json
import os

import numpy as np

from lowres import fanout as FO
from lowres import latency as L
from lowres.run_model import COLORS, dataset_stats, load
from lowres.sim import hits, rounds, summarize

GPUS = ["H100-SXM", "A100-80G-PCIe"]


def draft_stats(ranks, topp, ds, budget=32):
    st = dataset_stats(ranks, ds)
    R = rounds(ranks, L.SSD_K)
    all_ = {"acc": float((ranks == 0).mean()), "E_sd": summarize(rounds(ranks, L.SD_K))["E"],
            "E_ssd": summarize(R)["E"], "p_hit": summarize(R, hits(R, [L.SSD_F] * (L.SSD_K + 1)))["p_hit"],
            f"p_hit_adaptive_B{budget}": summarize(R, FO.adaptive_hits(R, topp, budget))["p_hit"]}
    for d in st:
        st[d]["acc"] = float((ranks[ds == d] == 0).mean())
    return {"all": all_, **st}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model.json of the base draft (latency params)")
    ap.add_argument("--traces", nargs="+", required=True, help="name=path; the first is the baseline")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    m = json.load(open(a.model))
    bt, bd = m["beta_floor"]["target"], m["beta_floor"]["draft"]
    base_p = L.Params(**{k: v for k, v in m["params"].items() if k != "eps"})
    P = {g: base_p.scaled((bt + 1) / 2, (bd + 1) / 2, L.BW["H100-SXM"] / L.BW[g]) for g in GPUS}

    names, stats = [], {}
    for spec in a.traces:
        name, path = spec.split("=", 1)
        ranks, topp, ds = load(path)
        names.append(name); stats[name] = draft_stats(ranks, topp, ds)
    base = names[0]
    K, B = L.SSD_K, L.SSD_F * (L.SSD_K + 1)
    for n in names:
        for d, s in stats[n].items():
            b = stats[base][d]
            for g, q in P.items():
                s[f"sd_{g}"] = q.sd(s["E_sd"], L.SD_K)
                s[f"ssd_{g}"] = q.ssd(s["E_ssd"], s["p_hit"], K, B)
                acc_only = q.ssd(s["E_ssd"], b["p_hit"], K, B)
                b_ssd = q.ssd(b["E_ssd"], b["p_hit"], K, B)
                s[f"ssd_gain_{g}"] = {"total": s[f"ssd_{g}"] / b_ssd - 1, "from_acceptance": acc_only / b_ssd - 1,
                                      "from_cache_hits": (s[f"ssd_{g}"] - acc_only) / b_ssd}

    # F6: per dataset, predicted SSD tok/s (A100) per draft, plus acceptance and hit rate.
    ds_names = [d for d in stats[base] if d != "all"] + ["all"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    x, wdt = np.arange(len(ds_names)), 0.8 / len(names)
    for j, (n, c) in enumerate(zip(names, COLORS)):
        for k, (key, lab) in enumerate([("acc", "draft top-1 = target"), ("p_hit", "SSD cache hit rate (K=7, F=3)"),
                                        ("ssd_A100-80G-PCIe", "predicted SSD tok/s, A100-80G-PCIe")]):
            ax[k].bar(x + (j - (len(names) - 1) / 2) * wdt, [stats[n][d][key] for d in ds_names], wdt * 0.9,
                      color=c, label=n)
            ax[k].set_xticks(x, ds_names, fontsize=8, rotation=20); ax[k].set_title(lab, fontsize=9)
    lo = min(stats[n][d]["acc"] for n in names for d in ds_names)
    ax[0].set_ylim(max(0, lo - 0.1), 1)
    ax[0].legend(fontsize=8)
    fig.suptitle("Draft distillation: Qwen3-0.6B draft for Qwen3-32B (bf16 eval targets)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.out}/f6_distill.png", dpi=150); plt.close(fig)

    json.dump({"traces": a.traces, "model": a.model, "stats": stats}, open(f"{a.out}/distill_eval.json", "w"), indent=1)
    for n in names:
        s = stats[n]["all"]
        print(n, {k: round(v, 4) if isinstance(v, float) else {kk: round(vv, 4) for kk, vv in v.items()}
                  for k, v in s.items()})


if __name__ == "__main__":
    main()
