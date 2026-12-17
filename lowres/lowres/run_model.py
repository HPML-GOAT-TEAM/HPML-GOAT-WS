"""Part A driver (CPU): replay traces, calibrate the latency model on the paper's H100 numbers,
check it with leave-one-dataset-out, and predict other GPUs.

  python -m lowres.run_model --traces results/traces_llama.npz --pair llama --out results/llama
Writes model.json, f1_pred_vs_paper.png, f4_heatmap_<gpu>.png.
"""
import argparse
import json
import os

import numpy as np

from lowres import latency as L
from lowres.sim import hits, rounds, summarize

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order (dataviz reference palette)


def load(path):
    z = np.load(path)
    return z["ranks"], z["topp"], z["dataset"]


def dataset_stats(ranks, ds, K_sd=L.SD_K, K_ssd=L.SSD_K, F=L.SSD_F):
    out = {}
    for d in L.PAPER["llama"]["sd"]:
        x = ranks[ds == d]
        Rsd, Rssd = rounds(x, K_sd), rounds(x, K_ssd)
        s = summarize(Rssd, hits(Rssd, [F] * (K_ssd + 1)))
        out[d] = {"E_sd": summarize(Rsd)["E"], "E_ssd": s["E"], "p_hit": s["p_hit"]}
    return out


def grid(ranks, p, Ks, Fs):
    """Mean predicted SSD tok/s over sequences for a uniform fan-out F at lookahead K."""
    Z = np.zeros((len(Ks), len(Fs)))
    for i, K in enumerate(Ks):
        R = rounds(ranks, K)
        E = summarize(R)["E"]
        for j, F in enumerate(Fs):
            Z[i, j] = p.ssd(E, summarize(R, hits(R, [F] * (K + 1)))["p_hit"], K, F * (K + 1))
    return Z


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--traces", required=True)
    a.add_argument("--pair", choices=list(L.PAPER), required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--g", type=float, default=0.0, help="draft tree cost per extra branch (sensitivity)")
    a.add_argument("--gpus", default="H100-SXM,A100-80G-PCIe,A100-40G")
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    ranks, _, ds = load(args.traces)
    stats = dataset_stats(ranks, ds)
    p, fitinfo = L.fit(args.pair, stats, g=args.g)
    P = L.PAPER[args.pair]

    # Leave one dataset out: fit on 3, predict the 4th.
    lodo = {}
    for d in P["sd"]:
        q, _ = L.fit(args.pair, stats, [x for x in P["sd"] if x != d], g=args.g)
        lodo[d] = {"sd_rel_err": q.sd(stats[d]["E_sd"], L.SD_K) / P["sd"][d] - 1,
                   "ssd_rel_err": q.ssd(stats[d]["E_ssd"], stats[d]["p_hit"], L.SSD_K, L.SSD_F * (L.SSD_K + 1)) / P["ssd"][d] - 1}

    # Other GPUs: beta in [roofline floor, 1].
    bt, bd = L.beta_floor(args.pair, p)
    preds = {}
    for gpu in args.gpus.split(","):
        ratio = L.BW["H100-SXM"] / L.BW[gpu]
        band = {}
        for name, (b1, b2) in {"beta_floor": (bt, bd), "beta_1": (1.0, 1.0)}.items():
            q = p.scaled(b1, b2, ratio)
            band[name] = {"ar": 1 / q.t_ar,
                          "sd": float(np.mean([q.sd(stats[d]["E_sd"], L.SD_K) for d in P["sd"]])),
                          "ssd": float(np.mean([q.ssd(stats[d]["E_ssd"], stats[d]["p_hit"], L.SSD_K, L.SSD_F * (L.SSD_K + 1)) for d in P["sd"]]))}
        preds[gpu] = band

    # F4: (K, F) heatmap per GPU at the midpoint beta.
    Ks, Fs = list(range(2, 11)), list(range(1, 13))
    best = {}
    for gpu in args.gpus.split(","):
        q = p.scaled((bt + 1) / 2, (bd + 1) / 2, L.BW["H100-SXM"] / L.BW[gpu])
        Z = grid(ranks, q, Ks, Fs)
        i, j = np.unravel_index(Z.argmax(), Z.shape)
        best[gpu] = {"K": Ks[i], "F": Fs[j], "tok_s": float(Z[i, j]), "at_grid_edge": bool(i in (0, len(Ks) - 1) or j == len(Fs) - 1), "paper_setting_tok_s": float(Z[Ks.index(L.SSD_K), Fs.index(L.SSD_F)])}
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(Z, cmap="Blues", origin="lower", aspect="auto")
        ax.set_xticks(range(len(Fs)), Fs); ax.set_yticks(range(len(Ks)), Ks)
        ax.set_xlabel("uniform fan-out F"); ax.set_ylabel("lookahead K")
        ax.scatter([j], [i], s=80, facecolors="none", edgecolors="#1a1a1a", linewidths=2, label=f"best {Z[i, j]:.0f} tok/s")
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(im, label="predicted SSD tok/s")
        ax.set_title(f"{args.pair}: predicted SSD throughput, {gpu} (model)", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{args.out}/f4_heatmap_{gpu}.png", dpi=150); plt.close(fig)

    # F1: predicted vs paper, H100.
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    seen = []
    for c, mode, K in [(COLORS[0], "sd", L.SD_K), (COLORS[1], "ssd", L.SSD_K)]:
        pred = [p.sd(stats[d]["E_sd"], K) if mode == "sd" else p.ssd(stats[d]["E_ssd"], stats[d]["p_hit"], K, L.SSD_F * (K + 1)) for d in P["sd"]]
        ax.scatter([P[mode][d] for d in P["sd"]], pred, s=60, color=c, label=mode.upper(), zorder=3)
        seen += pred + [P[mode][d] for d in P["sd"]]
    lim = [0.9 * min(seen), 1.1 * max(seen)]
    ax.plot(lim, lim, color="#8a8a8a", lw=1, ls="--", label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("paper, tok/s (H100)"); ax.set_ylabel("model, tok/s")
    ax.set_title(f"{args.pair}: model vs paper (4 datasets each)", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{args.out}/f1_pred_vs_paper.png", dpi=150); plt.close(fig)

    res = {"pair": args.pair, "traces": args.traces, "stats": stats,
           "params": {"t_ar": p.t_ar, "s_v": p.s_v, "t_d": p.t_d, "g": p.g}, "fit": fitinfo,
           "lodo": lodo, "beta_floor": {"target": bt, "draft": bd}, "predictions": preds, "best_uniform": best}
    json.dump(res, open(f"{args.out}/model.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["params", "fit", "lodo", "predictions", "best_uniform"]}, indent=1))


if __name__ == "__main__":
    main()
