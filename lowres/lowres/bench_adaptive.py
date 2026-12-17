"""[GPU] Time the engine's fork step: static fan-out list vs adaptive allocation at the same budget.

  python -m lowres.bench_adaptive --out /content/out/bench_adaptive.json
Logits are random bf16 at the target vocabulary size; the fork's cost does not depend on their values.
"""
import argparse
import json

import torch

from lowres.adaptive_torch import fork_adaptive, fork_adaptive_fast, fork_fixed, fork_fixed_fast
from lowres.fanout import uniform


def timed(fn, iters, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)  # us
    ts.sort()
    return {"median_us": ts[len(ts) // 2], "p90_us": ts[int(0.9 * len(ts))]}


def graphed(fn):
    """Capture fn into a CUDA graph (static inputs): what the step costs without launch overhead."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=7)
    ap.add_argument("--vocab", type=int, default=151936)  # Qwen3
    ap.add_argument("--budgets", default="8,16,32,56")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    dev = "cuda"
    rows = []
    for Bsz in map(int, a.batches.split(",")):
        logits = torch.randn(Bsz, a.K + 1, a.vocab, device=dev, dtype=torch.bfloat16)
        returned = torch.cat([torch.zeros(Bsz, 1, dtype=torch.long, device=dev), logits[:, :-1].argmax(-1)], 1)
        for budget in map(int, a.budgets.split(",")):
            F = uniform(a.K, budget)
            fx = timed(lambda: fork_fixed(logits, returned, F), a.iters)
            ad = timed(lambda: fork_adaptive(logits, returned, budget), a.iters)
            Ft = torch.tensor(F, device=dev)
            fxf = timed(lambda: fork_fixed_fast(logits, F, Ft), a.iters)
            adf = timed(lambda: fork_adaptive_fast(logits, budget), a.iters)
            fxg = timed(graphed(lambda: fork_fixed_fast(logits, F, Ft)), a.iters)
            adg = timed(graphed(lambda: fork_adaptive_fast(logits, budget)), a.iters)
            rows.append({"batch": Bsz, "budget": budget, "fixed_engine": fx, "adaptive_naive": ad,
                         "fixed_fast": fxf, "adaptive_fast": adf, "fixed_graph": fxg, "adaptive_graph": adg,
                         "overhead_eager_us": adf["median_us"] - fxf["median_us"],
                         "overhead_graph_us": adg["median_us"] - fxg["median_us"]})
            print(rows[-1], flush=True)
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "K": a.K, "vocab": a.vocab, "rows": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
