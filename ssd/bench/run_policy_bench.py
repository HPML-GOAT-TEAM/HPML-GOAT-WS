"""Compare pre-drafting policies inside one engine: where should a fixed draft budget go?

Runs bench.py once per (policy, repeat) on the paper prompts, tees each log, saves the output
token ids, and writes <out>/results.csv and <out>/summary.txt (throughput against uniform SSD,
hit rate, target wait per round, and the output match against AR). Rows already in
results.csv are skipped, so an interrupted session can be rerun with the same command.

Usage:
    python run_policy_bench.py --smoke                       # every policy, 2 prompts per dataset
    python run_policy_bench.py                               # core policies, one pass
    python run_policy_bench.py --set sweep                   # draft-budget sweep
    python run_policy_bench.py --reps 3 --policies sd_k5 accept_only uniform
    python run_policy_bench.py --summarize_only

Target Qwen3-32B (TP=2), draft Qwen3-0.6B; the async policies use a third GPU for the draft.
"""
import argparse
import csv
import json
import os
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH_DIR)
from run_agent_bench import METRICS, parse_metrics, run_one

K = 7


def _async(f, fan_out=None, extra=()):
    """SSD flags with a budget of f * (K+1) pre-drafted branches, placed by fan_out."""
    fan_out = fan_out or [f] * (K + 1)
    # The engine sizes some CUDA-graph buffers as f * (K+1), so every list must add up to that
    assert len(fan_out) == K + 1 and sum(fan_out) == f * (K + 1), fan_out
    lst = [str(x) for x in fan_out]
    return ["--spec", "--async", "--k", str(K), "--f", str(f), "--flh", *lst, "--flm", *lst, *extra]


# name -> (total GPUs, bench.py flags)
POLICIES = {
    "ar": (2, []),
    "sd_k5": (2, ["--spec", "--k", "5"]),
    "sd_k7": (2, ["--spec", "--k", "7"]),
    # Budget 24, placed differently. Position j = "the first j draft tokens were accepted".
    "accept_only": (3, _async(3, [0] * K + [24])),                  # PEARL / AMUSD
    "one_branch": (3, _async(3, [12] + [0] * (K - 1) + [12])),      # SpecBranch-like
    "uniform": (3, _async(3)),                                      # SSD as we ran it
    "geometric": (3, _async(3, [4, 4, 3, 3, 2, 2, 2, 4])),          # lowres fanout.json, budget 24
    "static_dp": (3, _async(3, [6, 5, 3, 3, 2, 2, 1, 2])),          # lowres fanout.json, budget 24
    "suffix": (3, _async(3, extra=["--suffix_draft", "miss"])),
    # Draft-budget sweep
    "uniform_f1": (3, _async(1)),
    "uniform_f2": (3, _async(2)),
    "uniform_f4": (3, _async(4)),
    "uniform_f5": (3, _async(5)),
    "uniform_f6": (3, _async(6)),
    "accept_only_f1": (3, _async(1, [0] * K + [8])),
    "static_dp_f2": (3, _async(2, [4, 3, 2, 2, 1, 1, 1, 2])),     # lowres fanout.json, budget 16
}
SETS = {
    "core": ["ar", "sd_k5", "sd_k7", "accept_only", "one_branch", "uniform", "geometric", "static_dp", "suffix"],
    "sweep": ["uniform_f1", "uniform_f2", "uniform_f4", "accept_only_f1", "static_dp_f2"],
    "budget_hi": ["uniform_f4", "uniform_f5", "uniform_f6"],  # does the hit-rate curve saturate?
}
FIELDS = ["policy", "rep", "gpus", "numseqs", "prompt_offset", "output_len", *METRICS]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pre-drafting policy comparison")
    p.add_argument("--set", choices=list(SETS), default="core")
    p.add_argument("--policies", nargs="+", choices=list(POLICIES), help="Overrides --set")
    p.add_argument("--reps", type=int, default=1, help="Passes over the policies")
    p.add_argument("--numseqs", type=int, default=32, help="Prompts per dataset (4 datasets)")
    p.add_argument("--prompt_offset", type=int, default=32,
                   help="Skip the first N prompts per dataset: the static lists were fitted on the first 32")
    p.add_argument("--output_len", type=int, default=512)
    p.add_argument("--smoke", action="store_true", help="2 prompts per dataset, 64 new tokens")
    p.add_argument("--out", type=str, default=None, help="Results dir (default: policy_results, or policy_smoke)")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--group", type=str, default="policy")
    p.add_argument("--summarize_only", action="store_true")
    a = p.parse_args(argv)
    a.policies = a.policies or (SETS["core"] + SETS["sweep"] if a.smoke else SETS[a.set])
    if a.smoke:
        a.numseqs, a.output_len = 2, 64
    a.out = a.out or ("policy_smoke" if a.smoke else "policy_results")
    return a


def dump_path(a, policy, rep):
    return os.path.abspath(os.path.join(a.out, f"{policy}_r{rep}.jsonl"))


def build_cmd(a, policy, rep):
    gpus, flags = POLICIES[policy]
    cmd = [sys.executable, "-O", os.path.join(BENCH_DIR, "bench.py"), "--qwen", "--size", "32",
           "--gpus", str(gpus), "--b", "1", "--temp", "0", "--all", "--numseqs", str(a.numseqs),
           "--prompt_offset", str(a.prompt_offset), "--output_len", str(a.output_len), *flags,
           "--dump_outputs", dump_path(a, policy, rep), "--name", f"policy_{policy}_r{rep}"]
    if a.wandb:
        cmd += ["--wandb", "--group", a.group]
    return cmd


def load_outputs(path):
    with open(path) as f:
        return [json.loads(line)["output_ids"] for line in f]


def match_against(ref, out):
    """(identical prompts, total, mean length of the common prefix as a share of the reference)"""
    assert len(ref) == len(out) and ref, f"{len(ref)} reference vs {len(out)} outputs"
    same, share = 0, 0.0
    for r, o in zip(ref, out):
        n = next((i for i, (x, y) in enumerate(zip(r, o)) if x != y), min(len(r), len(o)))
        same += r == o
        share += n / len(r)
    return same, len(ref), share / len(ref)


def wait_per_round(row):
    """Target's average wait for draft tokens per round, in ms; None for AR and sync SD."""
    if not row.get("cache_hits") or not row.get("wait_miss_ms"):
        return None
    hit = float(row["cache_hits"])
    if not row.get("wait_hit_ms"):
        return float(row["wait_miss_ms"])
    return hit * float(row["wait_hit_ms"]) + (1 - hit) * float(row["wait_miss_ms"])


def summarize(a, rows):
    def mean(vals):
        vals = [float(v) for v in vals if v not in ("", None)]
        return sum(vals) / len(vals) if vals else None

    def fmt(v, spec=".2f"):
        return "-" if v is None else format(v, spec)

    by_policy = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)
    base = mean(r["decode_tok_s"] for r in by_policy.get("uniform", []))
    ar_dumps = [dump_path(a, "ar", r["rep"]) for r in by_policy.get("ar", [])]
    ref = load_outputs(ar_dumps[0]) if ar_dumps and os.path.exists(ar_dumps[0]) else None

    head = ["policy", "n", "tok/s", "min", "max", "vs_uniform", "tok/round", "hit", "wait_ms", "verify_ms",
            "draft_ms", "same_as_AR", "AR_prefix"]
    lines = ["".join(h.ljust(15) if i == 0 else h.rjust(11) for i, h in enumerate(head))]
    for policy in POLICIES:
        rs = by_policy.get(policy)
        if not rs:
            continue
        tps = [float(r["decode_tok_s"]) for r in rs]
        same, prefix = "-", "-"
        path = dump_path(a, policy, rs[0]["rep"])
        if ref is not None and policy != "ar" and os.path.exists(path):
            n_same, total, share = match_against(ref, load_outputs(path))
            same, prefix = f"{n_same}/{total}", f"{share:.2f}"
        cells = [str(len(rs)), fmt(sum(tps) / len(tps), ".1f"), fmt(min(tps), ".1f"), fmt(max(tps), ".1f"),
                 fmt(sum(tps) / len(tps) / base if base else None, ".3f"), fmt(mean(r["tokens_per_step"] for r in rs)),
                 fmt(mean(r["cache_hits"] for r in rs)), fmt(mean(wait_per_round(r) for r in rs), ".1f"),
                 fmt(mean(r["verify_ms"] for r in rs), ".1f"), fmt(mean(r["draft_step_ms"] for r in rs), ".1f"),
                 same, prefix]
        lines.append(policy.ljust(15) + "".join(c.rjust(11) for c in cells))
    return "\n".join(lines)


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "results.csv")
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    failed = []
    if not a.summarize_only:
        # A different prompt set in the same table would silently compare unlike runs
        setup = (str(a.numseqs), str(a.prompt_offset), str(a.output_len))
        for r in rows:
            assert (r["numseqs"], r["prompt_offset"], r["output_len"]) == setup, \
                f"{csv_path} holds runs with other prompt settings; pick another --out"
        done = {(r["policy"], r["rep"]) for r in rows}
        for rep in map(str, range(1, a.reps + 1)):  # reps outer, so session drift hits every policy alike
            for policy in a.policies:
                if (policy, rep) in done:
                    print(f"skip {policy} rep {rep} (in {csv_path})")
                    continue
                cmd = build_cmd(a, policy, rep)
                print(f"\n=== {policy} rep {rep}\n{' '.join(cmd)}", flush=True)
                metrics = parse_metrics(run_one(cmd, os.path.join(a.out, f"{policy}_r{rep}.log")))
                if not metrics["decode_tok_s"]:
                    failed.append(f"{policy} rep {rep}")
                    print(f"!!! {policy} failed, see {a.out}/{policy}_r{rep}.log")
                    continue
                rows.append({"policy": policy, "rep": rep, "gpus": POLICIES[policy][0], "numseqs": a.numseqs,
                             "prompt_offset": a.prompt_offset, "output_len": a.output_len, **metrics})
                with open(csv_path, "w", newline="") as f:  # rewrite after every run, so a crash keeps results
                    w = csv.DictWriter(f, FIELDS)
                    w.writeheader()
                    w.writerows(rows)
    table = summarize(a, rows)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(table + "\n")
    print(f"\n{table}\nresults: {csv_path}")
    if failed:
        print(f"failed runs: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
