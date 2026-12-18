"""Benchmark SSD on the agent workloads, with and without the suffix-tree methods.

Runs bench.py once per (workload, mode), tees each log, and collects the engine's
metric lines into <out>/results.csv plus <out>/speedup.txt (each mode's decode
throughput over pure SSD, per workload). Rerunning skips rows already in results.csv.

Usage:
    python run_agent_bench.py --qwen                          # Qwen3-32B (TP=2 + draft, 3 GPUs), all workloads
    python run_agent_bench.py --llama --size 70               # Llama-3.1-70B (TP=4 + draft, 5 GPUs)
    python run_agent_bench.py --qwen --smoke                  # 10 prompts of one workload, to check it works
    python run_agent_bench.py --qwen --agent openhands swe_agent --modes base fanout
    python run_agent_bench.py --qwen --wandb --group agent-qwen32b

Modes: base (pure SSD), fanout (--suffix), sdraft (--suffix_draft miss), both, and the
fanout_unused / sdraft_unused controls.
Prompts: the jaxon3062/ssd-agent-workloads dataset (or --agent_data / $SSD_AGENT_DATA).
"""
import argparse
import csv
import os
import re
import signal
import subprocess
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH_DIR)
from bench_helpers import AGENT_CONFIGS

MODES = {"base": [], "fanout": ["--suffix"], "sdraft": ["--suffix_draft", "miss"],
         "both": ["--suffix", "--suffix_draft", "miss"],
         # Controls: do every lookup but never use the result, to isolate the lookup cost
         "fanout_unused": ["--suffix", "--suffix_min_match", "999"],
         "sdraft_unused": ["--suffix_draft", "always", "--suffix_draft_min_score", "999"]}
METRICS = {  # csv column -> engine log line (llm_engine.log_metrics)
    "decode_tok_s": r"Final Decode Throughput: ([\d.]+)",
    "tokens_per_step": r"Avg Tokens per step \(incl recovery\): ([\d.]+)",
    "accept_frac": r"Avg Fraction of Speculated Tokens Accepted: ([\d.]+)",
    "cache_hits": r"Avg Cache Hits: ([\d.]+)",
    "suffix_draft_rows": r"Avg Suffix Draft Rows: ([\d.]+)",
    "tok_hit": r"Tokens per step on Cache Hit: ([\d.]+)",
    "tok_miss": r"Tokens per step on Cache Miss: ([\d.]+)",
    "tok_suffix": r"Tokens per step on Suffix Draft: ([\d.]+)",
    "wait_hit_ms": r"wait for speculation on Cache Hit \(ms\): ([\d.]+)",
    "wait_miss_ms": r"wait for speculation on Cache Miss \(ms\): ([\d.]+)",
    "wait_suffix_ms": r"wait for speculation on Suffix Draft \(ms\): ([\d.]+)",
    "verify_ms": r"Avg target verify time \(ms\): ([\d.]+)",
    "draft_step_ms": r"Avg draft step time \(ms\): ([\d.]+)",
}
FIELDS = ["workload", "mode", "numseqs", "output_len", *METRICS]
SMOKE_WORKLOAD = "agentinstruct_os_db"  # shortest prompts (< 1K tokens)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SSD agent-workload benchmark (suffix methods vs pure SSD)")
    p.add_argument("--llama", action="store_true", default=True, help="Llama target (default)")
    p.add_argument("--qwen", action="store_true", help="Qwen3 target")
    p.add_argument("--size", type=str, default=None, help="Target size (default: 70 for Llama, 32 for Qwen)")
    p.add_argument("--gpus", type=int, default=None,
                   help="Total GPUs, TP = gpus-1 plus one draft GPU (default: 5 for Llama-70B, 3 otherwise)")
    p.add_argument("--k", type=int, default=7, help="Speculative decoding k value")
    p.add_argument("--f", type=int, default=3, help="Async fan out value")
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--numseqs", type=int, default=40, help="Prompts per workload (each has 40)")
    p.add_argument("--output_len", type=int, default=512, help="New tokens per prompt (ignore_eos)")
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--agent", nargs="+", choices=AGENT_CONFIGS, default=AGENT_CONFIGS, help="Workloads to run")
    p.add_argument("--agent_data", type=str, default=None, help="HF dataset repo id or local dir (bench.py default)")
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=["base", "fanout", "sdraft"])
    p.add_argument("--dump", action="store_true",
                   help="Also save each run's prompt and output token ids to <out>/<workload>_<mode>.jsonl")
    p.add_argument("--smoke", action="store_true",
                   help=f"Smoke test: 10 prompts of one workload ({SMOKE_WORKLOAD} unless --agent is given)")
    p.add_argument("--out", type=str, default=None, help="Results dir (default: agent_results/<model>_o<output_len>)")
    p.add_argument("--wandb", action="store_true", help="Log each run to wandb")
    p.add_argument("--group", type=str, default=None, help="Wandb group name")
    a = p.parse_args(argv)
    if a.qwen:
        a.llama = False
    a.size = a.size or ("70" if a.llama else "32")
    a.gpus = a.gpus or (5 if a.llama and a.size == "70" else 3)
    if a.smoke:
        a.numseqs = 10
        if "--agent" not in (argv if argv is not None else sys.argv):
            a.agent = [SMOKE_WORKLOAD]
        else:
            a.agent = a.agent[:1]
    tag = f"{'llama' if a.llama else 'qwen'}{a.size}_o{a.output_len}" + ("_smoke" if a.smoke else "")
    a.out = a.out or os.path.join("agent_results", tag)
    a.tag = tag
    return a


def build_cmd(a, workload, mode):
    cmd = [sys.executable, "-O", os.path.join(BENCH_DIR, "bench.py"), "--llama" if a.llama else "--qwen",
           "--size", a.size, "--gpus", str(a.gpus), "--spec", "--async", "--k", str(a.k), "--f", str(a.f),
           "--b", "1", "--temp", str(a.temp), "--numseqs", str(a.numseqs), "--output_len", str(a.output_len),
           "--max_model_len", str(a.max_model_len), "--agent", workload, *MODES[mode],
           "--name", f"agent_{a.tag}_{workload}_{mode}"]
    if a.agent_data:
        cmd += ["--agent_data", a.agent_data]
    if a.dump:
        cmd += ["--dump_outputs", os.path.abspath(os.path.join(a.out, f"{workload}_{mode}.jsonl"))]
    if a.wandb:
        cmd += ["--wandb"] + (["--group", a.group] if a.group else [])
    return cmd


def run_one(cmd, log_path):
    """Run one bench.py, echoing and saving its output; kill leftover engine workers after."""
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=BENCH_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        try:
            for line in proc.stdout or []:
                sys.stdout.write(line)
                log.write(line)
            proc.wait()
        finally:
            try:  # engine workers share the process group and can outlive bench.py
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    with open(log_path) as f:
        return f.read()


def parse_metrics(log_text):
    return {k: (re.findall(p, log_text) or [""])[-1] for k, p in METRICS.items()}


def speedup_table(rows):
    tps = {(r["workload"], r["mode"]): float(r["decode_tok_s"]) for r in rows if r["decode_tok_s"]}
    workloads = list(dict.fromkeys(r["workload"] for r in rows))
    others = [m for m in dict.fromkeys(r["mode"] for r in rows) if m != "base"]
    lines = ["workload".ljust(22) + "".join(f"{m + '/base':>14}" for m in others)]
    for w in workloads:
        cells = [f"{tps[w, m] / tps[w, 'base']:.3f}" if (w, "base") in tps and (w, m) in tps else "-" for m in others]
        lines.append(w.ljust(22) + "".join(f"{c:>14}" for c in cells))
    return "\n".join(lines)


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "results.csv")
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    done = {(r["workload"], r["mode"]) for r in rows}
    failed = []
    for w in a.agent:
        for m in a.modes:  # modes inner, so one workload's runs are close in time
            if (w, m) in done:
                print(f"skip {w}/{m} (in {csv_path})")
                continue
            cmd = build_cmd(a, w, m)
            print(f"\n=== {w} / {m}\n{' '.join(cmd)}", flush=True)
            metrics = parse_metrics(run_one(cmd, os.path.join(a.out, f"{w}_{m}.log")))
            if not metrics["decode_tok_s"]:
                failed.append(f"{w}/{m}")
                print(f"!!! {w}/{m} failed, see {a.out}/{w}_{m}.log")
                continue
            rows.append({"workload": w, "mode": m, "numseqs": a.numseqs, "output_len": a.output_len, **metrics})
            with open(csv_path, "w", newline="") as f:  # rewrite after every run, so a crash keeps results
                csv.DictWriter(f, FIELDS).writeheader()
                csv.DictWriter(f, FIELDS).writerows(rows)
    table = speedup_table(rows)
    with open(os.path.join(a.out, "speedup.txt"), "w") as f:
        f.write(table + "\n")
    print(f"\n{table}\nresults: {csv_path}")
    if failed:
        print(f"failed runs: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
