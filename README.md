# HPML-GOAT-WS

**A comparison of ways to use the verifier's time in [Speculative Speculative Decoding (SSD)](https://arxiv.org/abs/2603.03251).**
HPML Fall 2026, Team 37: Anibal Jose Angulo, Begum Cicekdag, Bartu Koksal, Jason Lin, Jack Lee.

SSD drafts for every likely verification outcome while the target verifies (fan-out). We ask what else the drafter could do with that time:

- **RQ1** Is there a better fan-out? (accept-only, one branch, uniform, geometric, static DP, empirical DP)
- **RQ2** Is there a better use than fan-out? (suffix-tree drafting, on paper prompts and agent traces)
- **RQ3** Is there a cost model for the trade-off? (hit rate vs. wait per round)

All options run in one SSD engine (a fork of [tanishqkumar/ssd](https://github.com/tanishqkumar/ssd)), Qwen3-32B target (TP=2) + Qwen3-0.6B draft on a third A100.

## Branches

| Branch | What is there |
| --- | --- |
| `main` | SSD engine + suffix methods, policy and agent benchmarks, CPU replay (`lowres/`), profiling, all main results |
| `alternative-fanout-strategy` | Empirical DP fan-out: engine trace logging, trace replay and synthetic simulator (`ssd/ssd/simulator/`), paired GPU runner + policy viewer (`ssd/tools/policy_viewer/`) |

## Layout (`main`)

```
ssd/            SSD engine (our changes: suffix fan-out and suffix drafting, NVTX ranges)
ssd/bench/      bench.py + our runners: run_policy_bench.py, run_agent_bench.py, offline_suffix_proxy.py
ssd/profiling/  Nsight + W&B profiling scripts
lowres/         CPU replay and latency model (no GPU needed)
results/        logs and CSVs behind the report
infra/          shared Azure GPU VM tooling
```

## Quick start

Setup follows upstream ([`ssd/README.md`](ssd/README.md)): `cd ssd && uv sync`, then set `SSD_HF_CACHE`, `SSD_DATASET_DIR`, `SSD_CUDA_ARCH=8.0` (A100). Suffix options also need `arctic-inference`. Run from `ssd/`, always with `python -O`.

**1. Baselines and SSD** (paper prompts, `--all` = 4 datasets)

```bash
python -O bench/bench.py --qwen --size 32 --gpus 2 --b 1 --temp 0 --numseqs 128 --output_len 512 --all                # AR
python -O bench/bench.py --qwen --size 32 --gpus 2 --spec --k 5 --b 1 --temp 0 --numseqs 128 --output_len 512 --all   # SD
python -O bench/bench.py --qwen --size 32 --gpus 3 --spec --async --k 7 --f 3 --b 1 --temp 0 --numseqs 128 --output_len 512 --all  # SSD
```

**2. `bench.py` flags we use** (★ = added by us)

| Flag | Effect |
| --- | --- |
| `--flh 6 5 3 3 2 2 1 2` / `--flm ...` | Fan-out list on hit / miss (must sum to `f*(k+1)`); upstream flag |
| ★ `--suffix` | Suffix tree nominates fan-out branches |
| ★ `--suffix_draft miss\|always` | Suffix tree replaces the draft on a miss / every round |
| ★ `--suffix_global N` | Share a suffix tree over the last N responses (`-1` = all) |
| ★ `--agent <workload>` | Agent-trace prompts (`openhands`, `swe_agent`, `apigen_mt`, `hermes_fc`, `agentinstruct_os_db`) |
| ★ `--dump_outputs <file>` | Save output token ids (correctness check vs. AR) |

**3. RQ1: fan-out policies** (accept-only, one branch, uniform, geometric, static DP, suffix)

```bash
python bench/run_policy_bench.py --smoke             # every policy, 2 prompts/dataset
python bench/run_policy_bench.py --reps 3            # core set -> policy_results/results.csv, summary.txt
python bench/run_policy_bench.py --set sweep         # draft-budget sweep
```

**4. RQ2: agent-trace benchmark** (5 workloads × 40 prompts; HF dataset `jaxon3062/ssd-agent-workloads`, private, or a local copy via `--agent_data`)

```bash
python bench/run_agent_bench.py --qwen --smoke       # one workload, every mode
python bench/run_agent_bench.py --qwen               # modes: base, fanout (--suffix), sdraft (--suffix_draft miss), both
```

**5. RQ3: CPU replay, no GPU** — see [`lowres/README.md`](lowres/README.md) (`uv sync && uv run pytest -q`).

**Empirical DP** (other branch): `git checkout alternative-fanout-strategy`, then follow [`ssd/ssd/simulator/README.md`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/blob/alternative-fanout-strategy/ssd/ssd/simulator/README.md) and [`ssd/tools/policy_viewer/README.md`](https://github.com/HPML-GOAT-TEAM/HPML-GOAT-WS/blob/alternative-fanout-strategy/ssd/tools/policy_viewer/README.md).

## Tests

```bash
cd ssd && python -m pytest tests -q
cd lowres && uv run pytest -q
```

## Citation

Built on SSD (Kumar, Dao, May, ICLR 2026, [arXiv:2603.03251](https://arxiv.org/abs/2603.03251)) and SuffixDecoding ([arXiv:2411.04975](https://arxiv.org/abs/2411.04975)).
