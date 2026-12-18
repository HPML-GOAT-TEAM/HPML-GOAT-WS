# SSD policy viewer — starter for `alternative-fanout-strategy`

This is an **offline-first side-by-side token viewer**, not a GPU model server. It displays two completed GPU runs, comparing decoded text and token IDs for the same prompts. It never uploads data.

It is based on read-only inspection of branch `alternative-fanout-strategy` at commit `7d9f36bf0e2d29f1721eea75e42a760beb800b69`.

## 1. Prepare your local branch (one time)

From your checkout:

```bash
git switch alternative-fanout-strategy
python /path/to/ssd_policy_viewer_starter/apply_local_patches.py /path/to/HPML-GOAT-WS
git diff  # inspect changes before committing
```

The guarded patch fixes `MQ_LEN` when `--flh` is supplied, wires the existing `--prompt_offset` through `bench_helpers.py`, and adds `--dump_outputs` to `ssd/bench/bench.py`. **It only modifies local files, never GitHub.** It does **not** change the implementation's candidate ordering.

## 2. GPU comparison

After estimating `OURS_F` from real calibration traces, run with the identical budget. Example **placeholder only** (this is an existing static DP allocation, not a newly learned result):

```bash
export SSD_REPO=/path/to/HPML-GOAT-WS
export OURS_F='6 5 3 3 2 2 1 2'
export REPS=3
bash /path/to/ssd_policy_viewer_starter/run_gpu_pair.sh
```

Run outputs are saved under `gpu_comparison/`. Note that `bench.py --all` depends on the team's dataset setup; model checkpoints and A100 GPUs must be accessible. Runtime isn't available in this chat. The script compares **allocation lists** while keeping draft-ranked token selection unchanged.

## 3. Open the browser viewer

Open `index.html` directly in Chrome/Safari. Load `gpu_comparison/reference_r1.jsonl` and `gpu_comparison/ours_r1.jsonl`. Choose a prompt to compare generated text and each token ID. A Python web server is not required.

If the outputs differ, do not claim a correctness failure solely from the difference; BF16 and execution paths may cause numerical divergence. Test invariants, greedy accuracy, and positive-temperature distributions separately.

## 4. Further work

The current branch contains only a **global, context-independent** NumPy allocation table. It does not yet estimate contextual marginals from real traces. Integrate the context-aware trace adapter and held-out evaluation after collecting actual verifier outcomes.

After the fixed fan-out comparison, instrument `ssd/ssd/engine/draft_runner.py` and `ssd/ssd/engine/verifier.py` to record `k`, recovery token `t*`, ranked recovery candidates, hit/miss, and per-round times. Candidate ranking must be logged **before** verification, not retroactively chosen using target outcomes. Only then add the second policy comparison: learned/suffix-based token nomination under fixed F, with no target-information leakage.

## Experiment interpretation

- Allocation study: Saguaro's existing ranker, geometric/uniform `F` versus empirical-DP `F`. GPU integration requires no candidate-ranker replacement.
- Token-selection study: fixed `F`, draft-topk versus an implementable candidate-ranker. The target-aware oracle is offline only.
- Final evaluation: actual hit rates, tokens/step, throughput, draft critical-path time, and correctness on held-out prompts, multiple sessions, batch sizes, and stochastic decoding.

## UI smoke test

Load `reference_demo.jsonl` and `ours_demo.jsonl` into `index.html` to verify the viewer. Both files contain **invented demonstration token IDs**, not actual research results. The comparison should show 2 matched prompts, 1 identical output, and a first differing token index of 2 for prompt 1.
