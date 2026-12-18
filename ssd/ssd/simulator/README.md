# Context-aware verification-outcome allocation: internal CPU research lab

This folder is an independent, reproducible probability simulator and trace-evaluation adapter. It does not call a GPU model or modify the SSD repository.

## Existing mathematical model

Each `VerificationContext` represents one **already sampled** draft path with `p[k,t]`, `q[k,t]` and proposals `x[k]`. The first rejection at k has `w_k = prod_{i<k} a_i (1-a_k)`, and its correction token is drawn from the normalized residual `(p[k]-q[k])_+ / sum((p[k]-q[k])_+)`. For `k=K`, the target supplies the bonus token. Candidates are ranked by the draft q, excluding the drafted token at rejection positions. A fixed budget M funds a prefix of the ranking at each k.

The statistic `gain[k,j]=mean_c w_k(c) r_k(t_{k,j}(c) | c)` measures expected **cache-hit probability** added by the j-th draft-ranked candidate, not its GPU speed benefit. Conditional residuals are not replaced by global recovery-token frequencies.

## Reproduce

Install `numpy`, `matplotlib`, `pytest` (Python >=3.10).

```bash
python -m pytest -q
python run_study.py --out results --K 7 --V 32 --M 24 --n-train 2400 --n-test 800 --repetitions 3 --seed 20
```

`results/study_results.json` contains every seed/configuration; `results/policy_results.csv` stores all policy scores and allocations; `results/delta_results.csv` stores paired per-context differences; three PNG figures are generated. Figures and percentages are **synthetic CPU simulation**, not real Qwen or A100 results. `entropy_bucket_dp_diagnostic` uses a draft-observable entropy feature but requires variable fan-out layouts unsupported by the current fixed CUDA-graph implementation; context-specific target-p oracle bounds are not deployable.

## Transition to real SSD traces

At each actual verification round, capture:

```json
{"request_id":"req-1","k":2,"recovery_token":55,"candidates":[31,55,12,16,18,20,19,22]}
```

Here `candidates` is the pre-verification q-ranked candidate list **for the realized k**, with all up to R ranks captured regardless of which F is currently used. The list must exclude the drafted token if k<K; use bonus candidates if k=K. `request_id` is the original prompt/sequence identifier, not a random per-step ID. Do NOT select or rerank `candidates` based on the realized target token. Record the draft policy and sampler coefficient C, target/draft checkpoints, tokenizer, precision, seed, request IDs, and whether the record came from a hit or miss. Logs that only contain `cache_hit=true/false` cannot evaluate other F counterfactually.

```bash
python trace_replay.py recorded_rounds.jsonl --K 7 --R 8 --M 24 --out results/trace_policy.csv
```

The adapter group-splits requests so the same request cannot appear in both calibration and held-out sets. At ranking depth R it can only evaluate `F_k <= R`. The script is NOT a GPU trace collector; instrumentation still must be added to the engine and independently verified. At a fixed draft sampling policy, the offline comparison estimates one-step coverage; it does NOT guarantee the changed allocation preserves contexts, numerical output, scheduling, or end-to-end throughput. Change of C needs new calibration traces.

## Research questions / limitations

1. Does empirical prefix DP beat the geometric baseline in held-out real verifier traces, or only on synthetic distributions?
2. Is the **allocation** gap small relative to the unachievable target-aware **token-selection oracle** gap?
3. Does any hit improvement translate to less target waiting, or does a larger drafting tree become the critical path?
4. How much does effective batch size change wait costs and the optimal policy?
5. Can better suffix or n-gram nominations reduce the gap to the oracle without target information?

For transparency: the user's reference report notes that their course forbids AI-written analysis in the final deliverable. This folder and accompanying PDF are for internal discussion, code/reproducibility, and independent verification; authors of a course submission must write their own analysis.
