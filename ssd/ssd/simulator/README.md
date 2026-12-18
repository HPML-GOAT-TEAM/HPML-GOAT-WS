# Context-aware verification-outcome allocation: internal CPU research lab

This folder is an independent, reproducible probability simulator and trace-evaluation adapter. It does not call a GPU model or modify the SSD repository.

## Existing mathematical model

Each `VerificationContext` represents one **already sampled** draft path with `p[k,t]`, `q[k,t]` and proposals `x[k]`. The first rejection at k has `w_k = prod_{i<k} a_i (1-a_k)`, and its correction token is drawn from the normalized residual `(p[k]-q[k])_+ / sum((p[k]-q[k])_+)`. For `k=K`, the target supplies the bonus token. Candidates are ranked by the draft q, excluding the drafted token at rejection positions. A fixed budget M funds a prefix of the ranking at each k.

The statistic `gain[k,j]=mean_c w_k(c) r_k(t_{k,j}(c) | c)` measures expected **cache-hit probability** added by the j-th draft-ranked candidate, not its GPU speed benefit. Conditional residuals are not replaced by global recovery-token frequencies.

## Reproduce

Install `numpy`, `matplotlib`, `pytest` (Python >=3.10).

```bash
python -m pytest -q
python run_study.py --out generated_results --K 7 --V 32 --M 24 --n-train 2400 --n-test 800 --repetitions 3 --seed 20
```

Generated files go under `generated_results/` by default so study runs do not overwrite the committed reference artifacts in `results/`. `study_results.json` contains every seed/configuration; `policy_results.csv` stores policy records; `oracle_results.csv` stores separate oracle-bound records and their information provenance; `delta_results.csv` stores paired per-context differences; three PNG figures are generated. Synthetic records use `result_provenance="synthetic"`; real trace replay uses `result_provenance="cpu-replayed"`. Figures and percentages are **synthetic CPU simulation**, not real Qwen or A100 results. `entropy_bucket_dp_diagnostic` uses a draft-observable entropy feature but requires variable fan-out layouts unsupported by the current fixed CUDA-graph implementation.

The synthetic study reports three deliberately distinct quantities on the same context subset: fixed F with draft-q ranking; target-informed candidate selection while holding that F fixed; and joint target-informed allocation plus candidate selection. The latter two use the full target distribution, never the realized recovery token, and are unavailable for real traces.

## Transition to real SSD traces

Capture the target and draft event streams. Only prediction events carry a cache epoch. A lookup names its source explicitly; target verification intentionally has no cache epoch:

```json
{"schema_version":1,"run_id":"study-17","event_type":"request_created","request_id":"seq-17","seq_id":17,"prompt_hash":"0000000000000000000000000000000000000000000000000000000000000000","dataset":"gsm","dataset_row":4,"split":"unspecified"}
{"schema_version":1,"run_id":"study-17","event_type":"prediction_created","request_id":"seq-17","cache_epoch":3,"seq_id":17,"spec_round":8,"allocation":[2,2,2],"candidate_rankings":[[31,55],[8,9],[12,16]]}
{"schema_version":1,"run_id":"study-17","event_type":"target_verification","request_id":"seq-17","seq_id":17,"spec_round":8,"k":0,"accepted_prefix":0,"recovery_token":55,"lookup_key":[17,0,55]}
{"schema_version":1,"run_id":"study-17","event_type":"cache_lookup","request_id":"seq-17","seq_id":17,"spec_round":9,"source_verification_round":8,"source_cache_epoch":3,"lookup_key":[17,0,55],"observed_hit":true,"cache_state":"active"}
```

Replay requires `schema_version=1` and one identical nonempty `run_id` on every engine event across all input files. It joins the lookup to prediction with `(source_cache_epoch, seq_id, source_verification_round)` and to verification with `(seq_id, source_verification_round)`. Duplicate prediction keys are rejected. Replay never derives a join from event order. `candidate_rankings` is captured at prediction creation for every k and through rank R regardless of the logged F. Rows k<K exclude the drafted token; k=K contains bonus candidates. Do not select or rerank candidates using the realized target token. Replay first checks that `allocation` reproduces `observed_hit`, then computes counterfactual gains. Formal calibration aborts if any logged allocation fails that reproduction check; `--allow-replay-disagreements` exists only for explicitly labeled exploratory output. Unaligned legacy rows contain no logged-policy reproduction evidence and are blocked by default; `--allow-unvalidated-legacy` labels their output exploratory rather than validated.

An initial lookup has `cache_state="initial_empty"`, null source fields, and `observed_hit=false`. Preemption and completion are linked through lifecycle `pending_lookup_round`; cache replacement is identified from cache state or an epoch mismatch. Missing source events, target events, keys, or inconsistent hit evidence are classified `missing_or_corrupt`; they are excluded and never counted as misses. Old one-row-per-round records are accepted only with `"alignment":"unaligned"`.

```bash
python trace_replay.py target_events.jsonl draft_events.jsonl --K 7 --R 24 --M 24 --out generated_results/trace_policy.csv
```

The adapter requires valid SHA-256 `prompt_hash` metadata from `request_created` for every eligible aligned round and groups calibration/held-out data by that hash, enforcing disjoint prompts even if a prompt has multiple request IDs. Request-ID splitting is retained only for explicitly unaligned legacy rows. The CLI evaluates uniform, geometric, existing static-DP, and empirical prefix-DP allocations on exactly the same held-out records; R defaults to 24 and can only evaluate `F_k <= R`. Real replay marks target-informed bounds unavailable: a realized token and candidate list are not a target probability distribution. The script is NOT a GPU trace collector. At a fixed draft sampling policy, offline comparison estimates one-step coverage; it does NOT guarantee changed allocation preserves contexts, numerical output, scheduling, or end-to-end throughput. The runtime preserves the logged selected candidates and extends their ranking, but tied logits can make `torch.topk(logits, F)` differ from the prefix of `torch.topk(logits, R)` for a counterfactual F. Therefore the DP is exact for the recorded ranking, not every possible runtime tie resolution, and changed allocations require GPU validation. Change of C needs new calibration traces.

## Greedy and stochastic terminology

Greedy decoding means the draft/target token choice is an argmax under the configured model; it does not mean the allocation is optimized by a greedy marginal algorithm. The prefix allocator is an exact dynamic program because buying rank j requires buying all earlier ranks. Stochastic mode means proposals and verifier accept/reject/recovery outcomes are sampled under the configured p/q sampler. Synthetic Monte Carlo samples those outcomes; trace replay does not resample them and only evaluates the recorded policy distribution.

## Research questions / limitations

1. Does empirical prefix DP beat the geometric baseline in held-out real verifier traces, or only on synthetic distributions?
2. Is the **allocation** gap small relative to the unachievable target-aware **token-selection oracle** gap?
3. Does any hit improvement translate to less target waiting, or does a larger drafting tree become the critical path?
4. How much does effective batch size change wait costs and the optimal policy?
5. Can better suffix or n-gram nominations reduce the gap to the oracle without target information?

For transparency: the user's reference report notes that their course forbids AI-written analysis in the final deliverable. This folder and accompanying PDF are for internal discussion, code/reproducibility, and independent verification; authors of a course submission must write their own analysis.
