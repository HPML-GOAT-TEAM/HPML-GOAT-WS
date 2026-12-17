"""Replay greedy SD / SSD rounds from draft traces (CPU).

A round starts at output position t with K draft proposals (the draft's argmax at t..t+K-1).
It accepts k = the number of leading positions whose rank is 0, then the target emits the bonus
token at b = t+k, so the round yields k+1 tokens. Round boundaries depend only on the ranks and K,
never on the fan-out, so we compute them once (`rounds`) and score any fan-out against them.

SSD cache hit, as in ssd/utils/async_helpers/async_spec_helpers.py:get_forked_recovery_tokens_from_logits:
the cache holds the top-F_k draft tokens at each position k, excluding the proposed token at
k < K (which is rank 0 and is known to be wrong if the round stopped there), and including it at k = K.
So hit  <=>  1 <= rank[b] <= F_k  (k < K)   or   rank[b] < F_K  (k = K).
F is `fan_out_list` when this round's speculation came from a cache hit, else `fan_out_list_miss`;
the first speculation after prefill is just-in-time, i.e. the miss state.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Rounds:
    K: int
    seq: np.ndarray  # [R] sequence index
    t: np.ndarray    # [R] first output position of the round
    k: np.ndarray    # [R] accepted proposals
    r: np.ndarray    # [R] draft rank of the bonus token, -1 if the round ran off the end (no bonus)

    @property
    def tokens(self):  # tokens produced per round
        return self.k + (self.r >= 0)


def rounds(ranks: np.ndarray, K: int) -> Rounds:
    """ranks [N, T] -> every round of greedy speculative decoding with lookahead K."""
    S, Ts, Ks, Rs = [], [], [], []
    N, T = ranks.shape
    for i in range(N):
        nz = np.flatnonzero(ranks[i] != 0)  # rejection positions, sorted
        t = 0
        while t < T:
            j = np.searchsorted(nz, t)
            first_rej = nz[j] if j < len(nz) else T
            k = min(first_rej - t, K, T - t)
            b = t + k
            S.append(i); Ts.append(t); Ks.append(k)
            Rs.append(ranks[i, b] if b < T else -1)
            t = b + 1
    return Rounds(K, np.array(S), np.array(Ts), np.array(Ks), np.array(Rs))


def hits(R: Rounds, F) -> np.ndarray:
    """Hit mask [R] when every round uses the fan-out list F (len K+1). Rounds without a bonus are False."""
    F = np.asarray(F)
    Fk = F[R.k]
    h = np.where(R.k < R.K, (R.r >= 1) & (R.r <= Fk), R.r < Fk)
    return h & (R.r >= 0)


def hits_stateful(R: Rounds, flh, flm) -> np.ndarray:
    """Hit mask when the list depends on whether the previous round hit (flh != flm)."""
    hh, hm = hits(R, flh), hits(R, flm)
    out = np.zeros(len(R.k), bool)
    prev, last_seq = False, -1
    for n in range(len(R.k)):
        if R.seq[n] != last_seq:
            prev, last_seq = False, R.seq[n]
        out[n] = hh[n] if prev else hm[n]
        prev = out[n]
    return out


def summarize(R: Rounds, hit: np.ndarray | None = None, mask: np.ndarray | None = None) -> dict:
    m = np.ones(len(R.k), bool) if mask is None else mask
    has_bonus = m & (R.r >= 0)
    out = {"rounds": int(m.sum()), "tokens": int(R.tokens[m].sum()),
           "E": float(R.tokens[m].mean()), "mean_k": float(R.k[m].mean())}
    if hit is not None:
        out["p_hit"] = float(hit[has_bonus].mean())
    return out
