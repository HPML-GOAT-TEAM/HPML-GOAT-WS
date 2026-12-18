"""Independent CPU laboratory for context-dependent SSD outcome allocation.

A context is an *already sampled speculative path*. It stores p/q distributions
conditioned on that hypothetical draft path. It is an analytical calibration
object, NOT data automatically available to the online draft GPU.

0-based k: number of accepted proposals. k=K denotes bonus-token outcome.
0-based j: rank among eligible recovery tokens; j is NOT a token ID.
M: number of pre-drafted (k,t) continuations, unrelated to engine's batch B.

Run: python contextual_allocation.py
Dependencies: NumPy only (plus pytest for tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence
import numpy as np

try:
    from .prefix_dp import exact_budget_prefix_dp
except ImportError:  # Direct script execution from this directory.
    from prefix_dp import exact_budget_prefix_dp


@dataclass
class VerificationContext:
    """Distributions along a single hypothetical draft path.

    p[k,t], q[k,t] have shape [K+1,V]. Rows 0..K-1 are the
    distributions for speculative proposals x[k]. p[K] is the target
    bonus distribution; q[K] ranks bonus-outcome candidates.

    Crucially, p/q on the hypothetical path depend on x[:k]. This
    object represents one such path, not all paths of an LM.
    """
    p: np.ndarray
    q: np.ndarray
    x: np.ndarray
    label: str = ""

    def __post_init__(self):
        self.p = np.asarray(self.p, dtype=float)
        self.q = np.asarray(self.q, dtype=float)
        self.x = np.asarray(self.x, dtype=int)
        if self.p.ndim != 2 or self.p.shape != self.q.shape or self.p.shape[0] < 2:
            raise ValueError("p,q must have matching shape [K+1,V], K>=1")
        K, V = self.p.shape[0] - 1, self.p.shape[1]
        if V < 2 or self.x.shape != (K,):
            raise ValueError("invalid vocabulary size or draft-token shape")
        if not (np.isfinite(self.p).all() and np.isfinite(self.q).all()):
            raise ValueError("p/q must be finite")
        if np.any(self.p < 0) or np.any(self.q < 0):
            raise ValueError("p/q must be nonnegative")
        if not np.allclose(self.p.sum(axis=1), 1, atol=1e-10) or not np.allclose(self.q.sum(axis=1), 1, atol=1e-10):
            raise ValueError("each p/q row must sum to one")
        if np.any(self.x < 0) or np.any(self.x >= V):
            raise ValueError("draft token IDs out of range")
        if np.any(self.q[np.arange(K), self.x] <= 0):
            raise ValueError("drafted tokens must have positive probability under q")

    @property
    def K(self) -> int:
        return self.p.shape[0] - 1

    @property
    def V(self) -> int:
        return self.p.shape[1]

    @property
    def acceptance(self) -> np.ndarray:
        i = np.arange(self.K)
        return np.minimum(1.0, self.p[i, self.x] / self.q[i, self.x])

    @property
    def weights(self) -> np.ndarray:
        """w[k]=P(first rejection at k | fixed draft path); w[K]=P(all accept)."""
        a = self.acceptance
        survival = np.r_[1.0, np.cumprod(a)]
        w = np.r_[survival[:-1] * (1 - a), survival[-1]]
        assert np.isclose(w.sum(), 1.0, atol=1e-10)
        return w

    @property
    def conditional_recovery(self) -> np.ndarray:
        """r[k,t] is normalized (p-q)_+ on rejection; p[K] for bonus.

        A zero row means the rejection event has zero probability.
        """
        r = np.zeros_like(self.p)
        residual = np.maximum(self.p[:self.K] - self.q[:self.K], 0)
        denom = residual.sum(axis=1)
        valid = denom > 1e-14
        r[:self.K][valid] = residual[valid] / denom[valid, None]
        r[self.K] = self.p[self.K]
        return r

    @property
    def ranks(self) -> tuple[tuple[int, ...], ...]:
        """Engine-matching q-ranked alternatives; exclude x[k] for k<K."""
        out = []
        for k in range(self.K + 1):
            ranked = np.argsort(-self.q[k], kind="stable")
            if k < self.K:
                ranked = ranked[ranked != self.x[k]]
            out.append(tuple(map(int, ranked)))
        return tuple(out)

    @property
    def capacities(self) -> np.ndarray:
        return np.asarray([self.V - 1] * self.K + [self.V], dtype=int)

    def rank_gains(self) -> np.ndarray:
        """g[k,j] = w[k] r[k, t_{k,j}(c)]; zero padded to [K+1,V]."""
        r, w = self.conditional_recovery, self.weights
        result = np.zeros((self.K + 1, self.V), dtype=float)
        for k, order in enumerate(self.ranks):
            result[k, :len(order)] = w[k] * r[k, list(order)]
        assert np.isclose(result.sum(), 1.0, atol=1e-10)
        return result

    def outcome_mass(self) -> np.ndarray:
        """Context-level joint probability over (k,t); NOT rank indexed."""
        return self.weights[:, None] * self.conditional_recovery

    def draft_entropy(self) -> float:
        """Observable-from-draft feature, no target p required."""
        q0 = self.q[0]
        nonzero = q0 > 0
        return float(-(q0[nonzero] * np.log(q0[nonzero])).sum())


@dataclass(frozen=True)
class Observation:
    context_id: int
    k: int
    t: int


def _validate_contexts(contexts: Sequence[VerificationContext]) -> tuple[int, int]:
    if not contexts:
        raise ValueError("need at least one context")
    K, V = contexts[0].K, contexts[0].V
    if any(c.K != K or c.V != V for c in contexts):
        raise ValueError("contexts must share K and V")
    return K, V


def average_rank_gains(contexts: Sequence[VerificationContext]) -> np.ndarray:
    _validate_contexts(contexts)
    return np.mean([c.rank_gains() for c in contexts], axis=0)


def sample_observations(contexts: Sequence[VerificationContext], seed=0, per_context=1) -> list[Observation]:
    """Sample actual verifier events via sequential accept/reject, then residual/bonus.

    Does NOT sample (k,t) from the precomputed outcome_mass table. This is an
    independent Monte Carlo validation path for the table and allocations.
    """
    _validate_contexts(contexts)
    if per_context < 1:
        raise ValueError("per_context must be positive")
    rng = np.random.default_rng(seed)
    observations = []
    for cid, c in enumerate(contexts):
        a = c.acceptance
        r = c.conditional_recovery
        for _ in range(per_context):
            k = c.K
            for i in range(c.K):
                if rng.random() >= a[i]:
                    k = i
                    break
            t = int(rng.choice(c.V, p=r[k]))
            observations.append(Observation(cid, k, t))
    return observations


def empirical_rank_gains(contexts: Sequence[VerificationContext], obs: Sequence[Observation]) -> np.ndarray:
    """Estimate E_c[w[k]r_k(t_{k,j}(c)|c)] using realized (k,t) only.

    Each observation is one verification round. The same context can be repeated
    for simulator experiments. At real inference time, the complete candidate
    ordering must have been recorded BEFORE the verifier outcome was revealed.
    """
    K, V = _validate_contexts(contexts)
    if not obs:
        raise ValueError("need observed outcomes")
    gains = np.zeros((K + 1, V), dtype=float)
    reverse_rank = [
        [{t:j for j,t in enumerate(row)} for row in c.ranks] for c in contexts
    ]
    for o in obs:
        if not (0 <= o.context_id < len(contexts) and 0 <= o.k <= K and 0 <= o.t < V):
            raise ValueError("invalid observation")
        j = reverse_rank[o.context_id][o.k].get(o.t)
        if j is not None:
            gains[o.k, j] += 1
    return gains / len(obs)


def _capacities(K: int, V: int) -> np.ndarray:
    return np.asarray([V - 1] * K + [V], dtype=int)


def score(gains: np.ndarray, F: Sequence[int]) -> float:
    gains = np.asarray(gains, dtype=float)
    F = np.asarray(F, dtype=int)
    if gains.ndim != 2 or F.shape != (gains.shape[0],):
        raise ValueError("invalid gain matrix or F")
    caps = _capacities(gains.shape[0] - 1, gains.shape[1])
    if (F < 0).any() or (F > caps).any():
        raise ValueError("F out of bounds")
    return float(sum(gains[k, :int(f)].sum() for k,f in enumerate(F)))


def exact_prefix_dp(gains: np.ndarray, M: int) -> tuple[np.ndarray, float]:
    """Optimal global integer allocation for q-ranked prefixes under exact M."""
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 2 or not np.isfinite(gains).all() or (gains < 0).any():
        raise ValueError("gain matrix must be finite and nonnegative [K+1,V]")
    n, V = gains.shape
    if n < 2 or V < 2:
        raise ValueError("invalid gain matrix shape")
    caps = _capacities(n - 1, V)
    if not isinstance(M, (int, np.integer)) or not 0 <= M <= caps.sum():
        raise ValueError("invalid branch budget M")
    F, value = exact_budget_prefix_dp(gains, caps, M)
    assert np.isclose(score(gains,F), value, atol=1e-10)
    return F, value


def uniform_allocation(K:int,V:int,M:int)->np.ndarray:
    caps = _capacities(K,V)
    if not 0 <= M <= caps.sum(): raise ValueError("invalid budget")
    F = np.zeros(K+1,dtype=int)
    for _ in range(M):
        k = min((k for k in range(K+1) if F[k] < caps[k]), key=lambda i:(F[i],i))
        F[k]+=1
    return F


def geometric_allocation(weights: np.ndarray, V: int, M: int, exponent=0.5)->np.ndarray:
    """Theorem 12 style apportionment, with supplied weights and integer caps.

    For a paper-like baseline, pass modelled capped-geometric weights; for a
    measured-weight heuristic, pass observed w. Neither is exact in general.
    """
    weights = np.asarray(weights,dtype=float)
    K = len(weights)-1
    caps = _capacities(K,V)
    if K < 1 or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid weights")
    if not 0 <= M <= caps.sum(): raise ValueError("invalid budget")
    if not 0 < exponent <= 1: raise ValueError("invalid exponent")
    if M == 0: return np.zeros(K+1,dtype=int)
    mass = weights ** exponent
    if mass.sum() == 0: return uniform_allocation(K,V,M)
    ideal = M * mass / mass.sum()
    F = np.minimum(np.floor(ideal).astype(int),caps)
    while F.sum() < M:
        eligible = np.flatnonzero(F < caps)
        k = int(max(eligible,key=lambda i:(ideal[i]-F[i],-i)))
        F[k]+=1
    return F


def exhaustive_prefix(gains: np.ndarray, M: int):
    """Use only for tiny test cases."""
    K,V = gains.shape[0]-1,gains.shape[1]
    best, val = None, -1.0
    for cand in product(*(range(c+1) for c in _capacities(K,V))):
        if sum(cand)==M:
            s = score(gains,cand)
            if s > val+1e-14: best,val = np.asarray(cand,dtype=int),s
    return best,val


def target_informed_oracles(
    contexts: Sequence[VerificationContext], F: Sequence[int]
) -> tuple[float, float, float]:
    """Distribution-informed bounds without using a realized recovery token.

    Returns, in order: fixed ``F`` with draft-q ranking; target-informed token
    selection with the same ``F``; and joint target-informed allocation plus
    token selection under the same total budget. The latter two use each
    context's full target distribution and are not deployable policies.
    """
    K, V = _validate_contexts(contexts)
    F = np.asarray(F, dtype=int)
    caps = _capacities(K, V)
    if F.shape != (K + 1,) or np.any(F < 0) or np.any(F > caps):
        raise ValueError("F out of bounds")
    M = int(F.sum())
    fixed_draft, fixed_target, joint_target = [], [], []
    for c in contexts:
        mass = c.outcome_mass()
        fixed_draft.append(score(c.rank_gains(), F))
        fixed_target.append(sum(
            float(np.sort(mass[k])[-f:].sum()) if f else 0.0
            for k, f in enumerate(F)
        ))
        joint_target.append(float(np.sort(mass.ravel())[-M:].sum()) if M else 0.0)
    return tuple(float(np.mean(values)) for values in
                 (fixed_draft, fixed_target, joint_target))


def mean_weights(contexts: Sequence[VerificationContext]) -> np.ndarray:
    _validate_contexts(contexts)
    return np.mean([c.weights for c in contexts],axis=0)


def fit_entropy_buckets(contexts: Sequence[VerificationContext], obs: Sequence[Observation], M: int):
    """Train 2 F allocations using ONLY an observable draft-entropy feature.

    Threshold comes from training contexts. Gains come from TRAINING outcomes.
    Do not infer target p at deployment. This is a preliminary policy prototype,
    not a claim that dynamic allocation is already supported by the GPU engine.
    """
    _validate_contexts(contexts)
    if not obs: raise ValueError("no training observations")
    threshold = float(np.median([c.draft_entropy() for c in contexts]))
    groups = [[],[]]
    for event in obs:
        b = int(contexts[event.context_id].draft_entropy() > threshold)
        groups[b].append(event)
    if not all(groups):
        raise ValueError("empty calibration bucket")
    Fs = []
    for subset in groups:
        gain = empirical_rank_gains(contexts,subset)
        f,_ = exact_prefix_dp(gain,M)
        Fs.append(f)
    return threshold, tuple(Fs)


def bucket_score(contexts: Sequence[VerificationContext], threshold, allocations):
    _validate_contexts(contexts)
    return float(np.mean([
        score(c.rank_gains(), allocations[int(c.draft_entropy()>threshold)]) for c in contexts
    ]))


def make_synthetic_contexts(n: int, K=3, V=8, seed=11):
    """Two synthetic regimes: different q entropy and p/q mismatch.

    Synthetic distributions along conditioned paths, not a trained LLM.
    """
    if n<2 or K<1 or V<2: raise ValueError("invalid dimensions")
    rng=np.random.default_rng(seed)
    out=[]
    for idx in range(n):
        easy = bool(idx%2==0)
        q = np.vstack([rng.dirichlet(np.full(V,0.20 if easy else 3.0)) for _ in range(K+1)])
        noise = np.vstack([rng.dirichlet(np.full(V,0.45 if easy else 0.25)) for _ in range(K+1)])
        p = (0.95 if easy else 0.35)*q + (0.05 if easy else 0.65)*noise
        x = np.array([rng.choice(V,p=q[i]) for i in range(K)], dtype=int)
        out.append(VerificationContext(p,q,x,"high-confidence" if easy else "low-confidence"))
    return out


def demo():
    K,V,M = 3,8,9
    train=make_synthetic_contexts(2400,K,V,seed=23)
    test=make_synthetic_contexts(1000,K,V,seed=24)
    observations=sample_observations(train,seed=25)
    analytic=average_rank_gains(train)
    empirical=empirical_rank_gains(train,observations)
    F_uniform=uniform_allocation(K,V,M)
    F_geometric=geometric_allocation(mean_weights(train),V,M)
    F_dp,_=exact_prefix_dp(empirical,M)
    threshold,Fs=fit_entropy_buckets(train,observations,M)
    testg=average_rank_gains(test)
    oracle_fixed,oracle_selected,oracle_joint=target_informed_oracles(test,F_dp)
    rows = [
        ("Uniform",F_uniform,score(testg,F_uniform)),
        ("Geometric, measured w",F_geometric,score(testg,F_geometric)),
        ("DP, empirical rank gains",F_dp,score(testg,F_dp)),
        ("Draft-entropy bucket DP",None,bucket_score(test,threshold,Fs)),
        ("Fixed F + draft ranking",None,oracle_fixed),
        ("Fixed F + future-p candidate selection",None,oracle_selected),
        ("Future-p joint allocation + selection",None,oracle_joint),
    ]
    print(f"K={K}, V={V}, M={M}; training contexts={len(train)}, held-out={len(test)}")
    print("Mean training accepted-length weights",np.round(mean_weights(train),4))
    print("Empirical / analytic max |gain difference|",round(float(np.max(abs(empirical-analytic))),5))
    print("Feature: entropy(q[0]), training median =",round(threshold,4))
    print("Bucket allocations",[f.tolist() for f in Fs])
    print("\nHeld-out expected cache-hit probability:")
    for name,F,value in rows:
        print(f"  {name:44s}  {str(F.tolist()) if F is not None else '---':24s} {value:.4%}")
    return rows


if __name__=="__main__":
    demo()
