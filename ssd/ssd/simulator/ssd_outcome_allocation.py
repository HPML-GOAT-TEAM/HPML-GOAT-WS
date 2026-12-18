"""Independent discrete SSD outcome-allocation simulator (CPU, NumPy only).

Two problems are deliberately kept distinct:
  (1) Oracle token selection: choose arbitrary outcome pairs (k,t).
  (2) Engine-constrained fan-out: F[k] buys a PREFIX of the drafter's
      candidate ranking at accepted-prefix length k.

The optimization targets cache-hit probability under a fixed, equal-cost
branch budget. It does not model GPU latency or change target/draft distributions.

Run: python ssd_outcome_allocation.py
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import csv

import numpy as np


@dataclass
class OutcomeModel:
    joint: np.ndarray  # shape [K+1,V]; pi[k,t] = P(accepted prefix k, recovery t)
    ranks: tuple[tuple[int, ...], ...]  # prefix-ranked allowable tokens by k

    def __post_init__(self):
        self.joint = np.asarray(self.joint, dtype=np.float64)
        if self.joint.ndim != 2:
            raise ValueError("joint must have shape [K+1,V]")
        if not np.all(np.isfinite(self.joint)) or np.any(self.joint < 0):
            raise ValueError("joint must be finite and nonnegative")
        if not np.isclose(self.joint.sum(), 1.0, atol=1e-10):
            raise ValueError(f"joint probabilities must sum to 1; got {self.joint.sum()}")
        if len(self.ranks) != self.joint.shape[0]:
            raise ValueError("ranks must provide one ordering for each prefix length")
        V = self.joint.shape[1]
        for rank in self.ranks:
            if len(rank) != len(set(rank)) or any(t < 0 or t >= V for t in rank):
                raise ValueError("each rank must contain distinct valid token IDs")

    @property
    def K(self) -> int:
        return self.joint.shape[0] - 1

    @property
    def V(self) -> int:
        return self.joint.shape[1]

    @property
    def weights(self) -> np.ndarray:
        return self.joint.sum(axis=1)

    @property
    def capacities(self) -> np.ndarray:
        return np.asarray([len(rank) for rank in self.ranks], dtype=int)

    def marginal_gain(self, k: int, j: int) -> float:
        """Zero-indexed j-th candidate gain in draft ranking at accepted prefix k."""
        return float(self.joint[k, self.ranks[k][j]])


def coverage(model: OutcomeModel, counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=int)
    if counts.shape != (model.K + 1,) or np.any(counts < 0) or np.any(counts > model.capacities):
        raise ValueError("invalid allocation")
    return float(sum(model.joint[k, list(rank[:int(counts[k])])].sum()
                     for k, rank in enumerate(model.ranks)))


def uniform(model: OutcomeModel, M: int) -> np.ndarray:
    """Round-robin equal branch allocation, respecting candidate capacities."""
    _check_budget(model, M)
    f = np.zeros(model.K + 1, dtype=int)
    for _ in range(M):
        k = min((k for k in range(model.K + 1) if f[k] < model.capacities[k]),
                key=lambda k: (f[k], k))
        f[k] += 1
    return f


def geometric(model: OutcomeModel, M: int, exponent: float = 0.5) -> np.ndarray:
    """Largest-remainder apportionment of weights**exponent, with caps.

    Under the paper's idealized power-law miss model, exponent=1/(1+r).
    This is a heuristic in the exact finite-token model, not an exact optimum.
    """
    _check_budget(model, M)
    f = np.zeros(model.K + 1, dtype=int)
    if M == 0:
        return f
    weights = model.weights ** exponent
    if weights.sum() == 0:
        return uniform(model, M)
    ideal = M * weights / weights.sum()
    f = np.minimum(np.floor(ideal).astype(int), model.capacities)
    while f.sum() < M:
        eligible = np.where(f < model.capacities)[0]
        k = int(max(eligible, key=lambda k: (ideal[k] - f[k], -k)))
        f[k] += 1
    return f


def exact_dp(model: OutcomeModel, M: int) -> tuple[np.ndarray, float]:
    """Optimal prefix-constrained allocation with EXACTLY M branches.

    D[k,m] = max_{f<=m} D[k-1,m-f] + G_k(f),
    G_k(f) = sum_{j=0}^{f-1} pi[k, ranks[k][j]].
    """
    _check_budget(model, M)
    N = model.K + 1
    dp = np.full((N + 1, M + 1), -np.inf, dtype=np.float64)
    back = np.full((N + 1, M + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    for k in range(N):
        gains = np.r_[0.0, np.cumsum(model.joint[k, list(model.ranks[k])])]
        for m in range(M + 1):
            for f in range(min(len(model.ranks[k]), m) + 1):
                score = dp[k, m - f] + gains[f]
                if score > dp[k + 1, m] + 1e-14:
                    dp[k + 1, m] = score
                    back[k + 1, m] = f
    if back[N, M] < 0:
        raise ValueError("no feasible allocation")
    f = np.zeros(N, dtype=int)
    remaining = M
    for k in range(N, 0, -1):
        f[k - 1] = back[k, remaining]
        remaining -= f[k - 1]
    assert remaining == 0
    assert np.isclose(coverage(model, f), dp[N, M])
    return f, float(dp[N, M])


def oracle(model: OutcomeModel, M: int) -> tuple[list[tuple[int, int]], float]:
    """Unconstrained upper bound: pick any M (k,t) outcomes, not just rank prefixes."""
    _check_budget(model, M)
    pairs = [(float(model.joint[k, t]), k, t)
             for k in range(model.K + 1) for t in range(model.V)]
    pairs.sort(key=lambda v: (-v[0], v[1], v[2]))
    selected = [(k, t) for _, k, t in pairs[:M]]
    return selected, float(sum(model.joint[k, t] for k, t in selected))


def exhaustive(model: OutcomeModel, M: int) -> tuple[np.ndarray, float]:
    """Slow reference enumerator for tiny models; use only in tests."""
    _check_budget(model, M)
    best, val = None, -1.0
    for fs in product(*(range(c + 1) for c in model.capacities)):
        if sum(fs) == M:
            score = coverage(model, np.asarray(fs))
            if score > val + 1e-14:
                best, val = np.asarray(fs, dtype=int), score
    assert best is not None
    return best, val


def monte_carlo(model: OutcomeModel, counts: np.ndarray, n: int = 200_000, seed: int = 0) -> tuple[float, float]:
    """Sample true verification outcomes from joint distribution and count cache hits."""
    mask = np.zeros(model.joint.shape, dtype=bool)
    for k, rank in enumerate(model.ranks):
        mask[k, list(rank[:int(counts[k])])] = True
    rng = np.random.default_rng(seed)
    outcomes = rng.choice(model.joint.size, size=n, p=model.joint.ravel())
    hits = mask.ravel()[outcomes]
    rate = float(hits.mean())
    stderr = float(np.sqrt(rate * (1 - rate) / n))
    return rate, stderr


def _check_budget(model: OutcomeModel, M: int) -> None:
    if not isinstance(M, (int, np.integer)) or not 0 <= M <= int(model.capacities.sum()):
        raise ValueError(f"M must be integer in [0,{model.capacities.sum()}]")


def theorem19_inspired_example() -> OutcomeModel:
    """Constructed toy, not a claimed exact model from the paper.

    K=2, V=4. At k=0 the recovery distribution resembles Theorem 19's
    residual (0,0,1/2,1/2). The draft ranking excludes token 0 and puts a
    zero-residual candidate first, making prefix-constrained gains nonmonotone.
    """
    w = np.array([0.60, 0.25, 0.15])
    conditional = np.array([[0, 0, .5, .5],
                            [.75, .15, .05, .05],
                            [.3, .3, .2, .2]])
    rankings = ((1, 2, 3), (0, 1, 2), (0, 1, 2, 3))
    return OutcomeModel(w[:, None] * conditional, rankings)



def synthetic_model(K: int = 7, V: int = 32, accept_rate: float = 0.72,
                    seed: int = 19) -> OutcomeModel:
    """Synthetic larger table; not an inferred distribution from an LLM.

    Illustrative geometric weights with random conditionals and imperfect
    candidate rankings. For k<K, the proposed token is excluded from recovery
    candidates and conditional rejection residuals.
    """
    if not (0 < accept_rate < 1) or K < 1 or V < 2:
        raise ValueError("invalid K, V, or accept_rate")
    rng = np.random.default_rng(seed)
    w = np.r_[(1 - accept_rate) * accept_rate ** np.arange(K),
              accept_rate ** K]
    conditional = np.empty((K + 1, V), dtype=np.float64)
    rankings = []
    for k in range(K + 1):
        r = rng.dirichlet(np.full(V, 0.4))
        q_rank_signal = 0.65 * r + 0.35 * rng.dirichlet(np.full(V, 0.8))
        order = np.argsort(-q_rank_signal, kind="stable")
        if k < K:
            # For the toy fixed-path rejection interpretation, exclude the
            # proposed token from both the possible recovery and cache list.
            proposed = int(order[0])
            r[proposed] = 0.0
            r /= r.sum()
            order = order[1:]
        conditional[k] = r
        rankings.append(tuple(int(t) for t in order))
    return OutcomeModel(w[:, None] * conditional, tuple(rankings))


def compare_policies(model: OutcomeModel, M: int):
    exact_f, exact_hit = exact_dp(model, M)
    opairs, oracle_hit = oracle(model, M)
    table = {
        'uniform': (uniform(model, M), None),
        'geometric_r1': (geometric(model, M, exponent=0.5), None),
        'exact_constrained_dp': (exact_f, exact_hit),
    }
    rows = []
    for name, (f, h) in table.items():
        rows.append((name, f.tolist(), coverage(model, f) if h is None else h))
    rows.append(('oracle_unconstrained', [sum(k2 == k for k2, _ in opairs)
                                          for k in range(model.K+1)], oracle_hit))
    return rows


def main():
    model = theorem19_inspired_example()
    print(f"Constructed toy: K={model.K}, V={model.V}, M=3; w={model.weights.tolist()}")
    print("Draft-ranked permissible recovery token IDs:", model.ranks)
    for k, rank in enumerate(model.ranks):
        print(f"k={k} marginal gains in draft ranking:",
              [round(model.marginal_gain(k, j), 4) for j in range(len(rank))])
    print("\nAllocation comparison (hit probabilities):")
    for name, f, h in compare_policies(model, 3):
        print(f"  {name:23s} F={f!s:14s} hit={h:.4f}")
    exact_f, expected = exact_dp(model, 3)
    brute_f, brute_hit = exhaustive(model, 3)
    empirical, stderr = monte_carlo(model, exact_f)
    print(f"\nValidation: DP={expected:.4f}, exhaustive={brute_hit:.4f}; "
          f"MC={empirical:.4f} +/- {1.96*stderr:.4f} (95% normal CI)")
    assert np.isclose(expected, brute_hit)
    
    out = Path(__file__).parent / 'ssd_outcome_allocation_sweep.csv'
    with out.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['budget', 'uniform', 'geometric_r1', 'exact_constrained_dp', 'oracle_unconstrained'])
        for M in range(int(model.capacities.sum()) + 1):
            vals = {name: h for name, _, h in compare_policies(model, M)}
            writer.writerow([M, *(f'{vals[k]:.8f}' for k in
                               ['uniform', 'geometric_r1', 'exact_constrained_dp', 'oracle_unconstrained'])])
    print(f"Saved sweep to {out}")


if __name__ == '__main__':
    main()
