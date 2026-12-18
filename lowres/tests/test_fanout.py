import itertools

import numpy as np

from lowres import fanout as FO
from lowres.sim import hits, rounds


def synth(seed=0, N=40, T=200):
    rng = np.random.default_rng(seed)
    return np.where(rng.random((N, T)) < 0.75, 0, rng.geometric(0.35, (N, T)))


def test_hit_counts_match_hits():
    R = rounds(synth(), 4)
    C = FO.hit_counts(R, 10)
    for F in ([1, 2, 3, 4, 5], [10, 0, 3, 1, 7]):
        h = hits(R, F)
        assert sum(C[k, F[k]] for k in range(5)) == h.sum()


def test_dp_is_exact_against_brute_force():
    R = rounds(synth(1), 3)
    C = FO.hit_counts(R, 6)
    for B in (4, 7, 11):
        F = FO.dp_alloc(C, B, fmin=1)
        brute = max(sum(C[k, f[k]] for k in range(4))
                    for f in itertools.product(range(1, 7), repeat=4) if sum(f) == B)
        assert sum(F) == B and sum(C[k, F[k]] for k in range(4)) == brute


def test_geometric_and_uniform_spend_the_budget():
    for B in (8, 24, 31):
        g = FO.geometric(0.7, 0.8, 7, B, fmin=1)
        assert sum(g) == B and min(g) >= 1 and g[0] >= g[6]  # decays over k < K
        assert sum(FO.uniform(7, B)) == B


def test_fit_r_recovers_power_law():
    F = np.arange(1, 17)
    r, c, r2 = FO.fit_r(0.1 * F ** -0.6)  # k = K shape: miss(1) well below 1
    assert abs(r - 0.6) < 1e-9 and abs(c - 0.1) < 1e-9 and r2 > 0.999


def test_adaptive_beats_uniform_when_draft_is_calibrated():
    # Ranks drawn from the draft's own (heterogeneous) distributions: the setting adaptive assumes.
    rng = np.random.default_rng(2)
    N, T = 60, 300
    sharp = rng.random((N, T, 1)) * 4 + 0.05
    p = np.sort(rng.dirichlet(np.ones(32), (N, T)) ** sharp, -1)[..., ::-1]
    p /= p.sum(-1, keepdims=True)
    ranks = (rng.random((N, T, 1)) > np.cumsum(p, -1)).sum(-1)
    R = rounds(ranks, 5)
    B = 12
    h = FO.adaptive_hits(R, p.astype(np.float16), B, fmin=1)
    assert h.shape == R.k.shape and h.dtype == bool
    assert h.mean() > hits(R, FO.uniform(5, B)).mean()
