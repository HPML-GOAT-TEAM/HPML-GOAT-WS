import numpy as np
import torch

from lowres import fanout as FO
from lowres import adaptive_torch as AT


def _sorted_probs(rng, n, K, m):
    x = rng.dirichlet(np.full(64, 0.3), size=(n, K + 1))
    return -np.sort(-x, axis=-1)[:, :, :m]


def test_torch_allocation_matches_numpy():
    rng = np.random.default_rng(0)
    P = _sorted_probs(rng, 200, 7, 31)
    for budget, fmin in [(8, 1), (32, 1), (40, 2)]:
        want = FO.adaptive_alloc(P, budget, fmin)
        got = AT.adaptive_counts(torch.tensor(P), budget, fmin).numpy()
        assert (got == want).all() and (got.sum(1) == budget).all()


def test_fork_adaptive_is_engine_shaped():
    torch.manual_seed(0)
    B, K, V, budget = 3, 7, 500, 32
    logits = torch.randn(B, K + 1, V)
    returned = torch.cat([torch.zeros(B, 1, dtype=torch.long), logits[:, :-1].argmax(-1)], 1)  # greedy
    toks, pos = AT.fork_adaptive(logits, returned, budget)
    assert toks.shape == (B, budget) and pos.shape == (B * budget,)
    counts = torch.stack([torch.bincount(p, minlength=K + 1) for p in pos.view(B, budget)])
    order = (-logits).argsort(-1)
    for b in range(B):
        row = toks[b].tolist()
        for k in range(K + 1):
            n = int(counts[b, k])
            got, row = row[:n], row[n:]
            want = [t for t in order[b, k].tolist() if k == K or t != returned[b, k + 1]][:n]
            assert got == want  # top-n excluding the returned (accepted) token, as the engine forks


def test_fork_fixed_matches_adaptive_layout_when_counts_equal():
    torch.manual_seed(1)
    B, K, V = 2, 7, 300
    logits = torch.randn(B, K + 1, V)
    returned = torch.cat([torch.zeros(B, 1, dtype=torch.long), logits[:, :-1].argmax(-1)], 1)
    F = [3] * (K + 1)
    toks, pos = AT.fork_fixed(logits, returned, F)
    t2, p2, _ = AT._masked_fork(logits, returned, torch.tensor([F] * B), 30)
    assert torch.equal(toks, t2) and torch.equal(pos, p2)


def test_fast_paths_match_engine_paths_under_greedy():
    torch.manual_seed(2)
    B, K, V = 4, 7, 400
    logits = torch.randn(B, K + 1, V)
    returned = torch.cat([torch.zeros(B, 1, dtype=torch.long), logits[:, :-1].argmax(-1)], 1)
    for a, b in zip(AT.fork_adaptive(logits, returned, 32), AT.fork_adaptive_fast(logits, 32)):
        assert torch.equal(a, b)
    F = [6, 5, 4, 4, 3, 3, 3, 4]
    for a, b in zip(AT.fork_fixed(logits, returned, F), AT.fork_fixed_fast(logits, F)):
        assert torch.equal(a, b)
