"""Tests for independent SSD outcome-allocation simulator.

Run: python -m pytest -q test_ssd_outcome_allocation.py
"""
import numpy as np
import pytest

from ssd_outcome_allocation import (
    OutcomeModel, theorem19_inspired_example, exact_dp, exhaustive,
    uniform, geometric, coverage, oracle, monte_carlo, synthetic_model,
)


def test_toy_exact_values():
    model = theorem19_inspired_example()
    assert np.isclose(model.joint.sum(), 1.0)
    f, hit = exact_dp(model, 3)
    assert f.tolist() == [3, 0, 0]
    assert np.isclose(hit, .6)
    assert np.isclose(coverage(model, uniform(model, 3)), .2325)
    assert np.isclose(oracle(model, 3)[1], .7875)
    assert np.isclose(hit, exhaustive(model, 3)[1])


def test_greedy_marginals_are_not_monotone_in_draft_rank():
    model = theorem19_inspired_example()
    gains = [model.marginal_gain(0,j) for j in range(3)]
    assert np.allclose(gains, [0, .3, .3])
    # Taking the second or third gain requires buying earlier slots.
    assert np.isclose(coverage(model, [1,0,0]), 0)
    assert np.isclose(coverage(model, [2,0,0]), .3)


@pytest.mark.parametrize('seed', [0, 1, 42, 123])
def test_exact_dp_matches_exhaustive_for_random_models(seed):
    rng = np.random.default_rng(seed)
    for _ in range(12):
        joint = rng.dirichlet(np.ones(3*4)).reshape(3,4)
        ranks = tuple(tuple(int(v) for v in rng.permutation(4)) for _ in range(3))
        model = OutcomeModel(joint, ranks)
        for M in range(0, 7):
            f, h = exact_dp(model, M)
            _, brute_h = exhaustive(model, M)
            assert f.sum() == M
            assert np.isclose(h, brute_h)
            assert h + 1e-12 >= coverage(model, uniform(model, M))
            assert h + 1e-12 >= coverage(model, geometric(model, M))
            assert oracle(model, M)[1] + 1e-12 >= h


def test_monte_carlo_hits_converge():
    model = theorem19_inspired_example()
    f, p = exact_dp(model, 3)
    observed, stderr = monte_carlo(model, f, n=100_000, seed=7)
    assert abs(observed - p) < 5 * stderr


def test_invalid_distributions_and_budgets():
    with pytest.raises(ValueError):
        OutcomeModel(np.ones((2,4)), ((0,1), (0,1)))
    model = theorem19_inspired_example()
    with pytest.raises(ValueError):
        exact_dp(model, -1)
    with pytest.raises(ValueError):
        coverage(model, [4,0,0])


def test_synthetic_model_zero_residual_for_proposed_tokens():
    model = synthetic_model()
    assert model.K == 7 and model.V == 32
    assert np.isclose(model.joint.sum(), 1)
    assert all(len(r) == model.V - 1 for r in model.ranks[:-1])
    assert len(model.ranks[-1]) == model.V
    _, dp = exact_dp(model, 24)
    assert dp <= oracle(model, 24)[1] + 1e-12
