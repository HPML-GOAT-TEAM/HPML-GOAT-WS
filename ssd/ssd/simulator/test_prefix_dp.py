import numpy as np
import pytest

from prefix_dp import exact_budget_prefix_dp


def test_capacity_aware_exact_budget_and_historical_tie_order():
    gains=np.zeros((3,4))
    allocation,value=exact_budget_prefix_dp(gains,[1,3,2],4)
    assert allocation.tolist()==[1,3,0]
    assert value==0


def test_capacity_aware_core_rejects_infeasible_budget():
    with pytest.raises(ValueError,match='infeasible'):
        exact_budget_prefix_dp(np.ones((2,3)),[1,1],3)


def test_tiny_positive_gain_is_not_treated_as_a_tie():
    allocation, value = exact_budget_prefix_dp(
        np.array([[0.0], [5e-15]]), [1, 1], 1)
    assert allocation.tolist() == [0, 1]
    assert value == 5e-15
