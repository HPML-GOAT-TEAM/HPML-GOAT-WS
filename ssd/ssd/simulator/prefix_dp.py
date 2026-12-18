"""Shared exact-budget optimizer for capacity-limited ranked prefixes."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def exact_budget_prefix_dp(
    gains: np.ndarray,
    capacities: Sequence[int],
    budget: int,
) -> tuple[np.ndarray, float]:
    """Maximize prefix gains using exactly ``budget`` slots.

    Ties intentionally retain the first allocation encountered: rows are visited
    in order and each row's allocation is considered from zero upward. The
    Exact equality retains the first allocation encountered.
    """
    gains = np.asarray(gains, dtype=np.float64)
    capacities = np.asarray(capacities)
    if gains.ndim != 2 or gains.shape[0] == 0:
        raise ValueError("gains must be a nonempty matrix")
    if not np.isfinite(gains).all() or np.any(gains < 0):
        raise ValueError("gains must be finite and nonnegative")
    if capacities.shape != (gains.shape[0],) or not np.issubdtype(capacities.dtype, np.integer):
        raise ValueError("capacities must contain one integer per gain row")
    capacities = capacities.astype(int, copy=False)
    if np.any(capacities < 0) or np.any(capacities > gains.shape[1]):
        raise ValueError("capacities exceed the gain matrix")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, (bool, np.bool_)):
        raise ValueError("budget must be an integer")
    if not 0 <= budget <= int(capacities.sum()):
        raise ValueError("budget is infeasible")

    n = gains.shape[0]
    dp = np.full((n + 1, budget + 1), -np.inf, dtype=np.float64)
    back = np.full((n + 1, budget + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    for k in range(n):
        cumulative = np.r_[0.0, np.cumsum(gains[k, :capacities[k]])]
        for m in range(budget + 1):
            for f in range(min(capacities[k], m) + 1):
                candidate = dp[k, m - f] + cumulative[f]
                if candidate > dp[k + 1, m]:
                    dp[k + 1, m] = candidate
                    back[k + 1, m] = f

    if back[n, budget] < 0:
        raise ValueError("no feasible exact-budget allocation")
    allocation = np.zeros(n, dtype=int)
    remaining = budget
    for k in range(n, 0, -1):
        allocation[k - 1] = back[k, remaining]
        remaining -= allocation[k - 1]
    if remaining != 0:
        raise RuntimeError("invalid DP backtracking state")
    return allocation, float(dp[n, budget])
