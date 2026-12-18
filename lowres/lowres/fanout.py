"""Fan-out allocation for the SSD cache (plan Part B), scored on replayed rounds (CPU).

Budget B = sum_k F_k (the engine's MQ_LEN). Strategies:
  uniform    F_k = B/(K+1)                                    (repo default: F=3 everywhere)
  geometric  Theorem 12 of the paper, from a fitted acceptance a and power-law exponent r
  empirical  exact optimum of the replayed hit count (DP), fitted on one half of the prompts
  adaptive   per round, from the draft's own confidence on the speculation being verified
"""
import numpy as np

from lowres.sim import Rounds, hits


def hit_counts(R: Rounds, fmax: int) -> np.ndarray:
    """C[k, F] = rounds that accepted k and whose bonus hits with fan-out F at position k (F = 0..fmax)."""
    C = np.zeros((R.K + 1, fmax + 1), np.int64)
    ok = R.r >= 0
    for k in range(R.K + 1):
        r = R.r[ok & (R.k == k)]
        if k < R.K:  # hit iff 1 <= r <= F
            h = np.bincount(np.clip(r, 0, fmax + 1), minlength=fmax + 2)
            C[k] = np.concatenate([[0], np.cumsum(h[1:fmax + 1])])
        else:        # hit iff r < F
            h = np.bincount(np.clip(r, 0, fmax), minlength=fmax + 1)
            C[k] = np.concatenate([[0], np.cumsum(h[:fmax])])
    return C


def dp_alloc(C: np.ndarray, B: int, fmin: int = 1) -> list[int]:
    """Maximise sum_k C[k, F_k] subject to sum_k F_k = B, fmin <= F_k <= fmax. Exact, no concavity needed."""
    K1, fmax = C.shape[0], C.shape[1] - 1
    assert fmin * K1 <= B <= fmax * K1, (B, fmin, fmax, K1)
    NEG = -1
    best = np.full((K1 + 1, B + 1), NEG, np.int64)
    choice = np.zeros((K1 + 1, B + 1), np.int64)
    best[0, 0] = 0
    for k in range(K1):
        for b in range(B + 1):
            if best[k, b] < 0:
                continue
            for f in range(fmin, min(fmax, B - b) + 1):
                v = best[k, b] + C[k, f]
                if v > best[k + 1, b + f]:
                    best[k + 1, b + f], choice[k + 1, b + f] = v, f
    F, b = [], B
    for k in range(K1, 0, -1):
        F.append(int(choice[k, b])); b -= choice[k, b]
    return F[::-1]


def uniform(K: int, B: int) -> list[int]:
    q, rem = divmod(B, K + 1)
    return [q + (k < rem) for k in range(K + 1)]


def _round_to_budget(x: np.ndarray, B: int, fmin: int) -> list[int]:
    """Scale x to sum B and round with largest remainders, keeping every entry >= fmin."""
    lo, hi = 0.0, float(B)
    for _ in range(100):  # bisect the scale so that sum(max(fmin, c*x)) == B
        c = (lo + hi) / 2
        lo, hi = (c, hi) if np.maximum(fmin, c * x).sum() < B else (lo, c)
    y = np.maximum(fmin, hi * x)
    F = np.floor(y).astype(int)
    for i in np.argsort(-(y - F))[:B - F.sum()]:
        F[i] += 1
    return F.tolist()


def geometric(a: float, r: float, K: int, B: int, fmin: int = 1) -> list[int]:
    """Theorem 12: F_k = F0 a^{k/(1+r)} for k < K, F_K = F0 a^{K/(1+r)} (1-a)^{-1/(1+r)}."""
    g = a ** (np.arange(K + 1) / (1 + r))
    g[K] *= (1 - a) ** (-1 / (1 + r))
    return _round_to_budget(g, B, fmin)


def fit_a(R: Rounds) -> float:
    """Per-proposal acceptance: accepted / proposals the target judged (k, plus the rejected one if k < K)."""
    ok = R.r >= 0
    judged = R.k[ok] + (R.k[ok] < R.K)
    return float(R.k[ok].sum() / judged.sum())


def miss_curve(R: Rounds, fmax: int = 16) -> np.ndarray:
    """1 - p_hit(F) for a uniform fan-out F = 1..fmax (paper Fig. 3)."""
    ok = R.r >= 0
    return np.array([1 - hits(R, [F] * (R.K + 1))[ok].mean() for F in range(1, fmax + 1)])


def fit_r(miss: np.ndarray) -> tuple[float, float, float]:
    """Power law 1 - p_hit(F) = c F^-r, least squares in log-log. Returns (r, c, R^2).

    Def. 11 fixes c = 1; we free it because at k = K a fan-out of 1 already hits whenever the
    draft's top choice is right (rank 0), so miss(1) is far below 1 there.
    """
    x, y = np.log(np.arange(1, len(miss) + 1)), np.log(np.maximum(miss, 1e-9))
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (slope * x + icpt)
    return -float(slope), float(np.exp(icpt)), float(1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum())


def acceptance_by_position(R: Rounds) -> np.ndarray:
    """P(accept proposal j | proposals 0..j-1 accepted), j = 0..K-1. Theorem 12 assumes this is flat."""
    ok = R.r >= 0
    k = R.k[ok]
    return np.array([(k > j).sum() / max((k >= j).sum(), 1) for j in range(R.K)])


def miss_by_k(C: np.ndarray, R: Rounds) -> np.ndarray:
    """miss_k(F) = 1 - P(hit | k accepted, F), shape [K+1, fmax+1]."""
    n = np.array([((R.r >= 0) & (R.k == k)).sum() for k in range(R.K + 1)])
    return 1 - C / np.maximum(n, 1)[:, None]


def adaptive_alloc(P: np.ndarray, B: int, fmin: int = 1) -> np.ndarray:
    """Per round, spend B slots where the draft's own probabilities say the bonus is likeliest.

    P: [R, K+1, fmax+1] the draft's sorted top probabilities at the K+1 positions. With c_j = P[:, j, 0]:
    P(k accepted) ~= prod_{j<k} c_j * (1 - c_k) (k = K: prod c_j). Given k, the bonus is the draft's
    i-th choice with probability ~ p_i / (1 - p_1) for i >= 2 (k < K: the top choice was rejected)
    or p_i (k = K). The expected hit count is concave in each F_k (sorted probabilities), so taking
    the B largest marginal gains is optimal. Returns F [R, K+1], each row summing to B.
    """
    K, fmax = P.shape[1] - 1, P.shape[2] - 1
    c = P[:, :, 0]
    reach = np.cumprod(np.concatenate([np.ones((len(c), 1)), c[:, :K]], 1), 1)  # prod_{j<k} c_j
    w = reach * np.concatenate([1 - c[:, :K], np.ones((len(c), 1))], 1)          # P(k accepted)
    marg = np.empty((len(c), K + 1, fmax))
    marg[:, :K] = P[:, :K, 1:fmax + 1] / np.maximum(1 - c[:, :K, None], 1e-6)   # slot f -> draft choice f+1
    marg[:, K] = P[:, K, :fmax]
    marg *= w[:, :, None]
    marg[:, :, :fmin] = np.inf                                     # the first fmin slots are mandatory
    flat = marg.reshape(len(c), -1)
    top = np.argpartition(-flat, B - 1, axis=1)[:, :B]
    F = np.zeros((len(c), K + 1), int)
    np.add.at(F, (np.repeat(np.arange(len(c)), B), (top // fmax).ravel()), 1)
    return F


def adaptive_hits(R: Rounds, topp: np.ndarray, B: int, fmin: int = 1) -> np.ndarray:
    """Hits of `adaptive_alloc` on replayed rounds; the realised hit uses the true rank."""
    K, T = R.K, topp.shape[1]
    pos = np.minimum(R.t[:, None] + np.arange(K + 1), T - 1)
    P = topp[R.seq[:, None], pos].astype(np.float64)               # [R, K+1, 32]
    P[R.t[:, None] + np.arange(K + 1) >= T] = 0                    # past the end: no mass
    F = adaptive_alloc(P, B, fmin)
    Fk = F[np.arange(len(F)), R.k]
    h = np.where(R.k < K, (R.r >= 1) & (R.r <= Fk), R.r < Fk)
    return h & (R.r >= 0)


def calibration(ranks: np.ndarray, topp: np.ndarray, bins: int = 10) -> list[dict]:
    """Is the draft's top-1 probability a calibrated acceptance probability? (needed by `adaptive`)"""
    c, acc = topp[..., 0].astype(np.float64).ravel(), (ranks == 0).ravel()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(c, edges) - 1, 0, bins - 1)
    return [{"conf": float(c[idx == b].mean()), "acc": float(acc[idx == b].mean()), "n": int((idx == b).sum())}
            for b in range(bins) if (idx == b).any()]
