"""Latency model for AR / SD / SSD at batch size 1, calibrated on the paper's H100 numbers (CPU).

Times are seconds per round. With t_ar = 1 / (AR tok/s):
  verify(K)     = t_ar * (1 + s_v * K)                 target pass over K+1 tokens
  SD round      = K * t_d + verify(K)
  SSD hit round = max(verify(K), t_p)                  draft builds the next cache during verify
  SSD miss      = verify(K) + K * t_d                  just-in-time draft (the repo's default backup)
  t_p           = K * t_d * (1 + g * (B - 1))          g = 0: the whole tree costs one step per depth
That is Theorem 7 of the paper, with the draft's cost per step t_d and the verify slope s_v as the
two free parameters, fitted jointly to the paper's SD and SSD throughputs (8 numbers per model pair).
g is not identifiable from published numbers; it is a sensitivity knob.

Other GPUs: each time scales as beta * BW_ref / BW + (1 - beta), with beta the memory-bound share.
beta is bracketed from below by the roofline (weight bytes / bandwidth over measured time) and above by 1.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

BW = {  # HBM bandwidth, bytes/s (vendor peak)
    "H100-SXM": 3.35e12,
    "A100-80G-SXM": 2.039e12,
    "A100-80G-PCIe": 1.935e12,  # Azure NC A100 v4 (PCIe, check the interconnect for TP=4)
    "A100-40G": 1.555e12,       # Colab A100
    "L4": 0.30e12,
}

# Paper Table B.3 (H100, TP=4, batch 1, greedy). The repo README runs SD with K=6 and SSD with K=7, F=3.
PAPER = {
    "llama": {"ar": 54.7, "target_params": 70.6e9, "draft_params": 1.24e9, "tp": 4,
              "sd": {"humaneval": 176, "ultrafeedback": 138, "alpaca": 145, "gsm": 188},
              "ssd": {"humaneval": 283, "ultrafeedback": 215, "alpaca": 224, "gsm": 301}},
    "qwen": {"ar": 88.8, "target_params": 32.8e9, "draft_params": 0.6e9, "tp": 4,
             "sd": {"humaneval": 146, "ultrafeedback": 122, "alpaca": 127, "gsm": 152},
             "ssd": {"humaneval": 222, "ultrafeedback": 174, "alpaca": 185, "gsm": 234}},
}
SD_K, SSD_K, SSD_F = 6, 7, 3


@dataclass
class Params:
    t_ar: float
    s_v: float
    t_d: float
    g: float = 0.0
    eps: float = 0.0  # extra draft time per round (e.g. adaptive fan-out allocation), seconds

    def verify(self, K):
        return self.t_ar * (1 + self.s_v * K)

    def sd(self, E, K):
        return E / (K * self.t_d + self.verify(K))

    def ssd(self, E, p_hit, K, B):
        t_p = K * self.t_d * (1 + self.g * (B - 1)) + self.eps
        hit = max(self.verify(K), t_p)
        miss = self.verify(K) + K * self.t_d
        return E / (p_hit * hit + (1 - p_hit) * miss)

    def scaled(self, beta_t, beta_d, ratio):
        """Same model on a GPU with bandwidth BW_ref / ratio."""
        f = lambda b: b * ratio + (1 - b)
        return Params(self.t_ar * f(beta_t), self.s_v, self.t_d * f(beta_d), self.g, self.eps)


def fit(pair: str, stats: dict, datasets=None, g: float = 0.0) -> tuple[Params, dict]:
    """stats[ds] = {"E_sd", "E_ssd", "p_hit"} from the simulator at the paper's settings."""
    P = PAPER[pair]
    ds = datasets or list(P["sd"])
    t_ar = 1 / P["ar"]

    def resid(x):
        m = Params(t_ar, x[0], x[1], g)
        return [m.sd(stats[d]["E_sd"], SD_K) / P["sd"][d] - 1 for d in ds] + \
               [m.ssd(stats[d]["E_ssd"], stats[d]["p_hit"], SSD_K, SSD_F * (SSD_K + 1)) / P["ssd"][d] - 1 for d in ds]

    sol = least_squares(resid, x0=[0.05, 0.1 * t_ar], bounds=([0, 0], [2, t_ar]))
    return Params(t_ar, sol.x[0], sol.x[1], g), {"rel_resid": dict(zip([f"sd/{d}" for d in ds] + [f"ssd/{d}" for d in ds],
                                                                   np.round(sol.fun, 4).tolist()))}


def beta_floor(pair: str, p: Params, ref: str = "H100-SXM") -> tuple[float, float]:
    """Roofline lower bound on the memory-bound share of the target step and the draft step."""
    P = PAPER[pair]
    t_mem = 2 * P["target_params"] / P["tp"] / BW[ref]
    d_mem = 2 * P["draft_params"] / BW[ref]
    return min(1.0, t_mem / p.t_ar), min(1.0, d_mem / p.t_d)
