"""End-to-end smoke test of both drivers on synthetic traces (no GPU)."""
import json
import sys

import numpy as np

from lowres import run_fanout, run_model


def test_drivers_run(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    N, T = 64, 128
    ranks = np.where(rng.random((N, T)) < 0.75, 0, rng.geometric(0.35, (N, T))).astype(np.int32)
    topp = np.sort(rng.dirichlet(np.ones(64) * 0.3, (N, T))[..., :32], -1)[..., ::-1].astype(np.float16)
    ds = np.array(["humaneval", "alpaca", "gsm", "ultrafeedback"] * (N // 4))
    np.savez(tmp_path / "t.npz", ranks=ranks, topp=topp, dataset=ds, prompt_len=np.ones(N))
    out = tmp_path / "res"
    monkeypatch.setattr(sys, "argv", ["x", "--traces", str(tmp_path / "t.npz"), "--pair", "llama", "--out", str(out)])
    run_model.main()
    monkeypatch.setattr(sys, "argv", ["x", "--traces", str(tmp_path / "t.npz"), "--model", str(out / "model.json"),
                                      "--out", str(out), "--budgets", "8,24"])
    run_fanout.main()
    f = json.load(open(out / "fanout.json"))
    assert set(f["curves"]["24"]) == {"uniform", "geometric", "empirical", "adaptive"}
    assert sum(f["recommended"]["24"]["flh"]) == 24
    for png in ["f1_pred_vs_paper.png", "f2_assumptions.png", "f3_hit_vs_budget.png", "f4_heatmap_H100-SXM.png"]:
        assert (out / png).exists()
