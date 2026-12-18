from lowres import latency as L


def test_fit_recovers_known_parameters():
    truth = L.Params(1 / L.PAPER["llama"]["ar"], s_v=0.08, t_d=0.003)
    stats = {d: {"E_sd": 3.0 + i * 0.4, "E_ssd": 3.2 + i * 0.4, "p_hit": 0.55 + 0.08 * i}
             for i, d in enumerate(L.PAPER["llama"]["sd"])}
    # Overwrite the paper numbers with ones the true model produces, then fit.
    saved = {m: dict(L.PAPER["llama"][m]) for m in ("sd", "ssd")}
    try:
        for d, s in stats.items():
            L.PAPER["llama"]["sd"][d] = truth.sd(s["E_sd"], L.SD_K)
            L.PAPER["llama"]["ssd"][d] = truth.ssd(s["E_ssd"], s["p_hit"], L.SSD_K, L.SSD_F * (L.SSD_K + 1))
        p, info = L.fit("llama", stats)
    finally:
        for m in saved:
            L.PAPER["llama"][m] = saved[m]
    assert abs(p.s_v - 0.08) < 1e-4 and abs(p.t_d - 0.003) < 1e-6
    assert max(abs(v) for v in info["rel_resid"].values()) < 1e-6


def test_hiding_draft_makes_ssd_faster_than_sd_at_same_E():
    p = L.Params(0.018, 0.05, 0.003)
    assert p.ssd(4.0, 1.0, 6, 21) > p.sd(4.0, 6)  # all hits: draft fully hidden
    assert abs(p.ssd(4.0, 0.0, 6, 21) - p.sd(4.0, 6)) < 1e-9  # all misses with JIT = SD


def test_slower_gpu_is_slower():
    p = L.Params(0.018, 0.05, 0.003)
    q = p.scaled(0.8, 0.3, L.BW["H100-SXM"] / L.BW["A100-80G-PCIe"])
    assert q.t_ar > p.t_ar and q.t_d > p.t_d
