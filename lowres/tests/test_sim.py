import numpy as np

from lowres.sim import hits, hits_stateful, rounds, summarize


def test_rounds_by_hand():
    # K=3. t=0: ranks 0,0,2 -> k=2, bonus rank 2 at pos 2. t=3: 0,0,0 -> k=3, bonus pos 6 rank 1.
    # t=7: 5 -> k=0, bonus rank 5. t=8: 0 then end -> k=1, runs off the end.
    R = rounds(np.array([[0, 0, 2, 0, 0, 0, 1, 5, 0]]), 3)
    assert R.t.tolist() == [0, 3, 7, 8]
    assert R.k.tolist() == [2, 3, 0, 1]
    assert R.r.tolist() == [2, 1, 5, -1]
    assert R.tokens.tolist() == [3, 4, 1, 1] and R.tokens.sum() == 9


def test_hit_rule_excludes_proposal_except_at_K():
    R = rounds(np.array([[0, 0, 2, 0, 0, 0, 1, 5, 0]]), 3)
    # k<K: hit iff 1 <= r <= F_k ; k=K: hit iff r < F_K
    assert hits(R, [3, 3, 3, 3]).tolist() == [True, True, False, False]
    assert hits(R, [1, 1, 1, 1]).tolist() == [False, False, False, False]  # r=1 at k=K needs F_K >= 2
    assert hits(R, [9, 9, 1, 2]).tolist() == [False, True, True, False]


def test_stateful_uses_miss_list_first_and_after_misses():
    R = rounds(np.array([[0, 0, 2, 0, 0, 0, 1, 5, 0]]), 3)
    flh, flm = [9, 9, 9, 9], [0, 0, 2, 2]
    # round 0: miss-state list -> F_2=2 hits r=2; round 1: hit-state list -> hit; round 2: hit list, r=5<=9 hit
    assert hits_stateful(R, flh, flm).tolist() == [True, True, True, False]


def test_summary_counts_every_output_token():
    rng = np.random.default_rng(0)
    ranks = np.where(rng.random((20, 100)) < 0.7, 0, rng.integers(1, 9, (20, 100)))
    for K in (1, 4, 7):
        R = rounds(ranks, K)
        assert summarize(R)["tokens"] == ranks.size
        assert (R.k <= K).all()
