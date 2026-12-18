import numpy as np
import pytest
from contextual_allocation import (
    VerificationContext, Observation, average_rank_gains, sample_observations,
    empirical_rank_gains, exact_prefix_dp, exhaustive_prefix, score,
    uniform_allocation, geometric_allocation, target_informed_oracles,
    make_synthetic_contexts, fit_entropy_buckets, bucket_score, mean_weights,
)


def one_token_context(p, q, x, bonus=None):
    p=np.asarray(p,float)
    q=np.asarray(q,float)
    if bonus is None: bonus=p
    return VerificationContext(np.vstack([p,bonus]),np.vstack([q,q]),np.array([x]))


def test_theorem19_original_residual_and_draft_ranks():
    c=one_token_context([.48,.48,.02,.02],[.49,.49,.01,.01],x=0)
    assert np.allclose(c.conditional_recovery[0],[0,0,.5,.5])
    assert np.isclose(c.weights[0],1-.48/.49)
    assert np.isclose(c.weights.sum(),1)
    assert c.ranks[0] == (1,2,3)  # token 0 excluded, token 1 has zero residual
    assert np.isclose(c.rank_gains()[0,0],0)
    assert np.isclose(c.rank_gains()[0,1],c.weights[0]*.5)


def test_theorem19_modified_residual():
    c=one_token_context([.48,.48,.02,.02],[.47,.47,.03,.03],x=2)
    assert np.allclose(c.conditional_recovery[0],[.5,.5,0,0])
    assert np.isclose(c.weights[0],1-.02/.03)
    assert c.ranks[0][:2]==(0,1)
    assert np.isclose(c.rank_gains()[0,:2].sum(),c.weights[0])


def test_context_rank_not_fixed_token_identity():
    c1=one_token_context([.3,.6,.1],[.6,.3,.1],x=0)
    c2=one_token_context([.3,.1,.6],[.6,.1,.3],x=0)
    # Residual moves from token 1 to token 2; top draft-ranked alternative
    # changes with context. Both have rank-1 marginal gain 0.5.
    assert c1.ranks[0][0]==1 and c2.ranks[0][0]==2
    gains=average_rank_gains([c1,c2])
    assert np.isclose(gains[0,0],0.5)
    pooled=0.5*(c1.outcome_mass()+c2.outcome_mass())
    assert np.isclose(pooled[0,1],.25) and np.isclose(pooled[0,2],.25)
    assert np.isclose(score(gains,[1,0]),.5)
    assert np.isclose(gains.sum(),1)


def test_no_rejection_when_p_equals_q():
    c=one_token_context([.2,.3,.5],[.2,.3,.5],x=2)
    assert np.allclose(c.weights,[0,1])
    assert np.allclose(c.conditional_recovery[0],0)
    assert np.isclose(c.rank_gains().sum(),1)


@pytest.mark.parametrize("seed",[0,1,5,19])
def test_dp_exhaustive_prefix_optimality(seed):
    rng=np.random.default_rng(seed)
    for _ in range(12):
        K,V=2,4
        gains=rng.random((K+1,V))
        gains[:K,-1]=0  # padding is inaccessible
        for M in range(0,8):
            F,v=exact_prefix_dp(gains,M)
            _,v_brute=exhaustive_prefix(gains,M)
            assert int(F.sum())==M
            assert np.isclose(v,v_brute)
            assert np.isclose(score(gains,F),v)


def test_exact_monte_carlo_context_mixture():
    contexts=make_synthetic_contexts(20,K=2,V=5,seed=12)
    gains=average_rank_gains(contexts)
    F,_=exact_prefix_dp(gains,5)
    observed=sample_observations(contexts,seed=1,per_context=2000)
    estimated=score(empirical_rank_gains(contexts,observed),F)
    expected=score(gains,F)
    std=np.sqrt(expected*(1-expected)/len(observed))
    assert abs(estimated-expected)<5*std
    assert np.isclose(gains.sum(),1)


def test_oracle_bounds_and_budget():
    cs=make_synthetic_contexts(40,K=3,V=7,seed=4)
    M=7
    gains=average_rank_gains(cs)
    F,global_value=exact_prefix_dp(gains,M)
    fixed,target_selected,joint=target_informed_oracles(cs,F)
    assert np.isclose(global_value,fixed)
    assert fixed <= target_selected+1e-12 <= joint+1e-12 <= 1+1e-12
    assert F.sum()==M
    assert np.isclose(mean_weights(cs).sum(),1)


def test_buckets_observable_train_heldout():
    train=make_synthetic_contexts(300,K=3,V=6,seed=2)
    heldout=make_synthetic_contexts(50,K=3,V=6,seed=3)
    obs=sample_observations(train,seed=4)
    thr,Fs=fit_entropy_buckets(train,obs,M=6)
    assert 0 < thr < np.log(6)
    assert all(f.sum()==6 for f in Fs)
    val=bucket_score(heldout,thr,Fs)
    assert 0<=val<=1
    # Verify code does not use p to assign buckets; change p keeping q,x.
    altered=[VerificationContext(c.q.copy(),c.q.copy(),c.x.copy()) for c in heldout]
    assert np.allclose([c.draft_entropy() for c in heldout],
                       [c.draft_entropy() for c in altered])


def test_invalid_states():
    with pytest.raises(ValueError):
        one_token_context([.1,.9],[.5,.4],x=0)
    with pytest.raises(ValueError):
        one_token_context([.1,.9],[1,0],x=1)
    c=one_token_context([.2,.8],[.5,.5],x=0)
    with pytest.raises(ValueError):
        exact_prefix_dp(c.rank_gains(),200)
    with pytest.raises(ValueError):
        empirical_rank_gains([c],[Observation(0,8,0)])
