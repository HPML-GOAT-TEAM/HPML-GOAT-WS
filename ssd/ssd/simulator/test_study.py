import numpy as np
from run_study import (
    capped_geometric_weights, fitted_constant_acceptance, train_policies,
    context_coverage, paired_ci, study_one,
)
from contextual_allocation import make_synthetic_contexts, sample_observations, score


def test_capped_geometric_boundary():
    assert np.allclose(capped_geometric_weights(3,1.),[0,0,0,1])
    assert np.allclose(capped_geometric_weights(3,0.),[1,0,0,0])
    x=capped_geometric_weights(7,.61)
    assert np.isclose(x.sum(),1)
    assert np.isclose(x[0],.39)


def test_paired_ci_identical_samples():
    mu,lo,hi=paired_ci(np.array([.2,.4,.7]),np.array([.2,.4,.7]))
    assert np.isclose(mu,0) and np.isclose(lo,0) and np.isclose(hi,0)


def test_policy_fit_and_context_scoring():
    cs=make_synthetic_contexts(45,K=3,V=8,seed=11)
    obs=sample_observations(cs,seed=13)
    policies,meta=train_policies(cs,obs,8)
    assert 0< meta['a']<=1
    for f in policies.values():
        assert f.sum()==8
        exact=context_coverage(cs,f)
        assert np.isclose(exact.mean(),score(meta['train_exact_gains'],f))


def test_end_to_end_small_study_determinism():
    a=study_one(23,K=2,V=6,M=4,n_train=80,n_test=30,n_sample_oracle=8)
    b=study_one(23,K=2,V=6,M=4,n_train=80,n_test=30,n_sample_oracle=8)
    assert a['policy_means']==b['policy_means']
    assert a['allocations']==b['allocations']
    assert a['result_provenance']=='synthetic'
    assert all(r['result_provenance']=='synthetic' and r['record_kind']=='policy'
               for r in a['policy_records'])
    assert all(r['result_provenance']=='synthetic' and r['record_kind']=='oracle_bound'
               and r['oracle_provenance'] for r in a['oracle_records'])
    assert [r['target_informed'] for r in a['oracle_records']]==[False,True,True]
    assert 0 <= a['oracle_fixed_F_draft_ranking'] <= a['oracle_fixed_F_target_selection'] <= a['oracle_joint_target_allocation_selection'] <= 1
    assert all(0<=v<=1 for v in a['policy_means'].values())
