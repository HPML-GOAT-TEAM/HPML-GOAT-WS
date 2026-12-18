"""Reproducible context-aware SSD outcome allocation CPU study.

Synthetic probabilistic experiment, NOT a GPU benchmark and NOT an engine trace.

Usage:
    python run_study.py --out generated_results --n-train 2400 --n-test 800 --repetitions 3

The benchmark compares equal-budget fixed allocations and diagnostic, inaccessible
oracles. The verification outcomes are sampled independently of F at fixed p,q,x.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from contextual_allocation import (
    make_synthetic_contexts, sample_observations, empirical_rank_gains,
    average_rank_gains, mean_weights, score, exact_prefix_dp,
    uniform_allocation, geometric_allocation, target_informed_oracles,
    fit_entropy_buckets, bucket_score,
)


def fitted_constant_acceptance(contexts) -> float:
    """Average accepted proposal probability across all positions/paths."""
    return float(np.mean([np.mean(c.acceptance) for c in contexts]))


def capped_geometric_weights(K: int, a: float) -> np.ndarray:
    if K < 1 or not 0 <= a <= 1:
        raise ValueError('invalid K/a')
    k = np.arange(K)
    return np.r_[a**k * (1-a), a**K]


def context_coverage(contexts, F):
    """Per-context exact conditional hit probabilities (no MC noise at evaluation)."""
    return np.asarray([score(c.rank_gains(), F) for c in contexts])


def paired_ci(a: np.ndarray, b: np.ndarray) -> tuple[float,float,float]:
    """Normal 95% CI of context-level paired difference; descriptive, not p-value."""
    d = np.asarray(a) - np.asarray(b)
    if len(d)<2: raise ValueError('requires >=2 observations')
    mu = float(d.mean()); half = 1.96*float(d.std(ddof=1))/np.sqrt(len(d))
    return mu,mu-half,mu+half


def train_policies(train, obs, M: int):
    K,V=train[0].K,train[0].V
    empirical=empirical_rank_gains(train,obs)
    fitted_a=fitted_constant_acceptance(train)
    measured_weights=mean_weights(train)
    geo_c=geometric_allocation(capped_geometric_weights(K,fitted_a),V,M)
    geo_w=geometric_allocation(measured_weights,V,M)
    dp,_=exact_prefix_dp(empirical,M)
    uniform=uniform_allocation(K,V,M)
    return {
        'uniform':uniform,
        'geometric_constant_a':geo_c,
        'geometric_measured_w':geo_w,
        'empirical_prefix_dp':dp,
    },{'a':fitted_a,'w':measured_weights,'gains':empirical,'train_exact_gains':average_rank_gains(train)}


def study_one(seed,K,V,M,n_train,n_test,n_sample_oracle=100):
    if M> (K*(V-1)+V): raise ValueError('budget beyond available candidates')
    train=make_synthetic_contexts(n_train,K=K,V=V,seed=seed*100+11)
    heldout=make_synthetic_contexts(n_test,K=K,V=V,seed=seed*100+23)
    # Distinct RNG stream to sample verifier outcomes, one per training context.
    obs=sample_observations(train,seed=seed*100+37)
    policies,model=train_policies(train,obs,M)
    # This fixed list is in the colleague's report; the synthetic test does not
    # reproduce the actual Qwen-32B run, only tests its allocation shape.
    if K==7 and M==24:
        policies['colleague_static_dp'] = np.asarray([6,5,3,3,2,2,1,2],dtype=int)
        policies['colleague_geometric'] = np.asarray([4,4,3,3,2,2,2,4],dtype=int)
    results={k: context_coverage(heldout,v) for k,v in policies.items()}
    threshold,bucket_fs=fit_entropy_buckets(train,obs,M)
    # Bucket score is context-specific but uses only draft q to choose allocation.
    bucket_values=np.asarray([score(c.rank_gains(),bucket_fs[int(c.draft_entropy()>threshold)]) for c in heldout])
    results['entropy_bucket_dp_diagnostic']=bucket_values
    oracle_contexts=heldout[:min(len(heldout),n_sample_oracle)]
    oracle_fixed,oracle_selected,oracle_joint = target_informed_oracles(
        oracle_contexts, policies['empirical_prefix_dp'])
    policy_means={name:float(values.mean()) for name,values in results.items()}
    policy_records=[dict(
        record_kind='policy', policy=name, hit_probability=value,
        allocation=([int(x) for x in policies[name]] if name in policies else None),
        result_provenance='synthetic',
    ) for name,value in policy_means.items()]
    oracle_records=[
        dict(record_kind='oracle_bound',oracle='fixed_F_draft_ranking',
             hit_probability=oracle_fixed,result_provenance='synthetic',
             oracle_provenance='fixed_F_draft_ranking',target_informed=False),
        dict(record_kind='oracle_bound',oracle='fixed_F_target_selection',
             hit_probability=oracle_selected,result_provenance='synthetic',
             oracle_provenance='target_informed_candidate_selection_F_held_fixed',
             target_informed=True),
        dict(record_kind='oracle_bound',oracle='joint_target_allocation_selection',
             hit_probability=oracle_joint,result_provenance='synthetic',
             oracle_provenance='joint_target_informed_allocation_and_selection',
             target_informed=True),
    ]
    pairs={}
    for a,b in [('empirical_prefix_dp','geometric_constant_a'),('empirical_prefix_dp','geometric_measured_w'),('empirical_prefix_dp','uniform'),('entropy_bucket_dp_diagnostic','empirical_prefix_dp')]:
        d,lo,hi=paired_ci(results[a],results[b]);pairs[a+'-minus-'+b]={'mean':d,'lower':lo,'upper':hi}
    return dict(seed=seed,K=K,V=V,M=M,n_train=n_train,n_test=n_test,
        result_provenance='synthetic',
        policy_means=policy_means,
        policy_records=policy_records,
        allocations={k:[int(x) for x in v] for k,v in policies.items()},
        train_weights=[float(x) for x in model['w']],
        geometric_model_weights=[float(x) for x in capped_geometric_weights(K,model['a'])],
        acceptance_fit=model['a'],
        rank_marginals=model['gains'].tolist(),
        exact_empirical_rank_mae=float(np.abs(model['gains']-model['train_exact_gains']).mean()),
        entropy_threshold=threshold,
        bucket_allocations=[[int(x) for x in ff] for ff in bucket_fs],
        paired_95ci=pairs,
        oracle_subset_n=len(oracle_contexts),
        oracle_fixed_F_draft_ranking=oracle_fixed,
        oracle_fixed_F_target_selection=oracle_selected,
        oracle_joint_target_allocation_selection=oracle_joint,
        oracle_records=oracle_records,
    )


def save_study(out: Path, rows):
    out.mkdir(parents=True,exist_ok=True)
    (out/'study_results.json').write_text(json.dumps(rows,indent=2))
    with (out/'policy_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['seed','record_kind','policy','hit_probability',
                                      'allocation','result_provenance','K','V','M',
                                      'n_train','n_test'])
        w.writeheader()
        for r in rows:
            for record in r['policy_records']:
                w.writerow(dict(seed=r['seed'],record_kind=record['record_kind'],
                                policy=record['policy'],
                                hit_probability=f'{record["hit_probability"]:.10f}',
                                allocation=json.dumps(record['allocation']),
                                result_provenance=record['result_provenance'],
                                K=r['K'],V=r['V'],M=r['M'],n_train=r['n_train'],n_test=r['n_test']))
    with (out/'oracle_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['seed','record_kind','oracle','hit_probability',
                                      'result_provenance','oracle_provenance',
                                      'target_informed','oracle_subset_n','K','V','M'])
        w.writeheader()
        for r in rows:
            for record in r['oracle_records']:
                w.writerow(dict(seed=r['seed'],oracle_subset_n=r['oracle_subset_n'],
                                K=r['K'],V=r['V'],M=r['M'],**record))
    with (out/'delta_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['seed','contrast','mean','lower_95','upper_95',
                                      'result_provenance'])
        w.writeheader()
        for r in rows:
            for name,data in r['paired_95ci'].items():
                w.writerow(dict(seed=r['seed'],contrast=name,mean=data['mean'],
                                lower_95=data['lower'],upper_95=data['upper'],
                                result_provenance='synthetic'))
    generate_figures(out,rows)


def generate_figures(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['uniform','geometric_constant_a','geometric_measured_w',
           'colleague_geometric','colleague_static_dp','empirical_prefix_dp','entropy_bucket_dp_diagnostic']
    label={'uniform':'Uniform','geometric_constant_a':'Geometric (constant a)',
           'geometric_measured_w':'Geometric (measured w)',
           'colleague_geometric':'Colleague geometric list',
           'colleague_static_dp':'Colleague static-DP list',
           'empirical_prefix_dp':'Empirical prefix DP',
           'entropy_bucket_dp_diagnostic':'Draft-entropy buckets'}
    names=[n for n in names if n in rows[0]['policy_means']]
    x=np.arange(len(names)); vals=np.asarray([[r['policy_means'][n] for n in names] for r in rows])
    means=vals.mean(axis=0)
    err=(vals.std(axis=0,ddof=1)/np.sqrt(len(rows))*1.96) if len(rows)>1 else np.zeros(len(names))
    fig,ax=plt.subplots(figsize=(10,4.8))
    ax.bar(x,means*100,yerr=err*100,capsize=4)
    ax.set_xticks(x, [label[n] for n in names],rotation=25,ha='right')
    ax.set_ylabel('Exact held-out cache-hit probability (%)')
    ax.set_title(f'Synthetic contexts: allocation policies, K={rows[0]["K"]}, M={rows[0]["M"]}')
    ax.set_ylim(0,max(means+err)*112)
    ax.grid(axis='y',alpha=.25)
    fig.text(.02,.01,'Synthetic CPU simulation only; error bars: 95% normal intervals across independent seeded studies.',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1])
    fig.savefig(out/'figure1_policies.png',dpi=180)
    plt.close(fig)

    w=np.mean([r['train_weights'] for r in rows],axis=0)
    g=np.mean([r['geometric_model_weights'] for r in rows],axis=0)
    X=np.arange(len(w));width=.39
    fig,ax=plt.subplots(figsize=(8,4.3))
    ax.bar(X-width/2,w,width,label='Observed conditional-path mixture')
    ax.bar(X+width/2,g,width,label='Constant-acceptance model')
    ax.set_xlabel('Accepted-prefix length k (k=K is the bonus outcome)')
    ax.set_ylabel('Probability of accepted-prefix length')
    ax.set_title('Accepted-prefix weights: simulated versus capped geometric')
    ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'figure2_weights.png',dpi=180);plt.close(fig)

    gains=np.mean([r['rank_marginals'] for r in rows],axis=0)
    fig,ax=plt.subplots(figsize=(8,4.8))
    im=ax.imshow(gains[:,:min(12,gains.shape[1])],aspect='auto',interpolation='nearest')
    ax.set_ylabel('Accepted-prefix length k')
    ax.set_xlabel('Rank j in draft candidate list (0 based)')
    ax.set_title('Empirical joint outcome probabilities by candidate rank')
    fig.colorbar(im,ax=ax,label='Joint probability mass')
    fig.tight_layout();fig.savefig(out/'figure3_rank_gains.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('generated_results'))
    p.add_argument('--K',type=int,default=7)
    p.add_argument('--V',type=int,default=32)
    p.add_argument('--M',type=int,default=24)
    p.add_argument('--n-train',type=int,default=2400)
    p.add_argument('--n-test',type=int,default=800)
    p.add_argument('--repetitions',type=int,default=3)
    p.add_argument('--seed',type=int,default=20)
    p.add_argument('--n-oracle',type=int,default=64)
    a=p.parse_args()
    if a.n_train<4 or a.n_test<2 or a.repetitions<1 or a.n_oracle<1:
        p.error('bad dataset/replicate parameters')
    rows=[study_one(a.seed+i,K=a.K,V=a.V,M=a.M,n_train=a.n_train,n_test=a.n_test,n_sample_oracle=a.n_oracle) for i in range(a.repetitions)]
    save_study(a.out,rows)
    print(f'K={a.K} V={a.V} M={a.M} synthetic contexts: {a.repetitions} runs, {a.n_train} train / {a.n_test} test per run')
    for name in rows[0]['policy_means']:
        vals=[r['policy_means'][name] for r in rows]
        print(f'{name:35} {np.mean(vals):.4%} [{np.min(vals):.4%}, {np.max(vals):.4%}]')
    print('Paired empirical DP minus geometric measured-w:')
    print([r['paired_95ci']['empirical_prefix_dp-minus-geometric_measured_w'] for r in rows])
    print('Output:',a.out)

if __name__=='__main__':main()
