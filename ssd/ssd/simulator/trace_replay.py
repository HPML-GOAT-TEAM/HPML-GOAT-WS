"""Offline fixed-F allocation from actual verifier traces (CPU, no GPU).

JSONL one record per round, example:
  {"request_id":"req-1", "k":2, "recovery_token":55,
   "candidates":[31,55,12,16,18,20,19,22]}

`candidates` is the PRE-VERIFICATION q-ranked recovery candidate list
for the REALIZED k, excluding that draft token for k<K; for k=K
these are bonus-token candidates. Record this list independently of the
realized recovery token (never rerank it with target information).

The maximum evaluated F_k is R (the recorded ranking depth). If the
recovery token is outside the first R ranks, it contributes no measurable
hit below that depth. Group-split by request to prevent leakage.

This evaluates counterfactual hit probabilities only. Policy-induced
context changes, staleness, logit drift, and latency are not modeled.
"""
from __future__ import annotations
from dataclasses import dataclass
import argparse
import csv
import json
from pathlib import Path
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class TraceRound:
    request_id: str
    k: int
    recovery_token: int
    candidates: tuple[int,...]


def load_records(path: Path, K: int, R: int)->list[TraceRound]:
    if not 1<=K<=10000 or not 1<=R: raise ValueError('invalid K/R')
    data=[]
    for n,line in enumerate(path.read_text().splitlines(),1):
        if not line.strip(): continue
        r=json.loads(line)
        request_id = r.get('request_id')
        k, t = r.get('k'),r.get('recovery_token')
        ranked = r.get('candidates')
        if not isinstance(request_id,str) or not request_id:
            raise ValueError(f'line {n}: missing request_id')
        if not isinstance(k,int) or isinstance(k,bool) or not 0<=k<=K:
            raise ValueError(f'line {n}: invalid accepted length')
        if not isinstance(t,int) or isinstance(t,bool) or t<0:
            raise ValueError(f'line {n}: invalid token ID')
        if not isinstance(ranked,list) or len(ranked)<R or len(set(ranked[:R]))!=R or any(not isinstance(x,int) or x<0 for x in ranked[:R]):
            raise ValueError(f'line {n}: rankings must contain at least R distinct token IDs')
        data.append(TraceRound(request_id,k,t,tuple(ranked[:R])))
    if not data: raise ValueError('empty trace')
    return data


def grouped_split(records:Sequence[TraceRound],test_fraction=.25,seed=17):
    if not 0<test_fraction<1: raise ValueError('test fraction must be (0,1)')
    requests=sorted({r.request_id for r in records})
    if len(requests)<2: raise ValueError('at least two requests required')
    rng=np.random.default_rng(seed)
    rng.shuffle(requests)
    nt=max(1,min(len(requests)-1,round(test_fraction*len(requests))))
    test_ids=set(requests[:nt])
    train=[r for r in records if r.request_id not in test_ids]
    test=[r for r in records if r.request_id in test_ids]
    return train,test


def gain_matrix(records:Sequence[TraceRound],K:int,R:int)->np.ndarray:
    if not records: raise ValueError('need records')
    gains=np.zeros((K+1,R),dtype=float)
    for r in records:
        if not 0<=r.k<=K or len(r.candidates)<R:
            raise ValueError('invalid trace for selected K/R')
        try: j=r.candidates[:R].index(r.recovery_token)
        except ValueError: continue
        gains[r.k,j]+=1
    return gains/len(records)


def coverage(records:Sequence[TraceRound],F:Sequence[int]):
    F=np.asarray(F,dtype=int)
    if not records: raise ValueError('need records')
    if len(F)==0 or len(F)<=max(r.k for r in records): raise ValueError('invalid F')
    if any(f<0 for f in F): raise ValueError('negative allocation')
    return np.asarray([int(r.recovery_token in r.candidates[:int(F[r.k])]) for r in records],dtype=float)


def solve_prefix(gains:np.ndarray,M:int)->tuple[np.ndarray,float]:
    """Fixed-budget exact DP when each k has exactly R recorded candidate ranks."""
    gains=np.asarray(gains,dtype=float)
    if gains.ndim!=2 or gains.shape[0]<2 or gains.shape[1]<1 or not np.isfinite(gains).all() or (gains<0).any():
        raise ValueError('bad gains')
    n,R=gains.shape
    if not isinstance(M,int) or not 0<=M<=n*R: raise ValueError('bad M')
    dp=np.full((n+1,M+1),-np.inf)
    back=np.full((n+1,M+1),-1,dtype=int)
    dp[0,0]=0
    for k in range(n):
        g=np.r_[0,np.cumsum(gains[k])]
        for m in range(M+1):
            for f in range(min(R,m)+1):
                cand=dp[k,m-f]+g[f]
                if cand>dp[k+1,m]+1e-14:
                    dp[k+1,m],back[k+1,m]=cand,f
    F=np.zeros(n,dtype=int)
    m=M
    for k in range(n,0,-1):
        F[k-1]=back[k,m]
        m-=F[k-1]
    if m or F.sum()!=M: raise RuntimeError('unreachable allocation')
    return F,float(dp[n,M])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('jsonl',type=Path)
    p.add_argument('--K',type=int,default=7)
    p.add_argument('--R',type=int,default=8,help='maximum candidate ranking depth available per outcome')
    p.add_argument('--M',type=int,default=24)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--out',type=Path,default=Path('trace_results.csv'))
    a=p.parse_args()
    rs=load_records(a.jsonl,a.K,a.R)
    train,test=grouped_split(rs,seed=a.seed)
    F,train_score=solve_prefix(gain_matrix(train,a.K,a.R),a.M)
    # Equal-budget uniform baseline; requires budget <= (K+1)*R
    F_uni=np.asarray([a.M//(a.K+1)+(k<a.M%(a.K+1)) for k in range(a.K+1)])
    if F_uni.max()>a.R: raise ValueError('R insufficient for uniform budget')
    rows=[dict(policy='uniform',allocation=json.dumps(F_uni.tolist()),calibration_hit=round(float(coverage(train,F_uni).mean()),6),heldout_hit=round(float(coverage(test,F_uni).mean()),6),train_rounds=len(train),test_rounds=len(test)),
          dict(policy='empirical_prefix_dp',allocation=json.dumps(F.tolist()),calibration_hit=round(train_score,6),heldout_hit=round(float(coverage(test,F).mean()),6),train_rounds=len(train),test_rounds=len(test))]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(rows,indent=2));print('Saved',a.out)

if __name__=='__main__':main()
