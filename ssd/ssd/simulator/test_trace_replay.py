import json
from itertools import product
import numpy as np
import pytest
from trace_replay import TraceRound, grouped_split, gain_matrix, coverage, solve_prefix, load_records


def demo_rounds():
    return [
        TraceRound('A',0,5,(9,5,7)), TraceRound('A',0,7,(9,5,7)),
        TraceRound('B',1,1,(1,3,7)), TraceRound('B',1,3,(1,3,7)),
        TraceRound('C',2,3,(3,1,9)), TraceRound('C',2,10,(3,1,9)),
        TraceRound('D',1,3,(1,3,7)), TraceRound('D',1,3,(1,3,7)),
    ]


def test_coverage_equals_gain_aggregation():
    rr=demo_rounds();F=[1,2,2]
    g=gain_matrix(rr,2,3)
    assert np.isclose(coverage(rr,F).mean(),sum(g[k,:f].sum() for k,f in enumerate(F)))


def test_grouped_split_no_request_overlap():
    rr=demo_rounds();train,test=grouped_split(rr,seed=19)
    assert not {r.request_id for r in train}&{r.request_id for r in test}


def test_prefix_dp_bruteforce():
    rng=np.random.default_rng(19);g=rng.random((3,3))
    F,val=solve_prefix(g,4)
    vals=[sum(g[k,:f].sum() for k,f in enumerate(c)) for c in product(range(4),repeat=3) if sum(c)==4]
    assert F.sum()==4 and np.isclose(val,max(vals))


def test_truncated_candidate_list_rejected(tmp_path):
    path=tmp_path/'r.jsonl';path.write_text(json.dumps({'request_id':'a','k':1,'recovery_token':4,'candidates':[1,2]})+'\n')
    with pytest.raises(ValueError):load_records(path,2,3)


def test_valid_round_trip(tmp_path):
    path=tmp_path/'r.jsonl'
    lines=[dict(request_id=r.request_id,k=r.k,recovery_token=r.recovery_token,candidates=list(r.candidates)) for r in demo_rounds()]
    path.write_text('\n'.join(json.dumps(v) for v in lines))
    assert load_records(path,2,3)==demo_rounds()
