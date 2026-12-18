import csv
import json
from itertools import product

import numpy as np
import pytest

from trace_replay import (
    CACHE_REPLACEMENT, COMPLETION, INITIAL_EMPTY, MISSING_OR_CORRUPT,
    PREEMPTION, COUNTERFACTUAL_TIE_LIMITATION, TraceRound, align_events,
    coverage, evaluate_policies, gain_matrix,
    grouped_split, load_records, load_trace, parse_args, prompt_disjoint_split,
    require_clean_calibration, main as replay_main, solve_prefix,
    validate_logged_outcomes, validate_replay_policy,
)


def demo_rounds():
    return [
        TraceRound('A',0,5,(9,5,7)), TraceRound('A',0,7,(9,5,7)),
        TraceRound('B',1,1,(1,3,7)), TraceRound('B',1,3,(1,3,7)),
        TraceRound('C',2,3,(3,1,9)), TraceRound('C',2,10,(3,1,9)),
        TraceRound('D',1,3,(1,3,7)), TraceRound('D',1,3,(1,3,7)),
    ]


def request(request_id, seq, prompt_hash=None, dataset='gsm'):
    return dict(
        event_type='request_created', request_id=request_id, seq_id=seq,
        prompt_hash=prompt_hash or (str(seq % 10) * 64), prompt_index=seq,
        dataset=dataset, dataset_row=seq, split='test',
    )


def prediction(request_id, seq, epoch=3, round_=0):
    return dict(
        event_type='prediction_created', request_id=request_id, cache_epoch=epoch,
        seq_id=seq, spec_round=round_, allocation=[1,1,1],
        candidate_rankings=[[10,11,12],[20,21,22],[30,31,32]],
    )


def lookup(request_id, seq, token, *, hit, current_round=1, source_round=0,
           source_epoch=3, k=0):
    return dict(
        event_type='cache_lookup', request_id=request_id, seq_id=seq,
        spec_round=current_round, source_verification_round=source_round,
        source_cache_epoch=source_epoch, lookup_key=[seq,k,token],
        accepted_prefix=k, recovery_token=token, observed_hit=hit,
        cache_state='active',
    )


def target(request_id, seq, token, *, k=0, round_=0):
    # Exact engine schema: target verification intentionally has no cache_epoch.
    return dict(
        event_type='target_verification', request_id=request_id, seq_id=seq,
        spec_round=round_, k=k, accepted_prefix=k, recovery_token=token,
        lookup_key=[seq,k,token],
    )


def initial_lookup(request_id, seq):
    return dict(
        event_type='cache_lookup', request_id=request_id, seq_id=seq,
        spec_round=0, source_verification_round=None, source_cache_epoch=None,
        lookup_key=[seq,-1,0], accepted_prefix=None, recovery_token=0,
        observed_hit=False, cache_state='initial_empty',
    )


def versioned(events, run_id='run-1', schema_version=1):
    return [dict(schema_version=schema_version,run_id=run_id,**event) for event in events]


def test_coverage_equals_gain_aggregation():
    rounds=demo_rounds();F=[1,2,2]
    gains=gain_matrix(rounds,2,3)
    assert np.isclose(coverage(rounds,F).mean(),sum(gains[k,:f].sum() for k,f in enumerate(F)))


def test_grouped_split_no_request_overlap():
    train,test=grouped_split(demo_rounds(),seed=19)
    assert not {r.request_id for r in train}&{r.request_id for r in test}


def test_prefix_dp_bruteforce():
    rng=np.random.default_rng(19);gains=rng.random((3,3))
    F,value=solve_prefix(gains,4)
    values=[sum(gains[k,:f].sum() for k,f in enumerate(candidate))
            for candidate in product(range(4),repeat=3) if sum(candidate)==4]
    assert F.sum()==4 and np.isclose(value,max(values))


def test_replay_defaults_to_rank_depth_24_and_reports_all_four_policies():
    args=parse_args(['trace.jsonl'])
    assert args.R==24
    rounds=demo_rounds();train=rounds[:4];test=rounds[4:]
    rows=evaluate_policies(
        train,test,K=2,R=3,M=4,geometric=[2,1,1],static_dp=[1,2,1])
    assert [row['policy'] for row in rows]==[
        'uniform','geometric','static_dp','empirical_prefix_dp']
    assert all('calibration_hit' in row and 'heldout_hit' in row for row in rows)
    assert 'tied logits' in COUNTERFACTUAL_TIE_LIMITATION
    with pytest.raises(ValueError,match='sum'):
        validate_replay_policy('bad',[1,1,1],2,3,4)


def test_replay_cli_writes_four_shared_policy_rows_and_legacy_warning(tmp_path):
    trace_path=tmp_path/'legacy.jsonl';output_path=tmp_path/'policies.csv'
    records=[
        {'alignment':'unaligned','request_id':request_id,'k':k,
         'recovery_token':token,'candidates':[10,11,12]}
        for request_id,k,token in [
            ('A',0,10),('B',1,11),('C',2,12),('D',0,11)]
    ]
    trace_path.write_text('\n'.join(json.dumps(record) for record in records))
    replay_main([
        str(trace_path),'--K','2','--R','3','--M','4',
        '--geometric','2','1','1','--static-dp','1','2','1',
        '--allow-unvalidated-legacy','--out',str(output_path),
    ])
    with output_path.open(newline='') as source:
        rows=list(csv.DictReader(source))
    assert [row['policy'] for row in rows]==[
        'uniform','geometric','static_dp','empirical_prefix_dp']
    assert {row['test_rounds'] for row in rows}=={'1'}
    assert {row['calibration_status'] for row in rows}=={
        'unavailable_unaligned_legacy_exploratory'}
    assert {row['ranking_semantics'] for row in rows}=={
        'recorded_extended_ranking'}


def test_engine_schema_alignment_hit_miss_metadata_and_exclusions_mixed_batch():
    events = [
        request('A',101), request('B',202),
        # Interleaved initial lookups are explicit exclusions, not misses.
        initial_lookup('A',101), initial_lookup('B',202),
        prediction('A',101), prediction('B',202),
        target('A',101,10), lookup('B',202,11,hit=False),
        target('B',202,11), lookup('A',101,10,hit=True),
        dict(event_type='cache_lookup',request_id='C',seq_id=303,spec_round=3,
             source_verification_round=None,source_cache_epoch=None,
             lookup_key=[303,-1,0],observed_hit=False,cache_state='cache_replacement'),
        dict(event_type='lifecycle',request_id='D',seq_id=404,spec_round=3,
             pending_lookup_round=2,action='preemption'),
        dict(event_type='lifecycle',request_id='E',seq_id=505,spec_round=3,
             pending_lookup_round=2,action='completion'),
        # Explicit active source with no target is unknown, never a miss.
        prediction('F',606), lookup('F',606,11,hit=False),
        dict(event_type='trace_overhead',cache_epoch=3,batch_size=2),
    ]
    trace=align_events(events,K=2,R=3,abstract=True)
    assert [(r.request_id,r.observed_eligible_hit) for r in trace.records]==[('B',False),('A',True)]
    assert all(r.cache_epoch is None for r in trace.records)
    assert all(r.spec_round==0 and r.lookup_spec_round==1 for r in trace.records)
    assert {r.request_id:r.prompt_hash for r in trace.records}=={'A':'1'*64,'B':'2'*64}
    assert {m.request_id:m.dataset for m in trace.request_metadata}=={'A':'gsm','B':'gsm'}
    assert trace.target_informed_bounds=='unavailable_real_trace'
    assert trace.exclusion_counts=={
        CACHE_REPLACEMENT:1, COMPLETION:1, INITIAL_EMPTY:2,
        MISSING_OR_CORRUPT:1, PREEMPTION:1,
    }
    validate_logged_outcomes(trace.records)
    assert np.allclose(coverage(trace.records,[1,0,0]),[0,1])


def test_separate_target_and_draft_jsonl_and_prompt_disjoint_split(tmp_path):
    target_path=tmp_path/'target.jsonl';draft_path=tmp_path/'draft.jsonl'
    target_events=[
        request('A',1,prompt_hash='a'*64),request('B',2,prompt_hash='b'*64),
        request('A2',3,prompt_hash='a'*64),
        target('A',1,10),target('B',2,11),target('A2',3,10),
    ]
    draft_events=[
        prediction('A',1),prediction('B',2),prediction('A2',3),
        lookup('A',1,10,hit=True),lookup('B',2,11,hit=False),
        lookup('A2',3,10,hit=True),
    ]
    target_path.write_text('\n'.join(json.dumps(event) for event in versioned(target_events)))
    draft_path.write_text('\n'.join(json.dumps(event) for event in versioned(draft_events)))
    trace=load_trace([target_path,draft_path],K=2,R=3)
    assert len(trace.records)==3 and len(trace.request_metadata)==3
    assert trace.schema_version==1 and trace.run_id=='run-1'
    assert trace.result_provenance=='cpu-replayed'
    train,test=prompt_disjoint_split(trace.records,test_fraction=.5,seed=4)
    assert {r.prompt_hash for r in train}.isdisjoint({r.prompt_hash for r in test})
    assert ({r.request_id for r in train} >= {'A','A2'} or
            {r.request_id for r in test} >= {'A','A2'})


def test_initial_lookup_requires_null_source_and_false_observation():
    bad=initial_lookup('A',1);bad['source_cache_epoch']=3
    trace=align_events([bad],K=2,R=3,abstract=True)
    assert trace.exclusion_counts[MISSING_OR_CORRUPT]==1
    assert trace.exclusion_counts[INITIAL_EMPTY]==0


def test_lifecycle_pending_round_invalidates_explicit_lookup_source():
    events=[
        prediction('A',1),target('A',1,10),lookup('A',1,10,hit=True),
        dict(event_type='lifecycle',request_id='A',seq_id=1,spec_round=1,
             pending_lookup_round=0,action='preemption'),
    ]
    trace=align_events(events,K=2,R=3,abstract=True)
    assert not trace.records
    assert trace.exclusion_counts[PREEMPTION]==1


def test_preemption_before_first_speculation_is_explicit_not_corrupt():
    event=dict(event_type='lifecycle',request_id='A',seq_id=1,spec_round=None,
               pending_lookup_round=None,action='preemption')
    trace=align_events([event],K=2,R=3,abstract=True)
    assert trace.exclusion_counts[PREEMPTION]==1
    assert trace.exclusion_counts[MISSING_OR_CORRUPT]==0


def test_lifecycle_with_missing_sequence_id_is_classified_as_corrupt():
    event=dict(event_type='lifecycle',request_id='A',spec_round=1,
               pending_lookup_round=0,action='preemption')
    trace=align_events([event],K=2,R=3,abstract=True)
    assert trace.exclusion_counts[MISSING_OR_CORRUPT]==1


def test_inconsistent_logged_hit_is_excluded_before_gain_computation():
    events=[request('A',1),prediction('A',1),lookup('A',1,10,hit=False),target('A',1,10)]
    trace=align_events(events,K=2,R=3,abstract=True)
    assert not trace.records
    assert trace.exclusion_counts[MISSING_OR_CORRUPT]==1
    assert trace.replay_disagreement_count==1
    with pytest.raises(ValueError,match='calibration blocked'):
        require_clean_calibration(trace)
    require_clean_calibration(trace,allow_disagreements=True)


def test_cache_epoch_mismatch_is_replacement_not_miss():
    events=[prediction('A',1,epoch=2),lookup('A',1,11,hit=False,source_epoch=3),
            target('A',1,11)]
    trace=align_events(events,K=2,R=3,abstract=True)
    assert not trace.records
    assert trace.exclusion_counts[CACHE_REPLACEMENT]==1


def test_abstract_event_schema_remains_supported():
    old_lookup=dict(event_type='cache_lookup',request_id='A',cache_epoch=3,seq_id=1,
                    spec_round=1,eligible=True,cache_hit=True,
                    source_verification_round=0,source_cache_epoch=3)
    old_target=dict(event_type='target_verification',request_id='A',cache_epoch=3,
                    seq_id=1,spec_round=0,k=0,recovery_token=10)
    trace=align_events([request('A',1),prediction('A',1),old_lookup,old_target],
                       K=2,R=3,abstract=True)
    assert len(trace.records)==1 and trace.records[0].observed_eligible_hit


def test_unversioned_direct_events_require_explicit_abstract_mode():
    with pytest.raises(ValueError,match='schema_version'):
        align_events([request('A',1)],K=2,R=3)


def test_duplicate_prediction_key_rejected():
    duplicate=prediction('A',1)
    with pytest.raises(ValueError,match='duplicate prediction key'):
        align_events([duplicate,dict(duplicate)],K=2,R=3,abstract=True)


@pytest.mark.parametrize('mutation,match',[
    ('mixed_run','identical'),('bad_schema','schema_version'),
    ('missing_run','nonempty run_id'),('missing_schema','schema_version'),
])
def test_load_trace_rejects_mixed_or_missing_engine_identity(tmp_path,mutation,match):
    target_path=tmp_path/'target.jsonl';draft_path=tmp_path/'draft.jsonl'
    target_events=versioned([request('A',1),target('A',1,10)])
    draft_events=versioned([prediction('A',1),lookup('A',1,10,hit=True)])
    if mutation=='mixed_run': draft_events[0]['run_id']='run-2'
    if mutation=='bad_schema': target_events[0]['schema_version']=2
    if mutation=='missing_run': draft_events[0].pop('run_id')
    if mutation=='missing_schema': target_events[0].pop('schema_version')
    target_path.write_text('\n'.join(json.dumps(event) for event in target_events))
    draft_path.write_text('\n'.join(json.dumps(event) for event in draft_events))
    with pytest.raises(ValueError,match=match):
        load_trace([target_path,draft_path],K=2,R=3)


def test_aligned_eligible_record_without_request_metadata_is_excluded(tmp_path):
    target_path=tmp_path/'target.jsonl';draft_path=tmp_path/'draft.jsonl'
    target_path.write_text(json.dumps(versioned([target('A',1,10)])[0]))
    draft_path.write_text('\n'.join(json.dumps(event) for event in versioned([
        prediction('A',1),lookup('A',1,10,hit=True)])))
    trace=load_trace([target_path,draft_path],K=2,R=3)
    assert not trace.records
    assert trace.exclusion_counts[MISSING_OR_CORRUPT]==1


def test_aligned_validation_rejects_mutated_record():
    record=TraceRound('A',0,10,(10,11,12),'aligned_events',1,0,None,0,3,(1,1,1),False)
    with pytest.raises(ValueError,match='reproduce'):
        validate_logged_outcomes([record])
    with pytest.raises(ValueError,match='reproduce'):
        gain_matrix([record],2,3)


def test_prompt_split_requires_mapped_metadata():
    with pytest.raises(ValueError,match='prompt metadata'):
        prompt_disjoint_split(demo_rounds())


def test_legacy_merged_rows_require_unaligned_label(tmp_path):
    path=tmp_path/'records.jsonl'
    row={'request_id':'a','k':1,'recovery_token':4,'candidates':[1,2,4]}
    path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='unaligned'):
        load_records(path,2,3)
    row['alignment']='unaligned'
    path.write_text(json.dumps(row)+'\n')
    trace=load_trace(path,2,3)
    assert trace.alignment=='unaligned'
    assert trace.records==tuple(load_records(path,2,3))
    with pytest.raises(ValueError,match='aligned engine events'):
        require_clean_calibration(trace)
    require_clean_calibration(trace,allow_unvalidated_legacy=True)


def test_truncated_legacy_candidate_list_rejected(tmp_path):
    path=tmp_path/'records.jsonl'
    path.write_text(json.dumps({'alignment':'unaligned','request_id':'a','k':1,
                                'recovery_token':4,'candidates':[1,2]})+'\n')
    with pytest.raises(ValueError):
        load_records(path,2,3)
