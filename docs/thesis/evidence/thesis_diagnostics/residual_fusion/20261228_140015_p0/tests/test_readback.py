"""RETROSPECTIVE_DIAGNOSTIC readback. Validate evidence; no score computation."""
from common import *
from collections import Counter
import pytest
pytestmark=pytest.mark.skipif(not (RUN/'snapshots/08_tables.json').exists(),reason='post-run evidence only')
def r(name):return rows(RUN/(name+'.csv'))
def test_csv_hashes_and_types():
    for k,v in jread(RUN/'snapshots/08_tables.json')['tables'].items():
        assert sha(RUN/k)==v['sha256']
        records=rows(RUN/k);assert len(records)==v['rows']
        for item in records:
            assert item['audit_label']==TAG
            assert not any(s.strip().lower() in ['nan','inf','-inf','infinity','-infinity'] for s in item.values())
def test_no_unguarded_reporting():
    for d,ds in DATA.items():
        gate=jread(RUN/f'snapshots/05_reproduction_{d}.json')
        if gate['status']=='FAILED':
            assert not any(x['dataset']==ds for x in r('event_coverage'))
            assert all(not x['merge_change'] and not x['total_change'] for x in r('decomposition') if x['dataset']==ds)
            assert not any(x['dataset']==ds and x['score']=='REC_PLUS_S3' for x in r('ties'))
        assert all(not x['delta_s3_minus_s2'] and not x['rec_plus_s2'] for x in r('fusion_comparison') if x['dataset']==ds)
    assert not r('fusion_event_pairs')
def test_confusion_counts():
    for item in r('metrics'):
        if item['status']!='COMPLETED':
            assert all(not item[k] for k in ('aupr','f1','fp','threshold','event_hits'))
            continue
        tp,fp,tn,fn=[int(item[k]) for k in ('tp','fp','tn','fn')]
        assert tp+fp+tn+fn==int(item['endpoint_count'])
        assert abs(2*tp/(2*tp+fp+fn)-float(item['f1']))<1e-14
        assert abs(fp/(tn+fp)-float(item['fpr']))<1e-14
        assert 0<=float(item['aupr'])<=1 and 0<=float(item['auroc'])<=1
        assert int(item['event_total'])=={'SWaT':36,'HAI21':50}[item['dataset']]
def test_event_counts_and_classifications():
    pairs=r('event_pairs');validated=r('event_pairs_verified')
    keys=lambda t:tuple(t[k] for k in ['dataset','file','event_id','start','end_inclusive','base','comparison'])
    by=index_by(pairs,keys)
    assert len(by)==258
    for item in validated:
        n=int(item['valid_count'])
        assert item['category']==by[keys(item)]['category']==classify(hit(int(item['base_alarms']),n),hit(int(item['comparison_alarms']),n))
    for s in r('event_summary'):
        cc=Counter(x['category'] for x in pairs if x['dataset']==s['dataset'] and x['base']+'->'+x['comparison']==s['direction'])
        for k in ['GAIN','LOSS','BOTH_HIT','BOTH_MISS']:assert int(s[k])==cc[k]
        assert cc['GAIN']-cc['LOSS']==int(s['net'])
def test_operating_points():
    for m in r('metrics'):
        if m['threshold_mode']=='HISTORICAL' or m['status']!='COMPLETED':continue
        p=[x for x in r('event_working_points') if x['dataset']==m['dataset'] and x['score']==m['score'] and x['mode']==m['threshold_mode']]
        assert len(p)==int(m['event_total']) and sum(hit(int(x['alarms']),int(x['valid_count'])) for x in p)==int(m['event_hits'])
def test_union_evidence():
    by=index_by(r('event_endpoint_counts'),lambda t:(t['dataset'],t['event_id']))
    for e in r('event_coverage'):
        vals=[int(e[k]) for k in ['rec_only','s3_only','both','neither']]
        assert sum(vals)==int(e['valid_count'])
        assert sum(vals[:3])==int(e['union'])==int(by[e['dataset'],e['event_id']]['REC_PLUS_S3_alarms'])
        assert int(e['union'])>=max(int(e['shared_rec']),int(e['shared_s3']))
    assert len(by)==86
def test_tie_denominators():
    ties=r('ties')
    for x in ties:
        n=int(x['n'])
        assert abs(int(x['mixed_points'])/int(x['total_n'])-float(x['mixed_fraction']))<1e-15
        if x['score'].startswith('CAL_'):
            assert int(x['merged_points'])==int(x['merged_other_points'])+int(x['merged_ceiling_points'])
            assert int(x['saturated_n'])+int(x['equal_max_n'])+int(x['below_max_n'])==n
        if x['score']=='REC_PLUS_S3':
            assert sum(int(x[k]) for k in ('rec_lt_s3_n','rec_gt_s3_n','rec_eq_s3_n'))==n
            assert int(x['raised_n'])>=int(x['added_alarms_n'])
def test_metric_closure():
    for x in r('decomposition'):
        if x['stage']=='P0-2':
            assert float(x['calibrated'])-float(x['raw'])==float(x['calibration_change'])
            if x['status']=='COMPLETED':
                assert abs(float(x['calibration_change'])+float(x['merge_change'])-float(x['total_change']))<1e-15
def test_freeze_order():
    for d in DATA:
        items=[jread(RUN/f'snapshots/{name}_{d}.json')['utc'] for name in ['03_normal','04_binding','05_reproduction','06_P02','07_P01']]
        assert items==sorted(items)
        assert jread(RUN/'snapshots/02_event_check.json')['utc']<items[0]
        assert jread(RUN/'snapshots/tests_before.json')['utc']<items[0]
    assert max(jread(RUN/f'snapshots/06_P02_{d}.json')['utc'] for d in DATA)<min(jread(RUN/f'snapshots/07_P01_{d}.json')['utc'] for d in DATA)
