"""Independent post-run readback. No models. Uses saved HAI normal arrays and event tables."""
from base_r import *
from core import split,hit,classify,evidence,tau_b
from compare import check_replay
import pytest
pytestmark=pytest.mark.skipif(not (D/'hai_comparison.json').exists(),reason='after comparison only')
def test_bad_replay_cannot_publish():
    fr=js(D/'normal_freeze.json')
    q=js(D/'replay_check.json')
    with pytest.raises(ValueError):check_replay(dict(q,status='FAILED'),fr,q['freeze_sha256'])
    with pytest.raises(ValueError):check_replay(q,fr,'bad')
def test_hash_chain_and_order():
    freeze=js(D/'normal_freeze.json')
    gate=js(D/'replay_check.json')
    c=js(D/'hai_comparison.json')
    assert freeze['utc']<gate['utc']<c['utc']
    assert sha(D/'normal_freeze.json')==gate['freeze_sha256']==c['freeze_sha256']
    assert sha(D/'replay_check.json')==c['reproduction_sha256']
    assert gate['er']==c['output_hashes']['REC_PLUS_S2']['shared_E_R']==c['output_hashes']['REC_PLUS_S3']['shared_E_R']
    assert js(D/'snapshots/exact_v6.json')['differences']==[]
    assert freeze['repeat_predictions_hashes'][0]==freeze['repeat_predictions_hashes'][1]
def test_normal_rebuild_and_joint_pairing():
    freeze=js(D/'normal_freeze.json')
    assert len(freeze['predictions'])==3
    with np.load(D/'hai_normal_only.npz',allow_pickle=False) as z:
        for key,x in freeze['normal_hashes'].items():assert meta(z[key])==x
        cursor=0;aa=[];bb=[];rrh=[]
        for i,(file,digest) in enumerate(freeze['predictions'].items()):
            assert sha(D/file)==digest['sha256']
            with np.load(D/file,allow_pickle=False) as n:
                zz=n['z'];ps=n['pred_self'];pc=n['pred_cross']
                assert zz.shape==ps.shape==pc.shape and zz.shape[1]==54
                assert n['target_order'].tolist()==freeze['target_order']
                seg=freeze['segments'][i]
                assert n['source_file'].item()==seg['file']
                assert np.array_equal(n['raw_index'],np.arange(seg['validation_start']+30,seg['end_exclusive']))
                assert np.all(np.diff(n['timestamp'])==1)
                assert np.all(n['valid_30']) and np.array_equal(n['valid'],n['validation_index']>=63)
                assert not np.any(n['is_A']&n['is_B']) and np.array_equal(n['is_A']|n['is_B'],n['valid'])
                raw=np.stack((np.abs(zz-pc),np.abs(ps-pc)))
                for j in range(2):
                    ref=np.asarray(freeze['normal_parameters']['S'+str(j+2)])
                    mx=np.maximum((raw[j]-ref[:,0])/ref[:,1],0).max(1)
                    assert np.array_equal(mx,z['D'+str(j+2)+'_full'][cursor:cursor+len(mx)])
                    if j==0:
                        aa.append(mx[n['is_A']]);bb.append(mx[n['is_B']])
                cursor+=len(zz)
        assert cursor==184233
        assert np.array_equal(np.concatenate(aa),z['D2_A']) and np.array_equal(np.concatenate(bb),z['D2_B'])
        assert len(z['D2_A'])==len(z['D2_B'])==92067
        for b in ('R','2','3'):
            src=z['R_B'] if b=='R' else z['D'+b+'_B']
            ordered=z['ECDF_'+b]
            cnt=len(ordered)-np.searchsorted(ordered,src,side='left')
            assert np.array_equal(cnt,z['counts_'+b+'_B'])
            ev=-np.log10((cnt+1)/(len(ordered)+1))
            assert np.array_equal(ev,z['E_'+b+'_B'])
        for k in ['2','3']:
            tau=freeze['tau_'+k]
            assert tau==tau_b(z['E_R_B'],z['E_'+k+'_B'])
            assert np.array_equal(z['F'+k+'_B']>tau,(z['E_R_B']>tau)|(z['E_'+k+'_B']>tau))
def test_score_differences_and_working_points():
    g={i['score']:i for i in rows(D/'working_points.csv')}
    a,b=g['REC_PLUS_S2'],g['REC_PLUS_S3']
    assert all(a[k]==b[k] for k in ['common_E_R_sha256','A_keys_sha256','B_keys_sha256','test_endpoints_sha256'])
    for c in rows(D/'fusion_comparison.csv'):
        k=c['metric']
        assert float(c['delta_s3_minus_s2'])==float(b[k])-float(a[k])
    for v in g.values():
        tp,fp,tn,fn=[int(v[x]) for x in ['tp','fp','tn','fn']]
        assert tp+fp+tn+fn==401690
        assert tp/(tp+fp)==float(v['precision']) and fp/(fp+tn)==float(v['fpr'])
        assert abs(2*tp/(2*tp+fp+fn)-float(v['f1']))<1e-15
        assert tp/(tp+fn)==float(v['recall'])
def test_coverage_and_high19():
    detail=rows(D/'event_coverage.csv')
    assert len(detail)==50
    for entry in rows(D/'metrics.csv'):
        key=entry['score']
        rates=[float(e[key+'_rate']) for e in detail if e['high19']=='True']
        assert len(rates)==19 and np.median(rates)==float(entry['high19_median'])
        assert sum(v>=.1 for v in rates)==int(entry['high19_hits'])
    for e in rows(D/'joint_event_breakdown.csv'):
        na,nb,nc,nd=[int(e[k]) for k in ['rec_only','collaboration_only','both','neither']]
        assert na+nb+nc==int(e['union']) and na+nb+nc+nd==int(e['valid_count'])
        assert hit(na+nb+nc,int(e['valid_count']))==(e['hit']=='True')
def test_pair_keys():
    for s in rows(D/'event_summary.csv'):
        pairs=[r for r in rows(D/'event_pairs.csv') if s['base']==r['base'] and s['comparison']==r['comparison']]
        assert len(pairs)==len(set((p['file'],p['event_id']) for p in pairs))==50
        for p in pairs:
            n=int(p['valid_count'])
            assert classify(hit(int(p['base_alarms']),n),hit(int(p['comparison_alarms']),n))==p['category']
        for k in ('BOTH_HIT','LOSS','GAIN','BOTH_MISS'):assert sum(p['category']==k for p in pairs)==int(s[k])
def test_swat_archived_only():
    x=js(D/'swat_details.json')
    assert x['status']=='FAILED' and x['new_score']==False
    assert not any(r['dataset']=='SWaT' for r in rows(D/'metrics.csv'))
    assert all(not x[k] for x in rows(D/'blocked_swat.csv') for k in ('aupr','auroc','threshold','delta_AP'))
    archived=rows(P/'archive_differences.csv')
    review=rows(D/'archive_differences.csv')
    assert len(archived)==len(review)
    for a,b in zip(archived,review):assert all(b[k]==v for k,v in a.items())
def test_no_ridge_or_neural_training():
    for f in (D/'src').glob('*.py'):
        tree=ast.parse(f.read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                assert node.func.attr not in ('fit','partial_fit','fit_ridge','backward','leave_target_out_models','replay_test','train')
def test_no_raw_test_in_inputs():
    inputs=js(D/'input_manifest.json')['files']
    assert not any(Path(k).parent==T and Path(k).name.startswith('test') for k in inputs)
    assert not (D/'test').exists()
def test_original_git_index():
    before=js(D/'git_before.json')
    assert sha(before['index_path'])==before['index_sha256'].lower()
    assert all(before[k]==v for k,v in state().items())
