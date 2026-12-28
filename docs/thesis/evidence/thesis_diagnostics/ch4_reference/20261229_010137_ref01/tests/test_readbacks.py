"""Readback against immutable evidence, no predictions."""
from refcommon import *
import pytest
pytestmark=pytest.mark.skipif(not (D/'hai_metrics.csv').exists(),reason='post-evaluation only')
def read(x):return rows(D/(x+'.csv'))
def test_pairs_and_contact():
    z=read('hai_pair_scan')
    assert len(z)==28 and sum(r['family']=='development_test' for r in z)==15
    assert sum(int(r['exact']) for r in z)==43202
    assert sum(int(r[k]) for k in ['missing','different','ambiguous'] for r in z)==0
    a=loadnp(C/'hai_masks.npz');b=loadnp(C/'hai_shared_rows.npz')
    for i in range(1,6):
        m=a['file']==i
        window=np.lib.stride_tricks.sliding_window_view(b['shared'][b['file']==i],64)
        assert np.array_equal(a['PURGED64'][m],~window.any(1))
        assert np.array_equal(a['EXACT64'][m],~window.all(1))
    assert a['PURGED64'].sum()==358488
def test_purged_ledger():
    a=read('hai_metrics')
    ids={(r['mask'],r['method']):r for r in a if r['file']=='all'}
    assert len(ids)==32*3+2*12
    for name in [k[1] for k in ids if k[0]=='FULL']:
        base=ids['FULL',name]
        for mask in ['EXACT64','PURGED64']:
            r=ids[mask,name]
            assert all(base[k]==r[k] for k in ['tp','fn','recall','threshold','event_hits','high19_hits','positive'])
            assert int(base['n'])-int(r['n'])==int(base['tn'])-int(r['tn'])+int(base['fp'])-int(r['fp'])
            assert all(float(r[k])>=float(base[k]) for k in ['f1','aupr'])
    for name in ['REC','S2','S3','REC+S2','REC+S3','R_cal','R_real','GDN','LSTM-AE','USAD']:
        assert ids['COMMON68',name]['n']=='358480'
        assert ids['COMMON_STATE',name]['valid_events']=='42'
def test_strata_deltas():
    for row in read('hai_persistence'):
        if row['file']!='all':continue
        use=lambda x:all(x[k]==row[k] for k in ['mask','scope','tier'])
        z=[x for x in read('hai_persistence_strata') if use(x) and int(x['weight'])>0]
        delta=sum((int(x['yes_attack'])/int(x['n_attack'])-int(x['yes_normal'])/int(x['n_normal']))*min(int(x['n_normal']),int(x['n_attack'])) for x in z)
        assert abs(delta/int(row['weight'])-float(row['delta']))<1e-12
        loo=[float(x['delta']) for x in read('hai_persistence_loo') if use(x)]
        assert len(loo)==50 and min(loo)==float(row['loo_min']) and max(loo)==float(row['loo_max'])
def test_cap_hashes_and_counts():
    for d in ['hai','swat']:
        limit=np.asarray(js(D/'normal_freeze.json')['datasets'][d]['limits'])
        with np.load(F/f'cache/{d}_verified.npz') as e:
            err=e['r'].astype('f8');s=e['R']
            for j,v in enumerate(limit):
                if v>0:np.minimum(err[:,j],v,out=err[:,j])
            score=err.mean(axis=1)
        with np.load(O/f'thesis_stability/{d}/rec/seed_1/test_raw_scores.npz') as fd:y=fd['label']
        expected=next(k for k in read('cap_cost') if k['dataset']==d)
        assert ah(score)==expected['score_hash'] and ah(s)==expected['raw_hash']
        for r in read('cap_metrics'):
            if r['dataset']!=d or r['file']!='all' or r['mask']!='FULL':continue
            flag=(s if r['method']=='R' else score)>float(r['threshold'])
            assert (int(r['tp']),int(r['fp']))==(int(flag[y==1].sum()),int(flag[y==0].sum()))
def test_swat_partition():
    units=read('swat_attribution')
    assert len(units)==58*3*4
    for r in units:
        assert int(r['remaining_n'])+int(r['necessary_n'])==int(r['original_n'])
        assert int(r['necessary_only_n'])+int(r['sufficient_only_n'])+int(r['necessary_and_sufficient_n'])+int(r['neither_n'])==int(r['n'])
        assert r['remaining_n']==r['independent_remaining_n'] and r['threshold_disagreement_n']=='0'
    hourly=read('swat_hourly')
    for r in read('swat_distributions'):
        if r['segment']=='all' or r['unit'] not in ['P2','AIT201','AIT402','AIT501']:continue
        c=[v for v in hourly if all(r[k]==v[k] for k in ['segment','source','unit','cohort'])]
        assert len(c)>0 and all(sum(int(v[k]) for v in c)==int(r[k]) for k in ['n','over_threshold_n'])
def test_all_events_and_steps():
    for pre in ['hai','cap']:
        rows1=read(pre+'_events')
        by=collections.defaultdict(list)
        for e in rows1:
            n=int(e['valid_n']);a=int(e['alarms'])
            assert 0<=a<=n and (int(e['original_n'])==n+int(e['removed_n']))
            assert e['hit']==(str(10*a>=n) if n else '') and (not a)==(e['delay_seconds']=='')
            by[e['dataset'],e['mask'],e['method']].append(e)
        for t in read(pre+'_metrics'):
            if t['file']!='all':continue
            z=by[t['dataset'],t['mask'],t['method']]
            assert len(z)==int(t['event_total'])
            assert sum(e['hit']=='True' for e in z)==int(t['event_hits'])
            assert sum(e['hit']!='' for e in z)==int(t['valid_events'])
            assert abs(np.mean([float(e['rate']) for e in z if e['rate']])-float(t['mean_coverage']))<1e-14
    for r in read('cap_steps'):
        for m in ['fp','tp']:assert int(r['delta_'+m])==int(r[m+'_added'])-int(r[m+'_removed'])
