"""Readback from sealed flags, label vector and old event bounds. No score evaluation calls."""
from pair_base import *
from fractions import Fraction
from sklearn.metrics import average_precision_score
def arrsha(x):return digest(np.ascontiguousarray(x).view(np.uint8))
def value(rows,**args):return one(rows,**args)
def run():
    cfg=confirmed();ev=js(R/'evaluation.json');lock=js(R/'scores_lock.json')
    assert ev['script']==sha(R/'evaluate_pair.py') and ev['score_lock']==sha(R/'scores_lock.json')
    assert lock['normal']==sha(R/'normal_lock.json') and js(R/'normal_lock.json')['test_sha']==sha(R/'logs/synthetic.txt')
    verify_local(ev['tables']);assert ev['upper_file']==sha(R/'upper_bound.json')
    audit={};counts=0
    for d in DS:
        verify_local(lock['datasets'][d]['files'])
        verify(R/d/'normal/freeze.npz',lock['datasets'][d]['freeze'])
        def collect(k):return [r for r in csvrows(R/(k+'.csv')) if r['dataset']==d]
        def archive(tail):return P/next(k for k in cfg['evaluation_dependencies'] if k.endswith(tail))
        meta=ev['datasets'][d];n=meta['n']
        with np.load(archive('/cache/'+d+'_scores.npz'),allow_pickle=False) as z:idx=z['endpoint']
        with np.load(archive('/shared_predictions_'+d+'.npz'),allow_pickle=False) as z:y=z['label'][idx].astype(bool)
        assert arrsha(y)==meta['labels']
        key=p.load(G/d/'pred/keys.npz');starts=key['starts']
        assert n==len(y) and arrsha(np.column_stack([key[k] for k in p.r.KEYS]))==meta['keys']
        history=[q for q in csvrows(G/'events.csv') if q['dataset']==d and q['method']==ST]
        original={q['event_id']:q for q in history}
        keep=np.ones(n,bool)
        if d=='swat':
            v=original['28'];keep[int(v['start_in_kept']):int(v['stop_in_kept'])]=False
        flags=p.load(R/d/'pred/fixed.npz')
        scores={}
        for m in METHODS:
            with np.load((G if m==ST else R)/d/'pred'/(m+'.npz'),allow_pickle=False) as z:flags[m]=z['flag'];scores[m]=z['score']
        assert np.array_equal(flags[ST],flags['stage']) and np.array_equal(flags['r']|flags['j'],flags[ST])
        assert (flags['live']<=flags[ST]).all() and (flags[ST]<=flags['raw']).all()
        events=collect('events')+collect('fixed_events')
        for row in events:
            f=flags[row['method']];o=original[row['event_id']]
            i,j=int(o['start_in_kept']),int(o['stop_in_kept'])
            assert i==int(row['start_in_kept']) and j==int(row['stop_in_kept'])
            mid=(i+j)//2;num=int(f[i:j].sum())
            assert int(row['alarms'])==num and int(row['second_alarms'])==int(f[mid:j].sum()) and row['hit']==str(num*10>=j-i)
            lo=max(i-(j-i),0);cuts=np.flatnonzero(starts[lo+1:i+1]|y[lo:i])
            if len(cuts):lo+=int(cuts[-1])+1
            assert i-lo==int(row['pre_normal_n'])
            if lo<i:
                assert int(row['pre_alarms'])==int(f[lo:i].sum()) and float(row['pre_rate'])==float(f[lo:i].mean())
                assert row['already_on']==str(bool(f[i-1] and f[i])) and row['pre_last_alarm']==str(bool(f[i-1])) and row['pre_all']==str(bool(f[lo:i].all()))
            else:assert all(row[k]=='NA' for k in ['pre_alarms','pre_rate','already_on','pre_all','pre_last_alarm'])
        for row in collect('metrics')+collect('fixed')+(collect('swat_no28') if d=='swat' else []):
            m=row['method'];f=flags[m];minus=row['mask']=='EXCLUDE_28';sel=keep if minus else np.ones(n,bool)
            tp,fp,fn,tn=[int(l[sel].sum()) for l in (y&f,~y&f,y&~f,~y&~f)]
            assert [int(row[k]) for k in ['TP','FP','FN','TN']]==[tp,fp,fn,tn]
            assert [float(row[k]) for k in ['recall','FPR','F1']]==[tp/(tp+fn),fp/(fp+tn),2*tp/(2*tp+fp+fn)]
            if m in scores:
                assert np.array_equal(scores[m]>float(row['tau']),f)
                assert float(row['AP'])==float(average_precision_score(y[sel],scores[m][sel]))
            arr=[v for v in events if v['method']==m and not (minus and v['event_id']=='28')]
            assert int(row['hits'])==sum(v['hit']=='True' for v in arr)
            for a,b,k in [('alarms','endpoints','avg_coverage'),('second_alarms','second_n','second_coverage')]:
                assert float(row[k])==float(sum(Fraction(int(v[a]),int(v[b])) for v in arr)/len(arr))
            counts+=1
        for row in collect('pairs')+collect('fixed_increments'):
            l,h=flags[row['left']],flags[row['right']]
            sel=keep if row['mask']=='EXCLUDE_28' else np.ones(n,bool)
            d1=l.astype(int)-h.astype(int)
            assert int(row['delta_TP'])==d1[y&sel].sum() and int(row['delta_FP'])==d1[~y&sel].sum()
            sec=0;new=set();lost=set()
            for id0,v in original.items():
                i,j=int(v['start_in_kept']),int(v['stop_in_kept'])
                if not sel[i]:continue
                a,b=int(l[i:j].sum())*10>=j-i,int(h[i:j].sum())*10>=j-i
                if a and not b:new.add(id0)
                if b and not a:lost.add(id0)
                mid=(i+j)//2;sec+=d1[mid:j][y[mid:j]].sum()
            assert new==set(row['new'].split()) and lost==set(row['lost'].split()) and sec==int(row['delta_second_TP'])
            if row['mask']!='EXCLUDE_28':
                assert new=={v['event_id'] for v in collect('new_hits') if v['boundary']==row['boundary'] and v['relative_to']==row['right']}
        if d=='swat':
            with np.load(G/d/'pred/MAIN.npz',allow_pickle=False) as z:both=z['flag']|flags[ST]
            upper=js(R/'upper_bound.json');measures=[];hist=[];missing=[]
            for u in collect('upper_events'):
                o=original[u['event_id']];a=int(o['start_in_kept']);b=int(o['stop_in_kept'])
                c=int(both[a:b].sum());assert c==int(u['union'])
                measures.append(Fraction(c,b-a));hist.append(Fraction(int(u['historical_alarms']),b-a))
                if u['required']=='True' and 10*c<b-a:missing.append(u['event_id'])
            assert sum(measures)/36==Fraction(upper['exact'])<Fraction(upper['reference_exact'])==sum(hist)/36
            assert missing==upper['missing'].split()
        audit[d]=dict(endpoints=n,alarm_event_rows=len(events),all_prewindows=True,metrics_exact=True,delta_exact=True,threshold_exact=True)
    assert counts==24
    save('readback.json',dict(at=now(),status='PASS',datasets=audit,table_metrics_checked=counts,unions_exact=True,evaluation=sha(R/'evaluation.json'),program=sha(Path(__file__))))
    print(audit,counts)
if __name__=='__main__':execute(run)
