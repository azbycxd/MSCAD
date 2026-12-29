"""Evaluate only existing sealed scores and alarms. Never call a score or state updater."""
from pair_base import *
from fractions import Fraction
from collections import defaultdict
import time
tables=defaultdict(list)
def add(k,**attrs):
    tables[k].append(attrs)
def evidence():
    cfg=confirmed()
    blind=js(R/'scores_lock.json');norm=js(R/'normal_lock.json')
    assert blind['normal']==sha(R/'normal_lock.json') and norm['protocol']==sha(R/'protocol.json')
    assert not blind['label_access'] and not norm['test_data_access']
    assert js(R/'adapter_lock.json')['runner']==sha(R/'run_pair_v2.py')
    for d in DS:
        br=blind['datasets'][d];assert br['status']=='PASS' and br['start']>=norm['at']
        assert br['freeze']==norm['datasets'][d]['freeze']
        verify(R/d/'normal/freeze.npz',br['freeze'])
        verify_local(br['files'])
    allcheck(cfg)
    return cfg
def ident(items):return he.ids(set(items))
def equal_rows(q,old,fields):
    for k in fields:
        assert str(q[k])==old[k],(k,q[k],old[k])
def verify_event_archive(path,d,m,ev):
    rows=[x for x in csvrows(path) if x['dataset']==d and x['method']==m]
    assert len(ev)==len(rows)
    for q,x in zip(ev,rows):equal_rows(q,x,[k for k in x if k!='nature'])
def newly(d,family,comp,ev,refset):
    for e in ev:
        if e['hit'] and e['event_id'] not in refset:
            add('new_hits',dataset=d,boundary=family,relative_to=comp,**{k:e[k] for k in ('event_id','endpoints','alarms','second_alarms','pre_normal_n','pre_alarms','pre_rate','pre_last_alarm','already_on','pre_all','delay_s')})
def delta_rows(d,mask,bind,vs,ev,left,right,f,y,metrics,sel):
    # Aligned flags retain the original order. The event ledger always uses full-context prewindows.
    pairs={k:[a for a in ev[k] if sel[a['start_in_kept']]] for k in [left,right]}
    flags={k:f[k][sel] for k in pairs}
    result=he.delta(bind,left,right,metrics,pairs,flags,y[sel])
    second_pos=second_neg=0
    for x,b in zip(pairs[left],pairs[right]):
        assert (x['event_id'],x['endpoints'])==(b['event_id'],b['endpoints'])
        start,stop=x['start_in_kept'],x['stop_in_kept']
        assert sel[start:stop].all()
        tail=slice(start+(stop-start)//2,stop)
        inc=int((y[tail]&f[left][tail]&~f[right][tail]).sum())
        dec=int((y[tail]&~f[left][tail]&f[right][tail]).sum())
        second_pos+=inc;second_neg+=dec
        if mask!='EXCLUDE_28':
            add('event_pairs',dataset=d,boundary=bind,left=left,right=right,comparison=vs,event_id=x['event_id'],n=x['endpoints'],second_n=x['second_n'],
                stage_alarms=x['alarms'],other_alarms=b['alarms'],stage_hit=x['hit'],other_hit=b['hit'],
                change='new' if x['hit'] and not b['hit'] else 'lost' if b['hit'] and not x['hit'] else 'retained' if x['hit'] else 'neither',
                stage_coverage=x['coverage'],other_coverage=b['coverage'],delta_coverage=x['coverage']-b['coverage'],
                stage_second=x['second_alarms'],other_second=b['second_alarms'],delta_second=x['second_coverage']-b['second_coverage'],added_second_TP=inc,removed_second_TP=dec,
                pre_n=x['pre_normal_n'],pre_rate=x['pre_rate'],pre_last_alarm=x['pre_last_alarm'],already_on=x['already_on'],pre_all=x['pre_all'],in_minus28=d=='swat' and x['event_id']!='28')
    if mask!='EXCLUDE_28':newly(d,bind,right,pairs[left],he.hits(pairs[right]))
    row=dict(mask=mask,comparison=vs,**result,second_TP_added=second_pos,second_TP_removed=second_neg,delta_second_TP=second_pos-second_neg)
    if bind=='STAGE_cuts':
        assert row['removed_TP']==row['removed_FP']==0 and not row['lost']
        assert row['delta_TP']==int((sel&y&f[left]&~f[right]).sum()) and row['delta_FP']==int((sel&~y&f[left]&~f[right]).sum())
        a=f[left]&~f[right]
        if right=='r':assert np.array_equal(a,f['j']&~f['r'])
        if right=='j':assert np.array_equal(a,f['r']&~f['j'])
        add('fixed_increments',**row)
    else:add('pairs',**row)
def read_original(d,t,m,y,data,intervals,st):
    o=p.load(G/d/'pred'/(m+'.npz'))
    assert o['method'].item()==m and o['dataset'].item()==d
    flag=o['flag'];s=o['score']
    assert flag.dtype==bool and s.shape==flag.shape==y.shape and np.all(np.isfinite(s))
    assert np.array_equal(flag,s>st[m+'_tau']) and np.array_equal(flag,(o['routes']>st[m+'_cuts']).any(1))
    ev=ge.events(d,m,data,intervals,flag,t,y)
    verify_event_archive(G/'events.csv',d,m,ev)
    return flag,s,ev
def dataset(d,cfg):
    started=now();gt=js(G/'test_binding.json')['datasets'][d]
    old=G/d;new=R/d
    t=p.load(old/'pred/keys.npz');t2=p.load(new/'pred/keys.npz')
    assert t.keys()==t2.keys() and all(np.array_equal(v,t2[k]) for k,v in t.items())
    assert t['dataset'].item()==d and t['schema'].item()==p.r.SCHEMA
    assert ge.arrsha(np.column_stack([t[k] for k in p.r.KEYS]))==gt['keys_sha']
    assert np.array_equal(p.g.key_starts(*(t[k] for k in p.r.KEYS)),t['starts'])
    assert list(np.flatnonzero(t['starts']))==[s['start'] for s in gt['segments']]
    assert len(np.unique(t['sec']))==gt['n'] and gt['keys_unique']
    st=p.load(old/'states/state.npz');fr=p.load(new/'normal/freeze.npz')
    for a in (st,fr):p.r.verify_map(t,a)
    for k in ['mu']+[k for k in st if k.startswith('STAGE_')]:assert np.array_equal(st[k],fr[k])
    for k in ['c','upper','edge']:assert np.array_equal(st['ps_'+k],fr[k])
    mask0='PURGED64' if d=='hai' else 'FULL'
    # The verified archive reader enforces the original label digest and the purged endpoint sequence.
    _,_,data,y,intervals=ge.ce.get_ground_truth(d)
    label_sha=ge.arrsha(y)
    assert label_sha==js(H/'evaluation_checks.json')['labels'][d]==js(G/'evaluation.json')['data'][d]['label_sha']
    assert ge.arrsha(data['endpoint'])==gt['keys_kept']
    for a,b in [('file','seg'),('idx','row'),('time','sec')]:assert np.array_equal(data[a],t[b])
    assert len(y)==gt['n'] and y.dtype==np.bool_
    assert (len(y),int(y.sum()),int((~y).sum()),len(intervals))==((358488,8947,349541,50) if d=='hai' else (449793,54621,395172,36))
    hist='stage_REC' if d=='hai' else 'S3_constant'
    ha=data[hist+'_alarm']
    assert ge.arrsha(ha)==gt['historical'][hist]['flag']
    hist_ev=ge.events(d,hist,data,intervals,ha,t,y)
    verify_event_archive(H/'events.csv',d,hist,hist_ev)
    ref=he.hits(hist_ev);refmean=he.mean_e(hist_ev)
    assert len(ref)==(45 if d=='hai' else 31)
    f={};ev={};sc={}
    f[ST],sc[ST],ev[ST]=read_original(d,t,ST,y,data,intervals,st)
    basehits=he.hits(ev[ST]);cov=he.mean_e(ev[ST])
    newhits=basehits-ref;lost=ref-basehits
    newly(d,'historical',hist,ev[ST],ref)
    ledger=dict(reference=hist,retained=ident(basehits&ref),retained_n=len(basehits&ref),new=ident(newhits),lost=ident(lost),historical_coverage=float(refmean),historical_exact=str(refmean),stage_coverage=float(cov),stage_exact=str(cov))
    upper=None
    if d=='swat':
        # This branch depends exclusively on historical, same-key, original alarms.
        main,_,main_ev=read_original(d,t,'MAIN',y,data,intervals,st)
        union=main|f[ST]
        ue=ge.events(d,'UPPER_BOUND_ONLY',data,intervals,union,t,y)
        uh=he.hits(ue);um=he.mean_e(ue)
        assert he.hits(main_ev)|basehits<=uh and len(ue)==36
        for a,b,c,h in zip(main_ev,ev[ST],ue,hist_ev):
            assert len({x['event_id'] for x in (a,b,c,h)})==1
            assert max(a['alarms'],b['alarms'])<=c['alarms']<=a['alarms']+b['alarms']
            add('upper_events',dataset=d,event_id=a['event_id'],n=a['endpoints'],min_hits=(a['endpoints']+9)//10,required=h['hit'],historical_alarms=h['alarms'],main=a['alarms'],stage=b['alarms'],overlap=a['alarms']+b['alarms']-c['alarms'],union=c['alarms'],hit=c['hit'],coverage=c['coverage'],missing_required=h['hit'] and not c['hit'])
        upper=dict(dataset=d,role='UPPER_BOUND_ONLY',source='original MAIN | STAGE, same verified keys',hits=len(uh),total=36,hit_ids=ident(uh),required_covered=len(uh&ref),required=31,missing=ident(ref-uh),coverage=float(um),exact=str(um),reference=float(refmean),reference_exact=str(refmean),covers_ids=ref<=uh,covers_mean=um>=refmean,conclusion='EXCLUDED' if not (ref<=uh and um>=refmean) else 'NOT_EXCLUDED',keys=gt['keys_sha'])
    for m in METHODS[1:]:
        z=p.load(new/'pred'/(m+'.npz'))
        assert z['dataset'].item()==d and z['method'].item()==m
        f[m],sc[m]=z['flag'],z['score']
        assert np.array_equal(sc[m]>fr[m+'_tau'],f[m]) and f[m].dtype==bool
        assert f[m].shape==y.shape==sc[m].shape and np.isfinite(sc[m]).all()
        ev[m]=ge.events(d,m,data,intervals,f[m],t,y)
    fx=p.load(new/'pred/fixed.npz')
    assert set(fx)==set('live stage raw r j'.split()) and all(v.shape==y.shape and v.dtype==bool for v in fx.values())
    assert np.array_equal(fx['stage'],f[ST]) and np.array_equal(fx['j']|fx['r'],f[ST])
    assert not (fx['live']&~fx['stage']).any() and not (fx['stage']&~fx['raw']).any()
    fe={m:ge.events(d,m,data,intervals,v,t,y) for m,v in fx.items()}
    for m in METHODS:tables['events'].extend(ev[m])
    for m in fx:tables['fixed_events'].extend(fe[m])
    for i,v in enumerate(ev[ST]):
        a,b=v['start_in_kept'],v['stop_in_kept']
        for e in [x[i] for x in [*ev.values(),*fe.values()]]:
            assert e['event_id']==v['event_id'] and e['hit']==(10*e['alarms']>=b-a)
            assert e['second_n']==(b-a+1)//2
            assert e['pre_normal_n']==v['pre_normal_n']
        add('retention',dataset=d,historical=hist,event_id=v['event_id'],n=b-a,history_alarms=hist_ev[i]['alarms'],history_hit=hist_ev[i]['hit'],stage_alarms=v['alarms'],stage_hit=v['hit'],change='new' if v['event_id'] in newhits else 'lost' if v['event_id'] in lost else 'retained' if v['hit'] else 'neither',pre_n=v['pre_normal_n'],pre_rate=v['pre_rate'],already_on=v['already_on'])
    selections={mask0:np.ones(len(y),bool)}
    if d=='swat':
        e=one(ev[ST],event_id='28');sel=selections[mask0].copy()
        sel[e['start_in_kept']:e['stop_in_kept']]=False
        assert all(sel[e['start_in_kept']:e['stop_in_kept']].all() for e in ev[ST] if e['event_id']!='28')
        selections['EXCLUDE_28']=sel
    else:
        e=one(ev[ST],event_id='T2-E20')
        assert (e['alarms'],e['endpoints'])==(16,119)
        ledger['T2-E20']={k:e[k] for k in ('alarms','endpoints','hit','pre_normal_n','pre_rate','already_on')}
    for mask,sel in selections.items():
        metrics={};fm={}
        for flag,ledger0,store in [(f,ev,metrics),(fx,fe,fm)]:
            for m in flag:
                rows=[e for e in ledger0[m] if mask!='EXCLUDE_28' or e['event_id']!='28']
                q=he.rates(d,m,y[sel],flag[m][sel],rows)
                q.update(mask=mask)
                if flag is f:
                    q.update(**he.ranking(y[sel],sc[m][sel]))
                    q.update({k:fr[m+'_'+k].item() for k in ['tau','n_b','b_gt','b_eq','saturated']})
                    q['B_rate']=q['b_gt']/q['n_b']
                    q['role']='REPRODUCED' if m==ST else 'MATCHED_ABLATION'
                    if m==ST:
                        saved=one(csvrows(G/('metrics.csv' if mask==mask0 else 'swat_no28.csv')),dataset=d,method=ST)
                        equal_rows(q,saved,q.keys()&saved.keys())
                    add('metrics' if mask==mask0 else 'swat_no28',**q)
                else:
                    q.update(boundary='STAGE_cuts',hit_ids=ident(he.hits(rows)))
                    add('fixed',**q)
                store[m]=q
        if mask==mask0:
            v=metrics[ST]
            if d=='hai':
                gates=dict(hits_gt45=v['hits']>45,retains_45=ref<=basehits,TP_ge5389=v['TP']>=5389,FP_le4203=v['FP']<=4203)
            else:
                gates=dict(FP_lt40929=v['FP']<40929,retains_31=ref<=basehits,mean_ge_reference=cov>=refmean)
            ledger.update(gates=gates,pass_all=all(gates.values()))
        for comp,m in [('protection',LIVE),('joint_path',REC)]:
            delta_rows(d,mask,'own_B',comp,ev,ST,m,f,y,metrics,sel)
        for comp,m in [('protected_extra','live'),('joint_only','r'),('rec_only','j')]:
            delta_rows(d,mask,'STAGE_cuts',comp,fe,'stage',m,fx,y,fm,sel)
        for k in ('TP','FP','hits','avg_coverage','second_coverage'):
            assert metrics[ST][k]==fm['stage'][k]
    return dict(started=started,finished=now(),keys=gt['keys_sha'],labels=label_sha,segments=[a['start'] for a in gt['segments']],n=len(y),events=len(ev[ST]),stage_reference=ledger,upper=upper,exact_history=True,exact_stage=True,nested=True,r_or_j=True,events_rechecked=True)
def evaluate():
    global ge,he
    cfg=evidence()
    sys.path[1:1]=[str(G/'src'),str(G/'attempt02')]
    import evaluate_guard as ge
    he=ge.he
    assert ge.R==G and ge.H==H and ge.g is p.g and ge.run is p.r
    assert Path(ge.__file__)==G/'attempt02/evaluate_guard.py' and Path(he.__file__)==H/'src/evaluate_shift.py'
    print('Verified dependencies. GUARD reader and evaluator bound.',flush=True)
    records={}
    for d in DS:
        records[d]=dataset(d,cfg)
        print(d,records[d]['stage_reference']['gates'],flush=True)
    assert len(tables['metrics'])==6 and len(tables['events'])==258 and len(tables['event_pairs'])==430 and len(tables['fixed_events'])==430
    assert len(tables['upper_events'])==36 and len(tables['retention'])==86
    assert len(tables['fixed_increments'])==9 and len(tables['pairs'])==6 and len(tables['swat_no28'])==3
    for name,rows in tables.items():tab(name+'.csv',rows)
    save('upper_bound.json',records['swat']['upper'])
    save('evaluation.json',dict(at=now(),script=sha(Path(__file__)),score_lock=sha(R/'scores_lock.json'),datasets=records,tables=local(R.glob('*.csv')),upper_file=sha(R/'upper_bound.json'),git=check_git()))
if __name__=='__main__':execute(evaluate)
