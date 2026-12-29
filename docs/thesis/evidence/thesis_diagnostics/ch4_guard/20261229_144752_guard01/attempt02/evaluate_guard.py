"""Evaluation only from saved scores. No state changes driven by labels."""
from gbase import *
from fractions import Fraction
from collections import Counter
from verify_guard_v2 import arrays, offsets,raw_cols
def prevwin(i,n,t,y):
    lo=i
    while lo>max(i-n,0) and not t['starts'][lo] and not y[lo-1]:lo-=1
    return lo
def events(ds,name,data,intervals,flag,t,y):
    ev=he.event_table(ds,name,data,intervals,flag)
    for r in ev:
        a,b=r['start_in_kept'],r['stop_in_kept']
        lo=prevwin(a,b-a,t,y)
        assert not y[lo:a].any()
        n=a-lo;num=int(flag[lo:a].sum())
        r.update(pre_normal_n=n,pre_alarms=num if n else 'NA',pre_rate=num/n if n else 'NA',
            pre_last_alarm=bool(flag[a-1]) if n else 'NA',pre_all=bool(flag[lo:a].all()) if n else 'NA',
            already_on=bool(flag[a] and flag[a-1]) if n else 'NA',TP_inside=int((flag[a:b]&y[a:b]).sum()),start_second=int(t['sec'][a]),stop_second_inclusive=int(t['sec'][b-1]))
    return ev
def sortid(z):return he.ids(z)
def getpairs(ds,met,ev,history,oldhits):
    rr=[];a=met['MAIN'];h0=he.hits(ev['MAIN'])
    for m,b in {**met,**history}.items():
        if m=='MAIN':continue
        h1=he.hits(ev[m]) if m in ev else oldhits[m]
        row=dict(dataset=ds,left='MAIN',right=m,source='new' if m in ev else 'history',retained=len(h0&h1),new=sortid(h0-h1),lost=sortid(h1-h0))
        for k in ['AP','AUROC','TP','FP','hits','F1','FPR','precision','recall','avg_coverage','second_coverage']:
            if k in b:row['delta_'+k]=a[k]-b[k]
        rr.append(row)
    return rr
def history(ds,y,intervals,data,t):
    old={};hits={};repro=[]
    for m in ['stage_REC','S3_constant','S3_joint']:
        x=one(take(H/'metrics.csv',dataset=ds,method=m))
        el=take(H/'events.csv',dataset=ds,method=m)
        k=m if m!='S3_joint' else 'SHIFT-01'
        old[k]={key:float(x[key]) for key in ['AP','AUROC','F1','precision','recall','FPR','avg_coverage','second_coverage']}
        old[k].update({key:int(x[key]) for key in ['TP','FP','hits']})
        hits[k]={e['event_id'] for e in el if e['hit']=='True'}
        assert len(hits[k])==old[k]['hits']
        if m=='S3_joint':
            assert (old[k]['TP'],old[k]['FP'],old[k]['hits'])==((6306,3313,47) if ds=='hai' else (39331,47417,20))
            continue
        flag=data[m+'_alarm']
        saved=read(R/'test_binding.json')['datasets'][ds]['historical'][m]
        eq(arrsha(flag),saved['flag'],'historical alarms');eq(arrsha(data[m]),saved['score'],'historical scores')
        evt=he.event_table(ds,m,data,intervals,flag)
        rec=he.rates(ds,m,y,flag,evt)
        st=prior(ds)['method'][m]
        rec.update(**he.ranking(y,data[m]),threshold=st['tau'],B_alarms=st['B_alarms'],B_n=st['B_n'],B_rate=st['B_rate'])
        repro.append(he.check_c(ds,m,rec,evt))
        for key,value in old[k].items():near(rec[key],value,key)
        assert hits[k]==he.hits(evt)
        if m=='S3_constant':
            assert (rec['TP'],rec['FP'],rec['hits'])==((6582,3859,47) if ds=='hai' else (50965,317803,31))
            exact=he.mean_e(evt)
    attrs=dict(dataset=ds,mask='PURGED64' if ds=='hai' else 'FULL',method='cap')
    b=one(take(ce.K/'cap_metrics.csv',file='all',**attrs))
    e=take(ce.K/'cap_events.csv',**attrs)
    old['cap']=dict(AP=float(b['aupr']),AUROC=float(b['auroc']),TP=int(b['tp']),FP=int(b['fp']),hits=int(b['event_hits']),F1=float(b['f1']),FPR=float(b['fpr']),precision=float(b['precision']),recall=float(b['recall']),avg_coverage=float(b['mean_coverage']))
    hits['cap']={r['event_id'] for r in e if r['hit']=='True'}
    assert len(hits['cap'])==old['cap']['hits'] and len(e)==len(intervals)
    for r in e:
        e0=one([v for v in intervals if str(v['id'])==r['event_id']])
        assert int(r['valid_n'])==e0['end']-e0['start'] and (int(r['alarms'])*10>=int(r['valid_n']))==(r['hit']=='True')
    assert old['cap']['FP']==(4895 if ds=='hai' else 40929)
    return old,hits,repro,exact
def runs_fp(t,mask):
    sel=np.flatnonzero(mask)
    if not len(sel):return []
    a=np.flatnonzero(np.r_[True,(np.diff(sel)!=1)|t['starts'][sel[1:]]])
    end=np.r_[a[1:],len(sel)]
    return [(int(sel[i]),int(sel[j-1])+1) for i,j in zip(a,end)]
def risk(ds,t,st,pred,mask):
    rr=runs_fp(t,mask);rr.sort(key=lambda x:x[0]-x[1])
    if not rr:return dict(runs=0,longest=0,major=[]),[]
    lo,hi=rr[0]
    tr=npz(pred/'block_end.npz')
    ix=offsets(t,tr)[lo:hi]
    assert np.all(ix>=0)
    x=g.pack(t['r'][lo:hi],t['d3'][lo:hi],st['mu'],t['target'],t['group'])
    main=np.maximum(0.,x-tr['used_next'][ix]);live=np.maximum(0.,x-tr['live'][ix])
    delta=main-live
    assert np.all(delta>=0.)
    with np.load(pred/'MAIN.npz') as f:v=f['routes'][lo:hi]>st['MAIN_cuts']
    assert np.all(v.any(1))
    group=t['group'];target=t['target'];ng=len(np.unique(group));c=len(group)
    cols=np.r_[t['names'],t['names'][target]];assigned=np.r_[group,group[target]]
    detail=[]
    for i,grp in enumerate(np.unique(group)):
        size=int((group==grp).sum())
        for j in np.flatnonzero(assigned==grp):
            on=(v[:,i]|v[:,ng+i]) if j<c else v[:,ng+i]
            impact=delta[:,j]*on/size
            if impact.sum()>0:
                detail.append(dict(dataset=ds,group=int(grp),stream='REC' if j<c else 'S3',name=str(cols[j]),positive_n=int((impact>0).sum()),sum_added=float(impact.sum()),mean_per_second=float(impact.mean())))
    detail.sort(key=lambda z:-z['sum_added'])
    return dict(runs=len(rr),longest=hi-lo,start=lo,stop=hi,segment=int(t['seg'][lo]),row0=int(t['row'][lo]),row1=int(t['row'][hi-1]),start_sec=int(t['sec'][lo]),end_sec=int(t['sec'][hi-1]),major=detail[:5]),detail
def event_delta(ds,le,y,f):
    changes=[]
    for j,main in enumerate(le['main']):
        live=le['live'][j];raw=le['raw'][j]
        a=main['start_in_kept'];b=main['stop_in_kept'];tail=a+(b-a)//2
        diff=f['main']&~f['live']
        add=int((diff[a:b]&y[a:b]).sum())
        sec=int((diff[tail:b]&y[tail:b]).sum())
        assert main['alarms']-live['alarms']==int(diff[a:b].sum())
        assert main['second_alarms']-live['second_alarms']==int(diff[tail:b].sum())
        v=dict(dataset=ds,event_id=main['event_id'],n=b-a,raw_alarms=raw['alarms'],raw_hit=raw['hit'],live_alarms=live['alarms'],main_alarms=main['alarms'],main_hit=main['hit'],
           new_hit=main['hit'] and not live['hit'],extra_TP=add,second_n=b-tail,second_extra_TP=sec,
           delta_second_coverage=main['second_coverage']-live['second_coverage'],pre_n=main['pre_normal_n'],pre_rate=main['pre_rate'],pre_last_alarm=main['pre_last_alarm'],
           no_main_alarm=main['alarms']==0,no_raw_alarm=raw['alarms']==0,unreachable_at_cut=not raw['hit'])
        for key in ('rec_route','joint_route'):
            v[key+'_alarms']=le[key][j]['alarms'];v[key+'_hit']=le[key][j]['hit']
        for k,w in [('only_rec',f['rec_route']&~f['joint_route']),('only_joint',f['joint_route']&~f['rec_route']),('both',f['joint_route']&f['rec_route'])]:
            v[k]=int(w[a:b].sum())
        assert v['only_rec']+v['only_joint']+v['both']==v['main_alarms']
        changes.append(v)
    return changes
def evaluate():
    sc=scored();guard=gitcheck()
    check=read(R/'attempt02/checks.json')
    assert check['score_lock']==sha(R/'scores_lock.json') and check['verify_code']==sha(R/'attempt02/verify_guard_v2.py')
    allrows=[];events0=[];pairs=[];historical=[];locked=[];locked_events=[];increments=[];support=[];sens=[];risks=[];repros=[]
    findings={}
    for ds in dslist:
        st,t,pred=arrays(ds)
        _,_,data,y,intervals=ce.get_ground_truth(ds)
        eq(arrsha(y),read(H/'evaluation_checks.json')['labels'][ds],'labels')
        eq(arrsha(data['endpoint']),read(R/'test_binding.json')['datasets'][ds]['keys_kept'],'keys')
        for a,b in [('file','seg'),('idx','row'),('time','sec')]:eq(data[a],t[b],'C test '+a)
        old,oh,repro,exact=history(ds,y,intervals,data,t)
        historical.extend([dict(dataset=ds,method=k,**v) for k,v in old.items()]);repros.extend(repro)
        flag={};met={};ev={}
        for name in g.ROWS:
            a=npz(pred/(name+'.npz'))
            s=a['score'];fa=a['flag'];flag[name]=fa
            eq(s>st[name+'_tau'],fa,'threshold after binding')
            ev[name]=events(ds,name,data,intervals,fa,t,y)
            m=he.rates(ds,name,y,fa,ev[name])
            m.update(**he.ranking(y,s),**he.fp_runs(t,fa&~y),mask='PURGED64' if ds=='hai' else 'FULL')
            m.update({k:st[name+'_'+k].item() for k in ['tau','n_b','b_gt','b_eq','saturated']})
            c=check['datasets'][ds]['methods'][name]
            m.update(B_rate=m['b_gt']/m['n_b'],test_equal=c['equal'],test_saturated=c['saturated'],saturation_rate=c['saturated']/len(y))
            met[name]=m;allrows.append(m);events0.extend(ev[name])
            print(ds,name,m['TP'],m['FP'],m['hits'],m['AP'],m['avg_coverage'],flush=True)
            if ds=='swat':
                e=one([x for x in ev[name] if x['event_id']=='28'])
                keep=np.ones(len(y),bool);keep[e['start_in_kept']:e['stop_in_kept']]=False
                subset=[x for x in ev[name] if x['event_id']!='28']
                assert all(keep[x['start_in_kept']:x['stop_in_kept']].all() for x in subset)
                sens.append(dict(excluded='28',removed=int((~keep).sum()),**he.rates(ds,name,y[keep],fa[keep],subset),**he.ranking(y[keep],s[keep])))
        pairs.extend(getpairs(ds,met,ev,old,oh))
        f=npz(pred/'locked.npz');le={};lm={}
        for k in g.LOCKED:
            le[k]=events(ds,k,data,intervals,f[k],t,y)
            lm[k]=he.rates(ds,k,y,f[k],le[k])
            lm[k].update(**he.fp_runs(t,f[k]&~y),boundary='MAIN_cuts',new_vs_live=sortid(he.hits(le[k])-he.hits(le['live'])) if 'live' in le else '',hit_ids=sortid(he.hits(le[k])))
            locked.append(lm[k]);locked_events.extend(le[k])
        eq(f['main'],flag['MAIN'],'frozen main')
        assert not (f['live']&~f['main']).any() and not (f['main']&~f['raw']).any()
        eq(f['rec_route']|f['joint_route'],f['main'],'route union')
        for k in g.LOCKED:lm[k]['new_vs_live']=sortid(he.hits(le[k])-he.hits(le['live']))
        prt=f['main']&~f['live'];hm=he.hits(le['main']);hr=he.hits(le['rec_route']);hj=he.hits(le['joint_route'])
        for role,m in [('only_rec',f['rec_route']&~f['joint_route']),('only_joint',f['joint_route']&~f['rec_route']),('both',f['rec_route']&f['joint_route']),('protected_extra',prt)]:
            support.append(dict(dataset=ds,region=role,n=int(m.sum()),TP=int((m&y).sum()),FP=int((m&~y).sum())))
        extra=event_delta(ds,le,y,f);increments.extend(extra)
        riskrow,details=risk(ds,t,st,pred,prt&~y);risks.extend(details)
        h0=he.hits(ev['MAIN']);assert h0==hm
        main=met['MAIN'];cov=he.mean_e(ev['MAIN'])
        if ds=='hai':
            gates=dict(hits_gt_45=len(h0)>45,retains_45=oh['stage_REC']<=h0,TP_ge_5389=main['TP']>=5389,FP_le_4203=main['FP']<=4203)
        else:
            gates=dict(FP_lt_40929=main['FP']<40929,retains_31=oh['S3_constant']<=hm,coverage_ge_static=cov>=exact)
        tail_set=np.zeros(len(y),bool)
        for v in le['main']:
            if ds=='swat' and v['event_id']=='28':continue
            tail_set[v['start_in_kept']+v['endpoints']//2:v['stop_in_kept']]=True
        scnd=[v for v in extra if v['event_id']!='28' or ds!='swat']
        dct=dict(goals=gates,pass_all=all(gates.values()),coverage_exact=str(cov),static_exact=str(exact),missing=sortid({r['event_id'] for r in ev['MAIN']}-hm),retained_REC=len(hm&oh['stage_REC']),retained_static=len(hm&oh['S3_constant']),
         extra_TP=int((prt&y).sum()),extra_FP=int((prt&~y).sum()),new_hits=sortid(hm-he.hits(le['live'])),new_hits_vs_rec_route=sortid(hm-hr),new_hits_vs_joint_route=sortid(hm-hj),union_only_hits=sortid(hm-hr-hj),
         no_alarm=sortid({r['event_id'] for r in extra if r['no_main_alarm']}),no_raw=sortid({r['event_id'] for r in extra if r['no_raw_alarm']}),raw_cannot_hit=sortid({r['event_id'] for r in extra if r['unreachable_at_cut']}),
         live_fixed_FP_ge40929=lm['live']['FP']>=40929 if ds=='swat' else None,pre_already=sortid({v['event_id'] for v in le['main'] if v['already_on']==True}),full_pre=sortid({v['event_id'] for v in le['main'] if v['pre_all']==True}),pre_na=sortid({v['event_id'] for v in le['main'] if v['pre_normal_n']==0}),
         second_extra_TP_no28=int((tail_set&y&prt).sum()),second_gain_ids_no28=sortid({v['event_id'] for v in scnd if v['second_extra_TP']>0}),second_mean_delta_no28=float(np.mean([v['delta_second_coverage'] for v in scnd])),risk=riskrow,label_sha=arrsha(y))
        if ds=='swat':
            for key in ['live','main']:
                non=[e for e in le[key] if e['event_id']!='28']
                dct[key+'_minus28']=dict(hits=len(he.hits(non)),coverage=float(he.mean_e(non)),second=float(he.mean_e(non,True)),tp=int((f[key]&y&keep).sum()),fp=int((f[key]&~y&keep).sum()))
        findings[ds]=dct
    assert len(allrows)==8 and len(events0)==344 and len(locked_events)==430 and len(increments)==86
    for name,records in [('metrics',allrows),('events',events0),('pairs',pairs),('history',historical),('locked',locked),('locked_events',locked_events),('event_effects',increments),('route_overlap',support),('swat_no28',sens),('protected_fp_sources',risks)]:
        if records:tab(name+'.csv',records)
    dump('evaluation.json',dict(at=now(),data=findings,old_checks=repros,git_index=guard,score_lock=sha(R/'scores_lock.json'),script=sha(Path(__file__)),tables=files(R.glob('*.csv'))))
if __name__=='__main__':action(evaluate)
