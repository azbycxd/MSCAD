"""Only now open labels. Full precision, original C event identities, no inference."""
from review import *
from fractions import Fraction
from sklearn.metrics import confusion_matrix
def event_table(d,name,data,intervals,alarm):
    events=ce.events_for(d,name,data,intervals,alarm)
    for rec,e in zip(events,intervals):
        i,j=map(int,np.searchsorted(data['endpoint'],[e['start'],e['end']]))
        eq(data['endpoint'][i:j],np.arange(e['start'],e['end']),'event keys')
        n=j-i;tail=i+n//2;k=int(alarm[tail:j].sum())
        assert rec['alarms']==int(alarm[i:j].sum()) and rec['endpoints']==n>0
        assert rec['hit']==(rec['alarms']*10>=n)
        delay=int(data['time'][i+np.argmax(alarm[i:j])]-e['onset']) if rec['alarms'] else ''
        assert delay==rec['delay_s']
        rec.update(start_in_kept=i,stop_in_kept=j,full_start=e['start'],full_stop=e['end'],second_n=j-tail,second_alarms=k,second_coverage=k/(j-tail))
    return events
def hits(ev):return {r['event_id'] for r in ev if r['hit']}
def mean_e(ev,second=False):
    a,b=('second_alarms','second_n') if second else ('alarms','endpoints')
    return sum(Fraction(r[a],r[b]) for r in ev)/len(ev)
def rates(d,m,y,flag,ev):
    tn,fp,fn,tp=map(int,confusion_matrix(y,flag,labels=[False,True]).ravel())
    assert tp==int((flag&y).sum()) and fp==int((flag&~y).sum())
    assert tp+fn==int(y.sum()) and fp+tn==len(y)-int(y.sum())
    high=[x for x in ev if x['high19']]
    assert len(ev)==len(set(r['event_id'] for r in ev)) and (len(high)==19 if d=='hai' else not high)
    return dict(dataset=d,method=m,n=len(y),positive=tp+fn,negative=tn+fp,TP=tp,FP=fp,TN=tn,FN=fn,
        precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),FPR=fp/(fp+tn),F1=2*tp/(2*tp+fn+fp),
        hits=len(hits(ev)),events=len(ev),avg_coverage=float(mean_e(ev)),second_coverage=float(mean_e(ev,True)),
        high19_hits=len(hits(high)) if high else '',high19_median=float(np.median([r['coverage'] for r in high])) if high else '',
        high19_avg=float(mean_e(high)) if high else '')
def ranking(y,s):return dict(AP=float(ce.average_precision_score(y,s)),AUROC=float(ce.roc_auc_score(y,s)))
def check_c(d,m,rec,ev):
    old=one(take(C/'metrics.csv',dataset=d,method=m))
    eq(rec['threshold'],float(old['threshold']),'tau')
    diffs=[]
    for k in ('AP','AUROC','F1','FPR','recall','precision','B_rate','avg_coverage','high19_median'):
        if old[k]!='':
            near(rec[k],float(old[k]),k)
            diffs.append(abs(rec[k]-float(old[k])))
    for k in ('n','positive','negative','TP','FP','FN','TN','hits','events','B_n','B_alarms','high19_hits'):eq(str(rec[k]),old[k],k)
    rows0=take(C/'events.csv',dataset=d,method=m)
    assert len(ev)==len(rows0)
    for x,o in zip(ev,rows0):
        for k in ('event_id','file','high19','endpoints','alarms','hit','delay_s'):eq(str(x[k]),o[k],(k,o))
        near(x['coverage'],float(o['coverage']),'coverage')
    return dict(dataset=d,method=m,points=rec['n'],events=len(ev),exact_flags=True,exact_event_records=True,exact_threshold=True,max_metric_difference=max(diffs))
def fp_runs(t,fp):
    all_runs=[]
    for l,r in runs(t):
        edges=np.flatnonzero(np.diff(np.r_[0,fp[l:r],0]))
        all_runs.extend((edges[1::2]-edges[::2]).tolist())
    assert sum(all_runs)==int(fp.sum())
    return dict(false_runs=len(all_runs),longest_false_s=max(all_runs,default=0))
def ids(x):return ' '.join(sorted(x,key=lambda k:int(k) if k.isdigit() else k))
def delta(title,left,right,recs,ledger,flags,y):
    r0,r1=recs[left],recs[right]
    ev0,ev1=ledger[left],ledger[right]
    v=dict(dataset=r0['dataset'],boundary=title,left=left,right=right)
    for key in ('AP','AUROC','TP','FP','FPR','F1','recall','precision','hits','avg_coverage','second_coverage'):
        if key in r0:v['delta_'+key]=r0[key]-r1[key]
    v.update(new=ids(hits(ev0)-hits(ev1)),lost=ids(hits(ev1)-hits(ev0)),retained=len(hits(ev0)&hits(ev1)))
    for k,mask in [('added',flags[left]&~flags[right]),('removed',~flags[left]&flags[right])]:
        v[k+'_TP']=int((mask&y).sum());v[k+'_FP']=int((mask&~y).sum())
    assert v['delta_TP']==v['added_TP']-v['removed_TP'] and v['delta_FP']==v['added_FP']-v['removed_FP']
    assert v['delta_hits']==len(v['new'].split())-len(v['lost'].split())
    return v
def eval_all():
    sc=verify_scores();gitcheck()
    check=rd(R/'score_checks.json')
    assert check['score_lock']==sha(R/'logs/scores_lock.json') and check['script_sha']==sha(R/'src/review.py')
    lock=load_lock()
    main=[];events=[];locked=[];locked_ev=[];old=[];pairs=[];lpairs=[];sens=[];changes=[]
    labels={};goals={};background=[]
    for d in dslist:
        # C's accessor verifies score archives, original Git status, F label hashes, V and REC.
        _,receipt,data,y,intervals=ce.get_ground_truth(d)
        labels[d]=arrsha(y)
        eq(labels[d],rd(C/f'logs/{d}_eval.json')['label_sha256'],'C label digest')
        root=R/d
        inp=app.load_input(root/'T.npz',d,'T')
        for k,k1 in [('file','seg'),('idx','row'),('time','sec')]:eq(data[k],inp[k1],'C label alignment')
        mets={};evs={};flags={};lm={};le={};lf={}
        for m in methods(d):
            meta=lock['datasets'][d]['methods'][m]
            with np.load(root/'scores'/(m+'.npz')) as archive:
                s=archive['score'];flag=archive['flag'];flags[m]=flag
                if m in S3:lf[m]=archive['locked_flag']
            audit=check['datasets'][d]['methods'][m]
            assert audit['score_sha']==arrsha(s) and audit['flag_sha']==arrsha(flag)
            eq(s>meta['tau'],flag,'strict')
            ev=event_table(d,m,data,intervals,flag)
            rec=rates(d,m,y,flag,ev)
            rec.update(mask='PURGED64' if d=='hai' else 'FULL',**ranking(y,s),threshold=meta['tau'],B_n=meta['B_n'],B_alarms=meta['B_gt'],
                B_equal=meta['B_equal'],B_rate=meta['B_gt']/meta['B_n'],test_equal=int((s==meta['tau']).sum()),
                test_saturated=audit['saturation_count'],saturation_rate=audit['saturation_count']/len(y))
            if m in static:
                eq(s,data[m],'C scores');eq(flag,data[m+'_alarm'],'C flags')
                old.append(check_c(d,m,rec,ev))
            if d=='swat' and m in ('S3_constant','S3_joint'):
                rec.update(fp_runs(inp,flag&~y))
                e=one([v for v in ev if v['event_id']=='28'])
                keep=np.ones(len(y),bool);keep[e['start_in_kept']:e['stop_in_kept']]=False
                retained=[v for v in ev if v['event_id']!='28']
                assert len(retained)==35 and all(np.all(keep[v['start_in_kept']:v['stop_in_kept']]) for v in retained)
                sens.append(dict(**rates(d,m,y[keep],flag[keep],retained),**ranking(y[keep],s[keep]),excluded_event='28',excluded_n=int((~keep).sum()),evaluation_mask_only=True))
            mets[m]=rec;evs[m]=ev;main.append(rec);events.extend(ev)
            if m in S3:
                le[m]=event_table(d,m,data,intervals,lf[m])
                lm[m]=rates(d,m,y,lf[m],le[m])
                lm[m].update(boundary='S3_constant raw cuts',delta_main_TP=rec['TP']-lm[m]['TP'],delta_main_FP=rec['FP']-lm[m]['FP'])
                locked.append(lm[m]);locked_ev.extend(le[m])
            print(d,m,rec['TP'],rec['FP'],rec['hits'],rec['AP'],flush=True)
        eq(lf['S3_constant'],flags['S3_constant'],'static fixed points')
        joint='S3_joint';c='S3_constant';stage='stage_REC'
        for a,b in [('S3_joint',r) for r in [c,'S3_free','S3_own','S3_catchup','REC_own',stage]+(['S2_joint'] if d=='hai' else [])]+[('S3_free',c)]:
            pairs.append(delta('own_B',a,b,mets,evs,flags,y))
        for b in [c,'S3_own','S3_free','S3_catchup']:
            lpairs.append(delta('common',joint,b,lm,le,lf,y))
        for policy,f in [('own_B',flags),('common',lf)]:
            for i in np.flatnonzero(f[joint]!=f['S3_own']):
                identifier=[v['event_id'] for v in evs[joint] if v['start_in_kept']<=i<v['stop_in_kept']]
                changes.append(dict(dataset=d,boundary=policy,change='added' if f[joint][i] else 'removed',
                    endpoint=int(data['endpoint'][i]),file_id=int(inp['seg'][i]),row=int(inp['row'][i]),sec=int(inp['sec'][i]),label=int(y[i]),event_ids=' '.join(identifier)))
        h=hits(evs[joint]);hc=hits(evs[c]);hr=hits(evs[stage]);m=mets[joint]
        baseinfo=dict(retained_constant=len(h&hc),retained_REC=len(h&hr),lost_constant=ids(hc-h),new_constant=ids(h-hc),lost_REC=ids(hr-h),new_REC=ids(h-hr),missed=ids({e['event_id'] for e in evs[joint]}-h))
        if d=='hai':
            assert hr-hc=={'T2-E20'} and hc-hr=={'T2-E06','T2-E16','T5-E09'} and len(hr)==45 and len(hc)==47
            gates=dict(over_45=len(h)>45,retains_45=hr<=h,TP_ge_5389=m['TP']>=5389,FP_le_4203=m['FP']<=4203)
        else:
            assert len(hr)==34 and len(hc)==31 and hr-hc=={'2','3','14'}
            for k,fp,hit in [('R',282586,29),('cap',40929,20)]:
                v=one(take(ce.K/'cap_metrics.csv',dataset=d,mask='FULL',method=k,file='all'))
                assert int(v['fp'])==fp and int(v['event_hits'])==hit
                background.append(dict(dataset=d,source='CH4-REF-01 cap_metrics.csv',method=k,FP=fp,hits=hit,mean_coverage=float(v['mean_coverage']),delta_FP=m['FP']-fp,delta_hits=m['hits']-hit))
            gates=dict(FP_lt_40929=m['FP']<40929,retains_31=hc<=h,coverage_ge_constant=mean_e(evs[joint])>=mean_e(evs[c]))
            baseinfo['coverage_joint_exact']=str(mean_e(evs[joint]));baseinfo['coverage_constant_exact']=str(mean_e(evs[c]))
        goals[d]=dict(**baseinfo,gates=gates,goal=all(gates.values()))
    assert [len(x) for x in (main,events,locked,locked_ev,pairs,lpairs,sens,old)]==[15,652,10,430,15,8,2,4]
    for item in lpairs:
        if item['right']=='S3_own':assert item['removed_TP']==item['removed_FP']==0
        if item['right']=='S3_constant':assert item['added_TP']==item['added_FP']==0
    for name,rows0 in [('metrics',main),('events',events),('pairs',pairs),('locked_comparison',locked),('locked_events',locked_ev),('locked_pairs',lpairs),('swat_exclude28',sens),('joint_own_changes',changes),('swat_context',background)]:
        tab(name+'.csv',rows0)
    dump(R/'evaluation_checks.json',dict(at=now(),normal_sha=sc['normal_sha'],scores_sha=sha(R/'logs/scores_lock.json'),labels=labels,reproduced=old,goals=goals,
        total_rows=len(main),total_events=len(events),locked_events=len(locked_ev),pairs=len(pairs),point_changes=len(changes),eval_sha=sha(Path(__file__))))
if __name__=='__main__':invoke(eval_all)
