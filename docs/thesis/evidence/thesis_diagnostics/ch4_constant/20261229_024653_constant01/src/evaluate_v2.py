"""Read labels only after scoring. All events use stored bounds, never synthesize labels."""
from score_v2 import *
from sklearn.metrics import average_precision_score,roc_auc_score
counts={'hai':(401690,358488,8947,349541,50),'swat':(449793,449793,54621,395172,36)}
def get_ground_truth(d):
    N,n,yes,no,ne=counts[d]
    st=locked(d);sc=js(U/f'logs/{d}_scores.json')
    path=C/f'{d}_scores.npz'
    req(sc['normal_sha']==sha(U/'normal_freeze.json') and sc['test']==statfile(path) and not sc['label_access'],'score freeze')
    with np.load(path,allow_pickle=False) as file:
        data={k:file[k] for k in file.files}
    ss=js(F/f'receipts/{d}_binding.json')
    req(ss['cache']==sha(testpath(d)) and ss['normal_lock']==sha(F/'normal_freeze.json'),'binding')
    idx=data['endpoint']
    with np.load(uni(d),allow_pickle=False) as v,np.load(stable(d),allow_pickle=False) as r:
        y=v['label']
        req(np.isin(y,[0,1]).all() and len(y)==N,'point label domain')
        eq(y,v['raw_label'],'raw vs label');eq(y,r['label'],'stability labels')
        for key in ['label','raw_label','timestamp','local_index','global_index','valid_endpoint','file_id','segment_id','valid_mask']:
            arraycheck(v[key],ss['keys'][key],key)
        eq(v['timestamp'][idx],data['time'],'point time');eq(v['local_index'][idx],data['idx'],'point index')
        if d=='swat':
            with np.load(NG) as g:
                eq(g['labels'],y,'stage D labels')
                eq(g['timeline'],v['timestamp'],'stage D test time')
        else:
            eq(r['source_file'],v['file_id'],'REC file');eq(r['raw_index'],v['local_index'],'REC index')
    eq([len(idx),int(y.sum()),int(y[idx].sum()),int((y[idx]==0).sum()),len(ss['events'])],[n,yes,yes,no,ne],'evaluation support')
    req(len({str(e['id']) for e in ss['events']})==ne,'unique events')
    if d=='hai':eq(sum(int(x['high']) for x in ss['events']),19,'HIGH19')
    return st,sc,data,y[idx].astype(bool),ss['events']
def events_for(d,name,data,intervals,alarm):
    ev=[];keys=data['endpoint']
    for e in intervals:
        i,j=np.searchsorted(keys,[e['start'],e['end']])
        n=int(j-i)
        req(n==e['end']-e['start'] and n>0,'event denominator')
        eq([data['time'][i],data['time'][j-1]],[e['onset'],e['offset']],'event boundary')
        req(data['file'][i]==data['file'][j-1] and np.all(np.diff(data['time'][i:j])==1),'event continuity')
        hits=np.flatnonzero(alarm[i:j]);k=len(hits)
        ev.append(dict(dataset=d,method=name,event_id=str(e['id']),file=e['file_name'],high19=bool(e['high']) if d=='hai' else '',endpoints=n,alarms=k,coverage=k/n,hit=10*k>=n,delay_s=int(hits[0]) if k else ''))
    return ev
def check_old(d,m,record,ev,s):
    if d=='hai':
        prev=one(take(L/'metrics_full.csv',method=m));events0=take(L/'events.csv',method=m)
        same=['n','TP','FP','TN','FN','hits','high19_hits']
        for k in same:eq(record[k],int(prev[k]),k)
        for k in ['AP','AUROC','F1','FPR','precision','recall','threshold','avg_coverage']:near(record[k],float(prev[k]),k)
        eq(record['threshold'],float(prev['threshold']),'threshold')
        for k in ['TP','FP','hits']:eq(record[k],int(prev[k]),k)
    else:
        if m=='stage_REC':
            prev=one(take(F/'e1_metrics.csv',dataset='swat',variant='R_real'))
            events0=take(F/'e1_events.csv',dataset='swat',variant='R_real')
            eq(arrsha(s),prev['score_hash'],'E1 hash')
            eq(record['B_alarms'],int(prev['B_alarms']),'actual B count')
        else:
            prev=one(take(K/'cap_metrics.csv',dataset='swat',mask='FULL',method='R',file='all'))
            events0=take(K/'cap_events.csv',dataset='swat',mask='FULL',method='R')
            eq([record[k] for k in ('TP','FP','hits')],[50087,282586,29],'K R background')
        for k in ['TP','FP','TN','FN','hits']:eq(record[k],int(prev['event_hits' if k=='hits' else k.lower()]),k)
        for k in ['AP','AUROC','F1','FPR','precision','recall','threshold']:near(record[k],float(prev['aupr' if k=='AP' else k.lower()]),k)
        eq(record['threshold'],float(prev['threshold']),'threshold')
    prev_e={r['event_id']:r for r in events0}
    eq(len(ev),len(events0),'event count')
    for e in ev:
        p=prev_e[e['event_id']]
        for k,o in [('endpoints','valid_n'),('alarms','alarms'),('hit','hit'),('delay_s','delay_seconds')]:
            eq(str(e[k]),p[k if d=='hai' else o],(m,e['event_id'],k))
        if d=='hai':eq(str(e['high19']),p['high19'],'HIGH19')
        near(e['coverage'],float(p['coverage' if d=='hai' else 'rate']),'coverage')
def evaluate(d):
    st,sc,data,y,intervals=get_ground_truth(d)
    points=[];ledger=[];passed=[]
    for name in sc['methods']:
        s=data[name];flag=data[name+'_alarm']
        req(np.isfinite(s).all() and arrsha(s)==sc['score_hash'][name] and arrsha(flag)==sc['alarm_hash'][name],'frozen')
        par=st['method'][name]
        eq(flag,s>par['tau'],'strict')
        tp,fp,fn,tn=map(lambda x:int(x.sum()),[flag&y,flag&~y,~flag&y,~flag&~y])
        ev=events_for(d,name,data,intervals,flag)
        positives=[e for e in ev if e['hit']]
        high=[e for e in ev if e['high19']]
        old=name in rules['L_rows'] if d=='hai' else name in ('stage_REC','R_raw')
        level='L_replayed' if d=='hai' and old else ('F_E1_replayed' if name=='stage_REC' else ('K_background_only' if name=='R_raw' else 'new'))
        rec=dict(dataset=d,mask='PURGED64' if d=='hai' else 'FULL',method=name,status='COMPLETED',source=level,n=len(y),positive=tp+fn,negative=fp+tn,threshold=par['tau'],B_n=par['B_n'],B_alarms=par['B_alarms'],B_rate=par['B_rate'],TP=tp,FP=fp,TN=tn,FN=fn,
            AP=float(average_precision_score(y,s)),AUROC=float(roc_auc_score(y,s)),precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),F1=2*tp/(2*tp+fn+fp),FPR=fp/(fp+tn),hits=len(positives),events=len(ev),avg_coverage=float(np.mean([e['coverage'] for e in ev])),high19_hits=sum(e['hit'] for e in high) if high else '',high19_median=float(np.median([e['coverage'] for e in high])) if high else '')
        if old:
            check_old(d,name,rec,ev,s)
            passed.append(name)
        points.append(rec);ledger.extend(ev)
        log(d,name,tp,fp,len(positives),rec['AP'],rec['F1'])
    if d=='swat':points.append(dict(dataset=d,mask='FULL',method='S2_constant',status='BLOCKED_MISSING_NORMAL_S2',source='previous SWaT audit only'))
    save(U/f'logs/{d}_eval.json',dict(nature=tag,metrics=points,events=ledger,reproduced=passed,points=int(len(y)),positive=int(y.sum()),label_sha256=arrsha(y),score_receipt=sha(U/f'logs/{d}_scores.json')))
if __name__=='__main__':runner(lambda:evaluate(sys.argv[1]))
