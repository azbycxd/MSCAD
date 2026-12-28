"""B2 single fixed channel cap. All thresholds are sealed before this script."""
from metrics_ref import *
def timings(x,c):
    # CPU vector-score experiment on the normal cache. Identical float64 accumulator and data layout.
    x=x[:8192];bound=np.where(c==0,np.inf,c)
    funcs={'mean':lambda:x.mean(1,dtype='f8'),'clip_mean':lambda:np.minimum(x,bound).mean(1,dtype='f8')}
    dt={k:[] for k in funcs}
    for j in range(12):
        for key in list(funcs)[::1 if j%2==0 else -1]:
            start=time.perf_counter_ns();funcs[key]();end=time.perf_counter_ns()
            if j>=2:dt[key].append((end-start)/1000/len(x))
    return dict(n=len(x),iterations=10,warmups=2,mean_us=np.median(dt['mean']),clipped_us=np.median(dt['clip_mean']),
                incremental_us=np.median(dt['clip_mean'])-np.median(dt['mean']),extra_bytes=c.nbytes,cpu=platform.processor(),description='CPU numpy batch mean vs min/mean, float64 sum. excludes IO, validation checks and model.')
def decode(d,n):
    k=keys_for(d);ref,gate=load_F(d)
    with np.load(F/f'cache/{d}_verified.npz') as z:
        raw=z['R'];r=z['r']
    pin(r,gate['arrays']['r'],d+' errors');pin(raw,gate['arrays']['R'],d+' R')
    lim=np.asarray(n['limits']);pin(lim,n['limits_meta'],'limits')
    capped=cap_score(r,lim)
    req(np.all(capped<=np.maximum(raw,r.mean(axis=1,dtype='f8'))+1e-14),'cap monotonic in same precision')
    tt=n['raw']['threshold'];ct=n['cap']['threshold']
    m={'R':dict(threshold=tt,origin='raw B q99',score=raw),
       'cap_fixed':dict(threshold=tt,origin='raw B q99 diagnostic',score=capped),
       'cap':dict(threshold=ct,origin='cap B q99',score=capped)}
    with np.load(F/f'cache/{d}_normal.npz') as z:cost=timings(z['r'][z['b'][:8192]],lim)
    return k,m,gate['events'],dict(dataset=d,**cost,score_hash=ah(capped),raw_hash=ah(raw))
def changes(y,mask,one,two):
    ans={}
    for val,part in [(0,'fp'),(1,'tp')]:
        sel=mask&(y==val);lost=int((sel&one&~two).sum());added=int((sel&~one&two).sum())
        ans[part+'_removed']=lost;ans[part+'_added']=added
        req((two&sel).sum()-(one&sel).sum()==added-lost,'steps')
    return ans
def cap_analysis():
    f=frozen();results=[];ledger=[];pairs=[];eventdiff=[];ops=[]
    for d in ['hai','swat']:
        keys,m,events,cost=decode(d,f['datasets'][d]);ops.append(cost)
        masks={'FULL':np.ones(len(keys['time']),bool)}
        if d=='hai':masks['PURGED64']=hai_masks()['PURGED64']
        else:
            omit=next(e for e in events if e['id']=='28')
            mask=masks['FULL'].copy();mask[omit['start']:omit['end']]=False
            masks['WITHOUT_28']=mask
        y=labels(d);anchor=next(x for x in rows(F/'e1_metrics.csv') if x['dataset']==d and x['variant']=='R_raw')
        req(anchor['score_hash']==ah(m['R']['score']),'identity')
        orig={}
        for mode,keep in masks.items():
            point={};ev={};flags={}
            active=[e for e in events if mode!='WITHOUT_28' or e['id']!='28']
            for meth,info in m.items():
                group,items=evaluate_score(d,meth,mode,info,keep,y,keys,active,True)
                report=group[0]
                if meth=='R' and mode=='FULL':
                    compare_points(report,anchor,0)
                    tab={t['event_id']:t for t in rows(F/'e1_events.csv') if t['dataset']==d and t['variant']=='R_raw'}
                    req(all(r['alarms']==int(tab[r['event_id']]['alarms']) and r['valid_n']==int(tab[r['event_id']]['valid_n']) for r in items),'events raw')
                    if d=='swat':req((report['fp'],report['tp'],report['negative'])==(282586,50087,395172),'B1 gate')
                if mode=='FULL':orig[meth]=(report,items)
                if mode=='PURGED64':deletion(orig[meth][0],report,orig[meth][1],items)
                point[meth]=report;ev[meth]=items;flags[meth]=alarm(info['score'],info['threshold'])
                results.extend(group);ledger.extend(items)
            for u,v in [('R','cap_fixed'),('cap_fixed','cap'),('R','cap')]:
                p,evs=paired(ev[u],ev[v],point[u],point[v]);p.update(changes(y,keep,flags[u],flags[v]))
                pairs.append(p);eventdiff.extend(evs)
            log('B2',d,mode,[(k,v['fp'],v['tp'],v['event_hits']) for k,v in point.items()])
    for name,q in [('cap_metrics',results),('cap_events',ledger),('cap_steps',pairs),('cap_event_changes',eventdiff),('cap_cost',ops)]:table(name+'.csv',q)
    save('receipts/cap.json',summary=[r for r in results if r['file']=='all'],steps=pairs,cost=ops)
if __name__=='__main__':run(cap_analysis)
