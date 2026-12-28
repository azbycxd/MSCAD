"""Fixed scores go in, separate point labels and frozen event slices supplied here."""
from normal_exact import *
from sklearn.metrics import average_precision_score,roc_auc_score
from itertools import combinations
def div(a,b):return float(a/b) if b else None
def risk_runs(fp,valid,f,i,t):
    link=predecessor(f,i,t,valid)
    ix=np.flatnonzero(fp & valid)
    if not len(ix):return dict(fp_runs=0,fp_longest=0,fp_median=None,fp_p90=None,fp_multis=None)
    starts=np.r_[0,np.flatnonzero((np.diff(ix)!=1)|~link[ix[1:]])+1]
    n=np.diff(np.r_[starts,len(ix)])
    req(n.sum()==len(ix),'runs')
    return dict(fp_runs=len(n),fp_longest=int(n.max()),fp_median=np.median(n),fp_p90=np.quantile(n,.9),fp_multis=div(n[n>1].sum(),len(ix)))
def stat(y,x,flag,keep):
    y=y[keep].astype(bool);x=x[keep];a=flag[keep]
    req(np.isfinite(x).all(),'scores finite on support')
    tp,fp,tn,fn=[int(np.sum(m)) for m in [a&y,a&~y,~a&~y,~a&y]]
    pr=div(tp,tp+fp);rc=div(tp,tp+fn)
    f1=2*pr*rc/max(pr+rc,np.finfo(float).eps) if pr is not None and rc is not None else div(2*tp,2*tp+fp+fn)
    ok=bool(tp+fn and fp+tn)
    return dict(n=len(y),positive=tp+fn,negative=fp+tn,tp=tp,fp=fp,tn=tn,fn=fn,
                aupr=average_precision_score(y,x) if ok else None,auroc=roc_auc_score(y,x) if ok else None,
                precision=pr,recall=rc,f1=f1,fpr=div(fp,fp+tn))
def events_for(alarm,keep,keys,events):
    ev=[]
    for e in events:
        l,h=e['start'],e['end']; s=slice(l,h)
        ts=keys['time'];g=keys['file']
        req(g[l]==g[h-1] and ts[l]==e['onset'] and ts[h-1]==e['offset'] and (np.diff(ts[s])==1).all(),('event timing',e))
        j=np.flatnonzero(keep[s]&alarm[s]);n=int(keep[s].sum())
        ev.append(dict(event_id=str(e['id']),file=int(g[l]),source=e['file_name'],high19=e['high'],original_n=h-l,
             valid_n=n,removed_n=h-l-n,alarms=len(j),rate=div(len(j),n),hit=10*len(j)>=n if n else None,
             delay_seconds=int(ts[l+j[0]]-e['onset']) if len(j) else None))
    return ev
def summary(ev):
    valid=[e for e in ev if e['valid_n']];hi=[e for e in valid if e['high19']]
    return dict(event_total=len(ev),valid_events=len(valid),missing_events=len(ev)-len(valid),event_hits=sum(e['hit'] for e in valid) if valid else None,
        mean_coverage=float(np.mean([e['rate'] for e in valid])) if valid else None,median_coverage=float(np.median([e['rate'] for e in valid])) if valid else None,
        high19_n=len(hi),high19_hits=sum(e['hit'] for e in hi) if hi else None,high19_median=float(np.median([e['rate'] for e in hi])) if hi else None)
def evaluate_score(d,label,mask,method,keep,y,keys,events,runs=False):
    t=method['threshold'];x=method['score'];flag=alarm(x,t)
    tags=dict(dataset=d,mask=mask,method=label,threshold=t,threshold_source=method['origin'])
    ev=events_for(flag,keep,keys,events); group=[]
    for fi in ['all',*np.unique(keys['file']).tolist()]:
        sel=keep if fi=='all' else keep&(keys['file']==fi)
        entries=ev if fi=='all' else [e for e in ev if e['file']==fi]
        m=stat(y,x,flag,sel)
        if runs:
            n=sel&(y==0)
            m.update(normal_hours=n.sum()/3600,fp_per_normal_hour=div(3600*m['fp'],m['negative']),**risk_runs(flag,n,keys['file'],keys['idx'],keys['time']))
        group.append(dict(**tags,file=fi,**m,**summary(entries)))
    for k in ['n','positive','negative','tp','fp','tn','fn']:req(group[0][k]==sum(r[k] for r in group[1:]),(tags,k))
    return group,[dict(**tags,**e) for e in ev]
def compare_points(m,ref,tol=1e-6):
    for k in ['tp','fp','tn','fn','event_hits','event_total','high19_hits','threshold','n','positive','negative','aupr','auroc','f1','precision','recall','fpr','high19_median','median_coverage']:
        if k not in ref or ref[k] in (None,''):continue
        delta=abs(float(m[k])-float(ref[k]))
        req(delta<=(tol if k in ('aupr','auroc','f1','precision','recall','fpr','high19_median','median_coverage') else 0),(m['method'],k,m[k],ref[k]))
def deletion(full,cur,a,b):
    req(full['positive']==cur['positive'] and len(a)==len(b),'negative purge only')
    req(all(full[k]==cur[k] for k in ['tp','fn','recall','event_hits']),'unchanged positives')
    req(full['fp']+full['tn']-cur['fp']-cur['tn']==full['negative']-cur['negative'],'counts')
    req(full['fp']>=cur['fp'] and full['tn']>=cur['tn'],'negative subsets')
    req(all(all(v[k]==w[k] for k in ['event_id','valid_n','alarms','hit','delay_seconds']) for v,w in zip(a,b)),'event preservation')
    req(all(cur[k]>=full[k]-1e-14 for k in ['f1','aupr']),'pure negative removal')
def paired(base,other,ma,mb):
    req(ma['n']==mb['n'] and ma['positive']==mb['positive'],'different masks')
    args=dict(dataset=ma['dataset'],mask=ma['mask'],base=ma['method'],comparison=mb['method'])
    tags={};ec=[]
    for e,h in zip(base,other,strict=True):
        req(e['event_id']==h['event_id'] and e['valid_n']==h['valid_n'],'pair ledger')
        state='NO_SUPPORT' if e['hit'] is None else ('COMMON' if e['hit'] and h['hit'] else ('LOSS' if e['hit'] else ('GAIN' if h['hit'] else 'MISS')))
        tags.setdefault(state,[]).append(e['event_id'])
        ec.append(dict(**args,event_id=e['event_id'],file=e['file'],high19=e['high19'],valid_n=e['valid_n'],base_count=e['alarms'],comparison_count=h['alarms'],
                base_rate=e['rate'],comparison_rate=h['rate'],delta_rate=h['rate']-e['rate'] if e['valid_n'] else None,base_delay=e['delay_seconds'],comparison_delay=h['delay_seconds'],category=state))
    out=dict(**args,n=ma['n'],positive=ma['positive'],negative=ma['negative'])
    for k in ['aupr','auroc','fpr','precision','recall','f1','tp','fp','tn','fn','event_hits','mean_coverage','high19_hits','high19_median']:
        out['delta_'+k]=mb[k]-ma[k] if ma[k]!=None and mb[k]!=None else None
    for k in ['COMMON','GAIN','LOSS','MISS','NO_SUPPORT']:out[k.lower()+'_ids']='|'.join(tags.get(k,[]))
    out.update(lower_coverage=sum(r['delta_rate']<0 for r in ec if r['valid_n']),higher_coverage=sum(r['delta_rate']>0 for r in ec if r['valid_n']))
    return out,ec
def keys_for(d):
    b=load_F(d)[1]
    with np.load(F/f'cache/{d}_verified.npz') as f:
        k={i:f[i] for i in ['file','idx','time']}
    for name,v in k.items():pin(v,b['arrays'][name],name)
    req(np.array_equal(k['idx']==63,~predecessor(k['file'],k['idx'],k['time'],np.ones(len(v),bool))),'no gaps')
    return k
def hai_masks():
    a=loadnp(C/'hai_masks.npz');return {k:v for k,v in a.items() if v.dtype==bool}
