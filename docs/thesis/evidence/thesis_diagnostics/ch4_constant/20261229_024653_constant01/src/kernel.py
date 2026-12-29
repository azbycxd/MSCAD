"""Only per-sensor REC and raw per-target u are consumed. No predictor and no label inputs."""
from common import *
def mapping(cols,targets,expected):
    req(list(targets)==list(expected),'frozen target order')
    return P.idx_lookup(cols,targets)
def parameters(r,u,target,a):
    rt=np.asarray(r[np.ix_(a,target)],np.float64)
    ua=np.asarray(u[a],np.float64)
    lines=P.normal_line(rt,ua)
    eq(lines[1],ua.mean(0,dtype=np.float64),'normal A per-target mean')
    return lines
def local_scores(r,u,target,groups,line,mode):
    """u carries raw disagreement or cross residual. mode is frozen by the caller."""
    req(mode in ('stage','constant','conditional'),'unregistered mode')
    req(r.ndim==2 and r.shape[1]==len(groups) and r.shape[0]>0,'r shape')
    req(np.isfinite(r).all() and r.min()>=0,'finite nonnegative REC')
    req(target.ndim==1 and len(np.unique(target))==len(target)>0 and target.min()>=0 and target.max()<r.shape[1],'target mapping')
    if mode!='stage':
        req(u.shape==(len(r),len(target)) and np.isfinite(u).all() and u.min()>=0,'raw shape')
        req(line.shape==(3,len(target)) and np.isfinite(line).all(),'parameters')
    ids=P.group_index(groups)
    stages=[(np.flatnonzero(groups[target]==i),len(j)) for i,j in zip(np.unique(groups),ids)]
    J=np.empty((len(r),len(ids)),float)
    for pos in range(0,len(r),P.BLOCK):
        sl=slice(pos,pos+P.BLOCK)
        rb=np.asarray(r[sl],np.float64)
        J[sl]=P.stage_means(rb,ids)
        if mode=='stage':continue
        raw=np.asarray(u[sl],np.float64)
        add=P.excess(line,rb[:,target],raw,constant=(mode=='constant'))
        if mode=='constant':
            eq(add,np.maximum(0.,raw-line[1]),'elementwise constant vs direct')
        for j,(f,n) in enumerate(stages):
            if len(f):J[sl,j]+=np.sum(add[:,f],axis=1)/n
    req(np.isfinite(J).all(),'finite stage inputs')
    return J
def direct_constant(r,u,target,g,mean):
    # Separate implementation: direct global-column membership and no projection function.
    out=np.empty((len(r),len(np.unique(g))))
    for i,group in enumerate(np.unique(g)):
        active=(g==group)
        out[:,i]=r[:,active].mean(1,dtype=np.float64)
        selected=active[target]
        if selected.any():
            row=np.maximum(0.,u[:,selected]-mean[selected])
            out[:,i]+=row.sum(1,dtype=np.float64)/active.sum()
    return out
def J_for(name,r,u,t,g,params):
    mode='stage' if name=='stage_REC' else name.split('_')[1]
    J=local_scores(r,u,t,g,params,mode)
    if mode=='constant':
        eq(J,direct_constant(r,u,t,g,params[1]),name+' independent stage')
    return J
def measure(ref,J,tau):
    raw=P.score(ref,J)
    alarm=raw>tau
    eq(alarm,np.any(J>P.exact_limits(ref,tau),axis=1),'compact alarms')
    return raw,alarm
def freeze(a,b,J):
    ref=np.sort(J[a],axis=0)
    s=P.score(ref,J[b])
    return ref,s,float(np.quantile(s,.99,method='linear'))
def info(s,t):
    req(np.isfinite(s).all() and np.isfinite(t),'nonfinite')
    return dict(tau=t,B_n=len(s),B_alarms=int((s>t).sum()),B_rate=float((s>t).mean()),B_score_sha256=arrsha(s),B_alarm_sha256=arrsha(s>t))
