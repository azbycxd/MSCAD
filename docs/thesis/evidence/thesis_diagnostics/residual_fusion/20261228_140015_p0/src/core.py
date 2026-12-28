"""RETROSPECTIVE_DIAGNOSTIC. Array-only functions. No models or label fitting."""
from common import *
from ties_diag import evidence
from sklearn.metrics import average_precision_score,roc_auc_score

def finite(a):
    a=np.asarray(a);require(a.size and np.isfinite(a).all(),'nonfinite or empty');return a
def robust(x):
    a=finite(x);m=np.median(a);return float(m),max(float(1.4826*np.median(np.abs(a-m))),1e-6)
def columns(names,targets):
    names=list(names);require(len(set(names))==len(names) and len(set(targets))==len(targets) and set(targets)<=set(names),'target binding')
    return [names.index(k) for k in targets]
def same(x,y,name):
    require(np.array_equal(x,y),name)
def align(files,indices,labels,expected_files,expected_indices,expected_labels):
    f,i,y=map(np.asarray,(files,indices,labels))
    require(f.shape==i.shape==y.shape and y.ndim==1 and np.isin(y,[0,1]).all(),'shapes or labels')
    edges=np.flatnonzero(f[1:]!=f[:-1])+1
    require(len(set(f[np.r_[0,edges]].tolist()))==len(edges)+1,'file repeats')
    require(np.all(np.diff(i)[f[1:]==f[:-1]]==1),'non-unique or missing endpoint')
    for x,z,key in [(f,expected_files,'files'),(i,expected_indices,'indices'),(y,expected_labels,'labels')]:same(x,z,key)
def crop(x,first,raw_length):
    require(first in (30,63) and len(x)==raw_length-first and raw_length>63,'bad initial offset')
    return x[63-first:]
def split(values,lengths):
    x=finite(values);require(len(x)==sum(lengths) and all(n>=2 for n in lengths),'split mismatch')
    a=[];b=[];k=0
    for n in lengths:
        a.append(x[k:k+n//2]);b.append(x[k+n//2:k+n]);k+=n
    return np.concatenate(a),np.concatenate(b)
def q99(x):return float(np.quantile(finite(x),.99,method='linear'))
def union(er,ed,tau):
    a,b=er>tau,ed>tau
    f=np.maximum(er,ed)>tau
    same(a|b,f,'alarm OR');require(not np.any(a&~f),'same tau loss')
    return a,b,f
def metric(y,s,t):
    y=finite(y);s=finite(s);require(s.shape==y.shape and set(np.unique(y))=={0,1},'metric binding')
    vals=dict(aupr=float(average_precision_score(y,s)),auroc=float(roc_auc_score(y,s)))
    if t is None:return vals
    a=s>t;p=y==1
    tp=int((a&p).sum());fp=int((a&~p).sum());fn=int((~a&p).sum());tn=int((~a&~p).sum())
    pr=tp/max(tp+fp,1);rc=tp/max(tp+fn,1)
    return dict(**vals,precision=pr,recall=rc,f1=2*pr*rc/max(pr+rc,np.finfo(float).eps),fpr=fp/max(fp+tn,1),tp=tp,fp=fp,tn=tn,fn=fn)
def decomp(a,b,c):
    x=b-a;y=c-b;z=c-a
    err=abs((x+y)-z);require(err<=np.finfo(float).eps*2,'decomp arithmetic')
    return dict(raw=a,calibrated=b,fused=c,calibration_change=x,merge_change=y,total_change=z,closure_error=err)
def stages(normal_s2,paired_b,reproduced):
    if not reproduced:return ('FAILED','BLOCKED')
    return ('COMPLETED' if paired_b else 'PARTIAL','COMPLETED' if paired_b and normal_s2 else 'BLOCKED')
def p01_guard(normal_s2,paired_b,reproduced,action):
    if stages(normal_s2,paired_b,reproduced)[1]!='COMPLETED':
        return 'BLOCKED_REPRODUCTION' if not reproduced else ('BLOCKED_MISSING_NORMAL_S2' if not normal_s2 else 'BLOCKED_MISSING_B')
    return action()
def partition(t,left,right):
    x=finite(t);require(np.all(np.diff(x)>0),'non-monotone timestamps')
    lo,hi=np.searchsorted(x,left),np.searchsorted(x,right,side='right')
    require(hi>lo,'empty event');return slice(lo,hi)
def tau_b(a,b):
    require(a.shape==b.shape,'B pairing')
    return q99(np.maximum(a,b))
def iso(t):return int(np.datetime64(t,'s').astype(np.int64))
def delta(x,y,keys=None):
    x=np.asarray(x);y=np.asarray(y)
    require(x.shape==y.shape,'shape '+str((x.shape,y.shape)))
    dd=np.abs(x.astype(float)-y.astype(float)) if x.dtype.kind in 'fbiu' else (x!=y).astype(float)
    w=np.flatnonzero(dd)
    def info(k):
        pos=np.unravel_index(int(k),x.shape)
        return dict(index=list(pos),key=keys(pos[0]) if keys else pos[0],expected=x[pos].item(),actual=y[pos].item())
    return dict(max_abs=float(dd.max(initial=0)),count=len(w),first=info(w[0]) if len(w) else None,largest=info(dd.argmax()) if len(w) else None)
class Audit:
    def __init__(self,d,stage):
        self.dataset=DATA[d];self.stage=stage;self.checks=[]
    def record(self,name,source,expected,actual,tolerance=0,ok=None,reason='',mode='DIRECT',difference=None):
        if ok is None:ok=actual==expected
        def txt(v):return json.dumps(v,ensure_ascii=False,default=default) if isinstance(v,(dict,list,tuple)) else v
        status=('DIAGNOSTIC' if mode=='DIAGNOSTIC' else 'NOT_AVAILABLE' if mode=='NOT_AVAILABLE' else ('PASS' if ok else 'FAILED'))
        self.checks.append(dict(dataset=self.dataset,stage=self.stage,check=name,source=source,expected=txt(expected),actual=txt(actual),tolerance=tolerance,difference=txt(difference),status=status,mode=mode,reason=reason))
        require(status!='FAILED',str(self.checks[-1]))
    def compare(self,name,source,x,y,tol=0,keys=None,diag=False):
        a,b=np.asarray(x),np.asarray(y);require(a.shape==b.shape,name+' shape')
        info=delta(a,b,keys)
        self.record(name,source,ah(a),ah(b),tol,info['max_abs']<=tol,mode='DIAGNOSTIC' if diag else 'DIRECT',difference=info)
        return info
