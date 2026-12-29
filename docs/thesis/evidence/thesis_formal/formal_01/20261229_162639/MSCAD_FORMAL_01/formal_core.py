"""MSCAD FORMAL-01. Python 3.10+, NumPy >=1.22. No training, no label input.

The adapter supplies per-target absolute errors and verified keys. The original
STAGE core is imported only after checking its SHA-256. No fitting occurs in
score_stage(). Keys always refer to original raw file rows, never filtered rows.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import importlib.util
import sys
import numpy as np

GUARD_SHA = "f2abab5487ce4b354bd51b58cc34fa9eb8a51a64604021c8a11077bdf865db8b"
T_ROWS = {"hai":(43201,118801,108001,39601,92401),"swat":(298837,151082)}
N_ROWS = {"hai":(216001,226801,478801),"swat":(495000,)}
PRIMARY = ("STAGE","STAGE_LIVE","STAGE_REC_ONLY","STAGE_JOINT_ONLY","STAGE_STATIC")
S2 = "STAGE_S2"

def guard(path):
    p = Path(path)
    if p.is_dir():
        rel = "thesis_diagnostics/ch4_stage_pair/20261229_151946/src/guard.py"
        opts = [p/"guard.py",p/"src"/"guard.py",p/"outputs"/rel,p/"docs/thesis/evidence"/rel,
                p/"outputs/thesis_diagnostics/ch4_guard/20261229_144752_guard01/src/guard.py"]
        p = next((q for q in opts if q.is_file() and
                  hashlib.sha256(q.read_bytes()).hexdigest()==GUARD_SHA),p)
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=GUARD_SHA:
        raise ValueError("supply the verified CH4-STAGE-PAIR guard.py")
    spec = importlib.util.spec_from_file_location("_mscad_fixed_guard",p)
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)
    if g.W!=16:
        raise ValueError("block size")
    return g

def normal_split(n):
    """Half-open raw row ranges for Train, A and B, before making windows."""
    i = 4*n//5
    j = i+(n-i)//2
    return (0,i),(i,j),(j,n)

def spans(keep):
    """On one contiguous raw segment, split at every removed row."""
    keep=np.asarray(keep)
    if keep.dtype.kind!='b' or keep.ndim!=1:
        raise ValueError("boolean mask required")
    edges=np.flatnonzero(np.diff(np.r_[False,keep,False]))
    return [tuple(map(int,pair)) for pair in edges.reshape(-1,2)]

def test_spans(ds):
    """Expected spans only. Compare to actual timestamp and value audit first."""
    pieces=[]
    for i,n in enumerate(T_ROWS[ds],1):
        keep=np.ones(n,dtype=bool)
        if ds=="hai" and i==2:
            keep[118800]=False
        if ds=="hai" and i==3:
            keep[:43201]=False
        pieces.extend((i,a,b) for a,b in spans(keep))
    return pieces

def expected_counts(ds):
    pieces=test_spans(ds)
    out={"T_raw":sum(b-a for _,a,b in pieces)}
    for role,intervals in (("T",[(a,b) for _,a,b in pieces]),
                           ("A",[normal_split(n)[1] for n in N_ROWS[ds]]),
                           ("B",[normal_split(n)[2] for n in N_ROWS[ds]])):
        for nm,k in (("stage",63),("common",67)):
            out[role+"_"+nm]=sum(max(0,b-a-k) for a,b in intervals)
    return out

def same_keys(left,right):
    if len(left)!=3 or len(right)!=3:
        raise ValueError("keys are (seg,row,sec)")
    for nm,a,b in zip(("seg","row","sec"),left,right):
        if not np.array_equal(a,b):
            raise ValueError("mismatch in "+nm)

def pick_positions(full, requested):
    """Index an ordered subset, rejecting missing, repeated and shifted keys."""
    def key_rec(key):
        if len(key)!=3:
            raise ValueError("key arity")
        seg,row,sec=map(np.asarray,key)
        if (seg.ndim!=1 or not len(seg) or row.shape!=seg.shape or sec.shape!=seg.shape
            or row.dtype.kind not in "iu" or sec.dtype.kind not in "iu"):
            raise ValueError("bad keys")
        # Use segment/row as identity. Time is an independent equality check.
        return np.rec.fromarrays([seg.astype(str),row.astype(np.int64)],names=["segment","row"])
    a,b=key_rec(full),key_rec(requested)
    order=np.argsort(a)
    sr=a[order]
    if np.any(sr[1:]==sr[:-1]):
        raise ValueError("duplicate key in source")
    ii=np.searchsorted(sr,b)
    if np.any(ii>=len(a)):
        raise ValueError("missing key")
    idx=order[ii]
    if np.any(np.diff(idx)<=0):
        raise ValueError("unordered or duplicate keys")
    same_keys(tuple(np.asarray(col)[idx] for col in full),requested)
    return idx

BOOLEAN_HAI=frozenset(("P1_PP01AD","P1_PP01AR","P1_PP01BD","P1_PP01BR","P1_PP02D","P1_PP02R",
                       "P1_STSP","P2_AutoGO","P2_Emerg","P2_ManualGO","P2_OnOff","P2_TripEx"))

def train_schema_hai(names, normal_train, manual_boolean=BOOLEAN_HAI):
    """Pass only the three raw train prefixes, in official order, without labels."""
    if (len(names)!=79 or len(set(names))!=79 or len(normal_train)!=3 or
        any(str(x).lower().startswith("attack") or not str(x).startswith(("P1_","P2_","P3_","P4_")) for x in names)):
        raise ValueError("check HAI feature list")
    for n,x in zip(N_ROWS["hai"],normal_train):
        if x.shape!=(normal_split(n)[0][1],79) or not np.isfinite(x).all():
            raise ValueError("train prefixes only; check missing values")
    out={}
    for j,name in enumerate(names):
        u=np.unique(np.concatenate([np.unique(a[:,j].astype(np.float64)) for a in normal_train]))
        kind=("constant" if len(u)<=1 else "discrete" if name in manual_boolean or
              (len(u)<=20 and np.allclose(u,np.round(u))) else "continuous" if len(u)>20 else "uncertain")
        out[name]=dict(nonconstant=len(u)>1,variable_kind=kind,unique_train=int(len(u)))
    return out

def q99(scores):
    s=np.asarray(scores,dtype=np.float64)
    if s.ndim!=1 or not s.size or not np.isfinite(s).all():
        raise ValueError("invalid calibration scores")
    tau=float(np.quantile(s,.99,method="linear"))
    return dict(tau=tau,n_b=len(s),b_gt=int((s>tau).sum()),b_eq=int((s==tau).sum()))

def dual_reference(raw):
    a=np.asarray(raw,dtype=np.float64)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all() or a.min()<0:
        raise ValueError("expected nonnegative target matrix")
    med=np.median(a,axis=0)
    scale=np.maximum(1.4826*np.median(np.abs(a-med),axis=0),1e-6)
    return med,scale

def dual_score(raw,reference):
    med,scale=reference
    a=np.asarray(raw,dtype=np.float64)
    if (a.ndim!=2 or a.shape[1:]!=med.shape or scale.shape!=med.shape or
        not np.isfinite(a).all() or a.min()<0 or not np.isfinite(med).all() or
        not np.isfinite(scale).all() or np.any(scale<=0)):
        raise ValueError("bad DUAL inputs")
    return np.maximum(0.,(a-med)/scale).max(axis=1)

@dataclass(frozen=True)
class Batch:
    # Pass ordered fields. d = |self-cross|, or |z-cross| only for STAGE_S2.
    r: np.ndarray
    d: np.ndarray
    target: np.ndarray
    group: np.ndarray
    names: np.ndarray
    keys: tuple
    kind: str="S3"

    def check(self,g):
        starts=g.key_starts(*self.keys)
        if self.kind not in ("S3","S2") or self.r.dtype!=np.float64 or self.d.dtype!=np.float64:
            raise ValueError("require float64 errors, S2 or S3")
        if (len(starts)!=len(self.r) or self.names.shape!=(self.r.shape[1],) or
            len(set(self.names))!=len(self.names) or len(self.d)!=len(self.r)):
            raise ValueError("lengths/mapping")
        # A segment ID must represent exactly one uninterrupted natural run.
        if starts.sum()!=len(np.unique(self.keys[0])):
            raise ValueError("assign distinct segment IDs at every real break")
        return starts

    def mapping(self):
        return (self.names,self.target,self.group)

def _mapped(g,x,mu,mapping):
    starts=x.check(g)
    if any(not np.array_equal(a,b) for a,b in zip(mapping,x.mapping())):
        raise ValueError("mapping changed")
    return g.aggregate(g.pack(x.r,x.d,mu,x.target,x.group),x.target,x.group),starts

def _routes(g,raw,starts,params,name):
    if name=="STAGE_STATIC":
        return g.routes(raw)
    corrected=g.replay(raw,starts,params,protect=name!="STAGE_LIVE")
    if name=="STAGE_REC_ONLY":
        return g.routes(corrected,rec_only=True)
    both=g.routes(corrected)
    if name=="STAGE_JOINT_ONLY":
        return np.hsplit(both,2)[1]
    if name not in ("STAGE",S2,"STAGE_LIVE"):
        raise ValueError("unknown variant")
    return both

def fit_stage(g,a,b,b_common,name="STAGE"):
    """A fits the entire reference distribution. B thresholds use a shared subset.
    The call must not include test records. b_common is a mask on natural B endpoints.
    """
    if a.kind!=b.kind or (name==S2)!=(a.kind=="S2"):
        raise ValueError("wrong evidence")
    mask=np.asarray(b_common)
    if mask.shape!=(len(b.r),) or mask.dtype.kind!="b" or not mask.any():
        raise ValueError("common B mask")
    starts=b.check(g)
    # Natural endpoints begin at 63, only complete common endpoints (>=67) calibrate.
    ix=np.arange(len(starts))
    if not np.array_equal(mask,ix-np.maximum.accumulate(np.where(starts,ix,0))>=4):
        raise ValueError("B must omit exactly the first four natural STAGE endpoints in each span")
    mu=a.d.mean(axis=0,dtype=np.float64)
    mapping=tuple(v.copy() for v in a.mapping())
    raw,starts=_mapped(g,a,mu,mapping)
    ps=g.estimate(raw,starts)
    ref=_routes(g,raw,starts,ps,name)
    rawb,sb=_mapped(g,b,mu,mapping)
    yr=_routes(g,rawb,sb,ps,name)
    cal=g.calibrate(ref,yr[mask])
    if q99(g.assess(cal["ref"],yr)[mask])["tau"]!=cal["tau"]:
        raise ValueError("mask or threshold mismatch")
    return dict(name=name,kind=a.kind,mu=mu,mapping=mapping,params=ps,cal=cal)

def score_stage(g,x,fit):
    """Replay *all* natural endpoints; select common keys only after replay."""
    if x.kind!=fit["kind"]:
        raise ValueError("S2/S3 mismatch")
    raw,starts=_mapped(g,x,fit["mu"],fit["mapping"])
    yr=_routes(g,raw,starts,fit["params"],fit["name"])
    cal=fit["cal"]
    score=g.assess(cal["ref"],yr)
    flag=score>cal["tau"]
    if not np.array_equal(flag,(yr>cal["cuts"]).any(axis=1)):
        raise ValueError("compact decision mismatch")
    return score,flag,yr

def locked_effects(g,x,fit):
    if fit["name"]!="STAGE" or x.kind!="S3":
        raise ValueError("lock to full S3 STAGE")
    raw,starts=_mapped(g,x,fit["mu"],fit["mapping"])
    cuts=fit["cal"]["cuts"]
    flags={name:(_routes(g,raw,starts,fit["params"],name)>cuts)
           for name in ("STAGE_STATIC","STAGE_LIVE","STAGE")}
    r,j=np.hsplit(flags["STAGE"],2)
    raw_f,live,stage=(flags[n].any(axis=1) for n in ("STAGE_STATIC","STAGE_LIVE","STAGE"))
    rf,jf=r.any(axis=1),j.any(axis=1)
    if (np.any(live & ~stage) or np.any(stage & ~raw_f) or not np.array_equal(rf|jf,stage)):
        raise ValueError("fixed-cut identity failed")
    return dict(static=raw_f,live=live,stage=stage,r=rf,j=j,protection=stage&~live,
                r_only=rf&~jf,j_only=jf&~rf,both=jf&rf)

def event_counts(flags):
    y=np.asarray(flags)
    if y.dtype.kind!="b" or y.ndim!=1:
        raise ValueError("bool event flags only")
    n=y.size
    if not n:
        return dict(n=0,hit=None,coverage=None,second_coverage=None)
    k=int(y.sum())
    return dict(n=n,hit=10*k>=n,coverage=k/n,second_coverage=float(y[n//2:].mean()))
