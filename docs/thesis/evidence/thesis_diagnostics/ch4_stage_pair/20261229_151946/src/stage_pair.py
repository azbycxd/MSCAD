"""Existing GUARD-01/STAGE and only two matched removals. Uses no event keys or labels."""
from pathlib import Path
import numpy as np
import guard as g
import run_guard as r

def same(x, y, field):
    if not np.array_equal(x, y):
        raise ValueError("Exact reproduction failed: "+field)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def streams(v, mu):
    return g.aggregate(r.prepare(v,mu),v["target"],v["group"])

def rows(raw, starts, ps):
    on=g.replay(raw,starts,ps)
    off=g.replay(raw,starts,ps,protect=False)
    return {"STAGE":g.routes(on), "STAGE_LIVE":g.routes(off),
            "STAGE_REC_ONLY":g.routes(on,rec_only=True)}

def score(model,y):
    ss=g.assess(model["ref"],y)
    aa=(ss>model["tau"])
    same(aa,np.any(y>model["cuts"],axis=1),"compact decision")
    return ss,aa

def fit(ds, A, B, old_state, dest):
    dest=Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    a,b=r.data(A,ds,"A"),r.data(B,ds,"B")
    r.verify_map(a,b)
    frozen=load(old_state)
    for k,v in (("schema",r.SCHEMA),("W",g.W),("dataset",ds)):
        same(frozen[k],v,k)
    r.verify_map(a,frozen)
    mu=a["d3"].mean(axis=0,dtype=np.float64)
    same(mu,frozen["mu"],"mu")
    u=streams(a,mu)
    ps=g.estimate(u,a["starts"])
    for k,v in vars(ps).items():
        same(v,frozen["ps_"+k],k)
    aa=rows(u,a["starts"],ps)
    bb=rows(streams(b,mu),b["starts"],ps)
    params={k:a[k] for k in r.MAP}
    params.update(dataset=ds,mu=mu,W=g.W,**vars(ps))
    for name in aa:
        d=g.calibrate(aa[name],bb[name])
        for k,v in d.items():
            if name=="STAGE":
                same(frozen[name+"_"+k],v,"STAGE "+k)
            params[name+"_"+k]=v
    r.save(dest/"freeze.npz",**params)

def evaluate_blind(ds, T, old_pred, frozen_file, dest):
    old_pred,dest=Path(old_pred),Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    state=load(frozen_file)
    same(state["dataset"],ds,"dataset")
    same(state["W"],g.W,"W")
    t=r.data(T,ds,"T")
    r.verify_map(t,state)
    keys=load(old_pred/"keys.npz")
    for k in (*r.KEYS,*r.MAP,"starts","dataset"):
        same(keys[k],t[k],k)
    ps=g.Params(*(state[k] for k in ("c","upper","edge")))
    raw=streams(t,state["mu"])
    y=rows(raw,t["starts"],ps)
    old=load(old_pred/"STAGE.npz")
    same(old["method"],"STAGE","method")
    same(old["dataset"],ds,"STAGE dataset")
    same(y["STAGE"],old["routes"],"STAGE routes")
    ctrls={}
    for name in y:
        model={k:state[name+"_"+k] for k in ("ref","tau","cuts")}
        ss,flag=score(model,y[name])
        if name=="STAGE":
            same(ss,old["score"],"STAGE score")
            same(flag,old["flag"],"STAGE alarm")
        else:
            ctrls[name]=(ss,flag)
    cuts=state["STAGE_cuts"]
    route=y["STAGE"]>cuts
    m=route.shape[1]//2
    fixed=dict(live=(y["STAGE_LIVE"]>cuts).any(axis=1),
               stage=route.any(axis=1), raw=(g.routes(raw)>cuts).any(axis=1),
               r=route[:,:m].any(axis=1), j=route[:,m:].any(axis=1))
    same(fixed["stage"],old["flag"],"locked")
    same(fixed["r"]|fixed["j"],fixed["stage"],"union")
    if (fixed["live"] & ~fixed["stage"]).any() or (fixed["stage"] & ~fixed["raw"]).any():
        raise ValueError("nested alarm violation")
    for name,(ss,flag) in ctrls.items():
        r.save(dest/(name+".npz"),dataset=ds,method=name,score=ss,flag=flag)
    r.save(dest/"fixed.npz",**fixed)
    r.save(dest/"keys.npz",**keys)
