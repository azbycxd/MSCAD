import numpy as np, tempfile
from pathlib import Path
import stage_pair as p
import run_guard as r
import guard as g

def single(ds,full=False):
    prng=np.random.default_rng(48)
    old=r.SIZE[ds]
    if not full:
        r.SIZE[ds]=(*old[:3],1583,1459,3510)
    c,d,ng,na,nb,nt=r.SIZE[ds]
    with tempfile.TemporaryDirectory() as fld:
        q=Path(fld)
        for role,n in zip("ABT",[na,nb,nt]):
            ix=np.arange(n)
            a=dict(dataset=ds,role=role,row=ix,sec=ix+10*(ix>n//2),seg=1*(ix>n//3),
                   names=np.array(["X"+str(i) for i in range(c)]),target=np.arange(d),
                   group=np.arange(c)%ng,r=prng.random((n,c)),d3=prng.random((n,d)))
            if role=="T":
                a["r"][n//4:,1]+=15
                a["d3"][n//2+250:n//2+660,2]+=18
            r.save(q/(role+".npz"),**a)
            del a
        r.freeze(ds,q/"A.npz",q/"B.npz",q/"s")
        r.score(ds,q/"T.npz",q/"s",q/"old")
        p.fit(ds,q/"A.npz",q/"B.npz",q/"s/state.npz",q/"new")
        p.evaluate_blind(ds,q/"T.npz",q/"old",q/"new/freeze.npz",q/"new/pred")
        d1=p.load(q/"new/pred/fixed.npz")
        assert (d1["stage"] & ~d1["live"]).any()
        assert not (d1["live"] & ~d1["stage"]).any()
        for nm in ["STAGE_LIVE","STAGE_REC_ONLY"]:
            row=p.load(q/("new/pred/"+nm+".npz"))
            assert row["flag"].shape==row["score"].shape==(nt,)
        if not full:
            b=p.load(q/"old/keys.npz")
            b["row"][8]+=1
            (q/"old/keys.npz").unlink()
            r.save(q/"old/keys.npz",**b)
            try:
                p.evaluate_blind(ds,q/"T.npz",q/"old",q/"new/freeze.npz",q/"bad")
            except ValueError as exc:
                assert "row" in str(exc)
            else:
                raise AssertionError("Did not reject wrong endpoint key")
    r.SIZE[ds]=old
    print("PASS",ds,na,nb,nt)
if __name__=="__main__":
    import sys
    for ds in r.SIZE:
        single(ds,"--full" in sys.argv)
