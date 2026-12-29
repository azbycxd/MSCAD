"""Synthetic NPZ check only. Run in a temporary folder. No user data."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
import run_guard as r
import guard as g


def check(ds,small=False):
    rng=np.random.default_rng(20261229)
    old=r.SIZE[ds]
    if small:
        r.SIZE[ds]=(*old[:3],241,193,391)
    c,d,ng,na,nb,nt=r.SIZE[ds]
    with tempfile.TemporaryDirectory() as folder:
        f=Path(folder)
        for role,n in zip('ABT',(na,nb,nt)):
            row=np.arange(n)
            sec=row+10*(row>n//2)
            v=dict(dataset=ds,role=role,row=row,sec=sec,seg=(row>n//3).astype(int),
                   names=np.array(['C'+str(i) for i in range(c)]),target=np.arange(d),group=np.arange(c)%ng,
                   r=rng.random((n,c)),d3=rng.random((n,d)))
            if role=='T':
                v['r'][-n//3:,1]+=2.0
            r.save(f/(role+'.npz'),**v)
            del v
        r.freeze(ds,f/'A.npz',f/'B.npz',f/'s')
        r.score(ds,f/'T.npz',f/'s',f/'pred')
        with np.load(f/'pred'/'locked.npz') as lk:
            assert lk['main'].shape==(nt,)
            assert not (lk['live'] & ~lk['main']).any()
            assert not (lk['main'] & ~lk['raw']).any()
            assert np.array_equal(lk['main'],lk['rec_route']|lk['joint_route'])
            for name in g.ROWS:
                with np.load(f/'pred'/(name+'.npz')) as m:
                    assert m['score'].shape==(nt,) and np.isfinite(m['score']).all()
                    if name=='MAIN':
                        assert np.array_equal(m['flag'],lk['main'])
        with np.load(f/'pred'/'block_end.npz') as tr:
            assert tr['used_next'].shape==(len(tr['end_inclusive']),c+d)
            assert (tr['used_next']<=tr['live']+1e-10).all()
    r.SIZE[ds]=old
    print('PASS SYNTHETIC',ds,na,nb,nt,c,d,ng)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    for dataset in r.SIZE:
        check(dataset,not a.full)
