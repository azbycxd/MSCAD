"""Freeze on A/B, then score T. No labels accepted in data files.
Do not merge the outputs with historical arrays without key checks."""
from pathlib import Path
import argparse
import numpy as np
import guard as g

SIZE={'hai': (79,54,4,92067,92067,358488), 'swat': (51,15,6,49468,49469,449793)}
SCHEMA="CH4-GUARD-01-V1"
KEYS=('seg','row','sec')
MAP=('names','target','group')


def save(path, **d):
    with Path(path).open('xb') as file:
        np.savez(file,**d)


def data(path,dataset,role):
    fields={'dataset','role','r','d3',*KEYS,*MAP}
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=fields or len(f.files)!=len(fields):
            raise ValueError('unexpected NPZ fields (must be label-free)')
        x={k:f[k] for k in f.files}
    if x['dataset'].item()!=dataset or x['role'].item()!=role:
        raise ValueError('wrong dataset or role')
    n1,n2,ng,na,nb,nt=SIZE[dataset]
    n={'A':na,'B':nb,'T':nt}[role]
    if (x['r'].shape!=(n,n1) or x['d3'].shape!=(n,n2)
        or x['r'].dtype!=np.float64 or x['d3'].dtype!=np.float64
        or len(np.unique(x['group']))!=ng or x['names'].shape!=(n1,)
        or x['names'].dtype.kind!='U' or len(set(x['names']))!=n1
        or not all(k.strip() for k in x['names'].tolist())):
        raise ValueError('invalid dimensions, numeric types or column names')
    for a in ('r','d3'):
        g.matrix(x[a])
    x['starts']=g.key_starts(*(x[s] for s in KEYS))
    if len(x['starts'])!=n:
        raise ValueError('wrong key count')
    return x


def verify_map(x,y):
    for k in MAP:
        if not np.array_equal(x[k],y[k]):
            raise ValueError('check bound mapping '+k)


def prepare(x,mu):
    return g.pack(x['r'],x['d3'],mu,x['target'],x['group'])


def freeze(dataset,a,b,out):
    a=data(a,dataset,'A')
    b=data(b,dataset,'B')
    verify_map(a,b)
    target,group=a['target'],a['group']
    mu=a['d3'].mean(axis=0,dtype=np.float64)
    xa,xb=prepare(a,mu),prepare(b,mu)
    px=g.estimate(xa,a['starts'])
    ps=g.estimate(g.aggregate(xa,target,group),a['starts'])
    ya=g.compute(xa,a['starts'],target,group,px,ps)
    yb=g.compute(xb,b['starts'],target,group,px,ps)
    d=dict(schema=SCHEMA,dataset=dataset,W=g.W,mu=mu,**{k:a[k] for k in MAP})
    for name,p in [('px',px),('ps',ps)]:
        d.update({name+'_'+k:v for k,v in vars(p).items()})
    for name in g.ROWS:
        f=g.calibrate(ya[name],yb[name])
        d.update({name+'_'+k:v for k,v in f.items()})
        print(dataset,name,'B >',f['b_gt'],'/',len(xb),'B ==',f['b_eq'],'tau',f['tau'],'saturated',f['saturated'])
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    save(out/'state.npz',**d)


def score(dataset,t,states,out):
    t=data(t,dataset,'T')
    with np.load(Path(states)/'state.npz',allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    if d['dataset'].item()!=dataset or d['W'].item()!=g.W or d['schema'].item()!=SCHEMA:
        raise ValueError('wrong frozen settings')
    verify_map(t,d)
    pars=[g.Params(*(d[name+'_'+k] for k in ('c','upper','edge'))) for name in ('px','ps')]
    states={name:{k:d[name+'_'+k] for k in ('ref','tau','cuts')} for name in g.ROWS}
    x=prepare(t,d['mu'])
    log=[]
    y=g.compute(x,t['starts'],t['target'],t['group'],*pars,logs=log)
    rows,lock=g.decisions(y,states)
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    save(out/'keys.npz',schema=SCHEMA,dataset=dataset,**{k:t[k] for k in (*KEYS,*MAP,'starts')})
    for name in g.ROWS:
        s=rows[name]
        print(dataset,name,len(x),int(s['flag'].sum()))
        save(out/(name+'.npz'),method=name,dataset=dataset,**s,routes=y[name])
    save(out/'locked.npz',dataset=dataset,**lock)
    save(out/'block_end.npz',dataset=dataset,
         end_inclusive=np.concatenate([np.arange(lo+g.W-1,hi,g.W,dtype=np.int64) for lo,hi,*_ in log]),
         **{k:np.concatenate([z[j] for z in log]) for j,k in enumerate(('m','live','used_next','active_next'),2)})
    # No time keys or labels are generated. Each trace row is the state after the indicated endpoint.


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','score'])
    p.add_argument('dataset',choices=['hai','swat'])
    for k in ('a','b','test','states','out'):
        p.add_argument('--'+k,type=Path,required=k=='out')
    x=p.parse_args()
    if x.action=='freeze':
        if not x.a or not x.b or x.test or x.states:
            p.error('freeze needs --a --b --out only')
        freeze(x.dataset,x.a,x.b,x.out)
    else:
        if x.a or x.b or not x.test or not x.states:
            p.error('score needs --test --states --out only')
        score(x.dataset,x.test,x.states,x.out)


if __name__=='__main__':
    cli()
