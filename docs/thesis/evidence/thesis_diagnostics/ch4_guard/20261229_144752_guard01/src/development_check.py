"""Reproduce a pre-real-data defect on exactly the same artificial traces.
No threshold hand search. This file never opens a real dataset or writes a model.
"""
import numpy as np
import guard as g


def first_version(x,starts,p):
    y=x.copy()
    for a,b in g.segments(starts,len(x)):
        m=g.levels(x[a:b])
        L,H,E=g.edges(m)
        live=np.zeros_like(m)
        live[2:]=g.offset(np.minimum.reduce([m[:-2],m[1:-1],m[2:]]),p)
        h=live.copy()
        lock=False
        for j in range(len(L)):
            k=j+4
            if lock:
                if max(m[k,0],m[k-1,0])<=back:
                    lock=False
            elif H[j,0]>p.upper[0]>0 and E[j,0]>p.edge[0]:
                low=g.offset(L[j],p)[0]
                high=g.offset(H[j],p)[0]
                back=max(L[j,0]+p.edge[0],p.upper[0])
                lock=True
            if lock:
                h[k,0]=min(low,live[k,0])+max(live[k,0]-high,0.)
        y[a+g.W:b]-=np.repeat(h[:-1],g.W,axis=0)
    return np.maximum(y,0.)


def shift01_single(x,starts,a):
    # Exact scalar specialization of historical SHIFT-01 for one R stream and D=0.
    # Original blocks are 64. The normal reference in this toy case is a single segment.
    m=np.median(a.reshape(-1,64),axis=1)
    c=np.median(m)
    q=np.quantile(np.abs(np.diff(m)),.99,method='linear')
    y=x.copy()
    for i,j in g.segments(starts,len(x)):
        h=prev=0.
        for t in range(i,j,64):
            y[t:t+64]=np.maximum(0.,x[t:t+64]-h)
            level=max(0.,np.median(x[t:t+64])-c)
            h=min(level,h+min(q,max(0.,level-prev))) if q>0 else 0.
            prev=level
    return y


def experiment(extra=False):
    rng=np.random.default_rng(20261230 if extra else 20261229)
    count=256
    w=g.W
    n=128*w
    def error(batch,size):
        if not extra:
            return rng.uniform(-.2,.2,size=(batch,size))
        # AR(1) with marginal sd 0.2 and coefficient 0.9, time dependency between points.
        a=rng.normal(size=(batch,size))*.2
        a[:,1:]*=np.sqrt(1-.9**2)
        for j in range(1,size):
            a[:,j]+=.9*a[:,j-1]
        return a
    a=2+error(1,4096*w).T
    p=g.estimate(a,np.arange(len(a))==0)
    z=g.Params(p.c,p.upper,np.quantile(g.edges(g.levels(a))[2],.99,axis=0,method="linear"))
    t=np.arange(n)[None,:]-(16*w+(np.arange(count)%w))[:,None]
    base=2+error(count,n)+4*np.clip(t/(64*w),0.,1.)
    starts=np.arange(n*count)%n==0
    def summary(name,y,inc):
        h=y.reshape(count,n)[:,-16*w:].mean(axis=1)-2.
        print(name, 'median_excess',round(float(np.median(h)),6),'p10-p90',
              np.round(np.quantile(h,[.1,.9]),5), 'excess>=half_step',int(np.sum(h >= inc/2.)) if inc else '-')
    print('SYNTHETIC', 'AR1' if extra else 'uniform','episodes',count)
    ref={}
    for inc in [0.,4.]:
        x=(base+inc*(t>=80*w)).reshape(-1,1)
        print('Normal drift + step of',inc)
        for name,y in [('SHIFT01_scalar',shift01_single(x,starts,a)),('initial',first_version(x,starts,z)),('final',g.replay(x,starts,p))]:
            summary(name,y,inc)
            end=y.reshape(count,n)[:,-16*w:].mean(axis=1)
            if inc==0.:
                ref[name]=end
            else:
                change=end-ref[name]
                print('paired final window increment, same noise and drift:',name,
                      'median',round(float(np.median(change)),6),'p10-p90',
                      np.round(np.quantile(change,[.1,.9]),5),'difference>=2',int((change>=2).sum()))


if __name__=='__main__':
    experiment(False)
    experiment(True)
