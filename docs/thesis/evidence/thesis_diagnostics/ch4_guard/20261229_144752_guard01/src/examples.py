"""Deterministic mechanism checks and noise stress. No benchmark or training files."""
import numpy as np
import guard as g


def manual(n=1):
    return g.Params(*(np.full(n,b) for b in (2.,3.,0.5)))


def replay(values, p, use=True):
    x=np.repeat(np.asarray(values,dtype=float).reshape(-1,len(p.c)), g.W,axis=0)
    return g.replay(x,np.arange(len(x))==0,p,use)[::g.W]


def exact():
    print('SYNTHETIC: last four block values. c=2, upper=3, edge=0.5')
    ramp=[2.]*6+[2.5,3.,3.5,4.,4.5,5.,5.5]+[6.]*12
    step=[2.]*6+[6.]*19
    wave=[2.]*6+[6.,5.]*10
    reset=step+[2.]*6
    for name,path in [('slow',ramp),('jump',step),('wave',wave),('recovery',reset)]:
        print(name,'raw',path[-4:],'live',replay(path,manual(),False)[-4:,0].tolist(),
              'protected',replay(path,manual())[-4:,0].tolist())
    pair=np.column_stack((ramp+[2.]*16,[2.]*len(ramp)+[6.]*16))
    late=replay(pair,manual(2)).mean(axis=1)
    early=replay(pair.mean(axis=1),manual())[:,0]
    print('source swap: raw means pre/post',pair[[-17,-1]].mean(axis=1),
          'stage first',early[[-17,-1]],'channel first',late[[-17,-1]])
    print('A normal switch identical to a fault step always has the same output as that fault.')
    print('Similarly, an attack identical to a slow drift is learned as background.')


def stress():
    # Score-level experiment. R=2 plus stationary iid noise. Separate training and trial draws.
    rng=np.random.default_rng(20261229)
    a=2+rng.uniform(-.2,.2,size=(4096*g.W,1))
    p=g.estimate(a,np.arange(len(a))==0)
    count=256
    n=128*g.W
    k=np.arange(n)
    begins=16*g.W+(np.arange(count)%g.W)
    t=k[None,:]-begins[:,None]
    eps=rng.uniform(-.2,.2,size=(count,n))
    flat=(t>=0).astype(float)
    ramps=np.clip(t/(64*g.W),0.,1.)
    jump=4*flat
    wiggle=(4-(t//g.W)%2)*flat
    cases={'stationary':0.*flat, 'gradual':4*ramps, 'sustained':jump,
           'oscillating':wiggle, 'jump_after_drift':4*ramps+4*(t>=80*g.W),'normal_step_same':jump,'slow_attack_same':4*ramps,
           'brief_pulse':4*((t>=0)&(t<8)), 'high_at_start':4+0.*flat}
    st=np.arange(n*count)%n==0
    print('STRESS: 256 episodes of 128 blocks, 16 onset phases. Frozen A only',
          *[round(float(v[0]),6) for v in (p.c,p.upper,p.edge)])
    print('Last 16 blocks, mean corrected score minus 2, median across episodes (p10, p90)')
    for name,change in cases.items():
        x=(2+eps+change).reshape(-1,1)
        result=[]
        for protect in (False,True):
            z=g.replay(x,st,p,protect).reshape(count,n)
            v=z[:,-16*g.W:].mean(axis=1)-2
            result.append(np.round(np.quantile(v,[.50,.10,.90]),4).tolist())
        print(name, 'LIVE', result[0], 'MAIN', result[1])


if __name__=='__main__':
    exact()
    stress()
