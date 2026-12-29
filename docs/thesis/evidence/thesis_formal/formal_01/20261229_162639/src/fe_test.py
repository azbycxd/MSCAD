"""Verify streaming formulas with synthetic numbers before actual efficiency benchmarking."""
from fe_common import *
from fe_worker import Online
def test(d):
    g=fc.guard(P)
    rng=np.random.default_rng(1)
    C=6;T=2;n=1217
    x=rng.uniform(0,3,(n,C))
    prec=np.float64 if d=='hai' else np.float32
    sources=np.array([[1,4],[2,-1]])
    targets=np.array([0,1])
    params={'dual.target':targets,'dual.cross_sources':sources,
            'dual.mean':np.zeros(C,dtype=prec),'dual.scale':np.ones(C,dtype=prec),
            'dual.self_w':rng.normal(size=(T,5)),'dual.self_b':rng.normal(size=T),
            'dual.cross_w':rng.normal(size=(T,12)),'dual.cross_b':rng.normal(size=T),
            'dual.s3_med':np.ones(T),'dual.s3_scale':np.full(T,2.),'tau':np.array(3.),'names':np.array(list("ABCDEF"))}
    params['dual.cross_w'][1,6:]=0.
    stepper=Online(d,'DUAL','cpu',None,params,None)
    y=[stepper.step(row) for row in x]
    assert all(s is None for s in y[:30])
    scores=np.array([v[0] for v in y[30:]])
    z=x.astype(prec).astype(np.float64)
    t=np.arange(30,n)
    a=np.empty((len(t),T));c=np.empty_like(a)
    for j,idx in enumerate(targets):
        s=np.column_stack([z[t-k,idx] for k in [1,5,10,20,30]])
        f=np.column_stack([z[t-k,source] for source in sources[j] if source>=0 for k in [0,1,5,10,20,30]])
        a[:,j]=s@params['dual.self_w'][j]+params['dual.self_b'][j]
        c[:,j]=f@params['dual.cross_w'][j,:f.shape[1]]+params['dual.cross_b'][j]
    ref=fc.dual_score(np.abs(a-c),(np.ones(T),np.full(T,2.)))
    np.testing.assert_allclose(scores,ref,atol=1e-12,rtol=0)
    stepper.reset()
    assert y==[stepper.step(row) for row in x]
    r=np.abs(x)
    s=np.abs(a-c)
    group=np.array([1,1,1,2,3,3])
    keys=tuple(np.arange(n-63,dtype=np.int64)+j if j else np.ones(n-63,dtype=np.int64) for j in [0,63,88888])
    data=fc.Batch(r[63:],s[33:],targets,group,params['names'],keys)
    fit=fc.fit_stage(g,data,data,np.arange(n-63)>=4)
    hist_score,hist_alarm,_=fc.score_stage(g,data,fit)
    stream=g.Streaming(fit['params'])
    rows=[]
    for i in range(n-63):
        inp=g.aggregate(g.pack(data.r[i:i+1],data.d[i:i+1],fit['mu'],targets,group),targets,group)[0]
        rows.append(g.routes(stream.step(inp)[None])[0])
    routes=np.stack(rows)
    nref=float(len(fit['cal']['ref'])+1)
    v=np.array([-np.log10((nref-max(np.searchsorted(col,q,side='left') for col,q in zip(fit['cal']['ref'].T,row)))/nref) for row in routes])
    assert np.array_equal(v,g.assess(fit['cal']['ref'],routes))
    assert np.array_equal(v>fit['cal']['tau'],(routes>fit['cal']['cuts']).any(1))
    # GDN four-point trailing sum using four preceding partial sums.
    errors=rng.normal(size=(1154,C));roll=np.zeros((4,C));acc=np.zeros(C);got=[]
    for j,e in enumerate(errors):
        acc+=e
        val=(acc-roll[j%4])/4.
        roll[j%4]=acc
        if j>=3:got.append(val)
    expected=np.cumsum(errors,axis=0)
    q=expected[3:].copy();q[1:]-=expected[:-4]
    assert np.array_equal(np.array(got),q/4.)
    return dict(dataset=d,dual_max_abs_diff=float(np.max(np.abs(scores-ref))),dual_reset_exact=True,rank_and_alarms_exact_same_routes=True,gdn_exact=True)
if __name__=='__main__':
    corecheck()
    result=[test(d) for d in DS]
    print(result,flush=True)
    dump(mn/'fe_unit.json',dict(nature=TAG,at=time0(),result=result,files={**codepins(),**ha([Path(__file__)])}))
