"""Label-free verification of frozen state, causality, nested comparisons and nonzero updates."""
from bridge import *
def verify_scores():
    load_lock()
    sc=rd(R/'logs/scores_lock.json')
    assert sc['normal_sha']==sha(R/'normal_freeze.json') and sc['T_meta']==sha(R/'logs/T_inputs.json')
    for f,h in sc['files'].items():assert sha(R/f)==h
    return sc
def updates(ds,inp,st,j):
    # Trace after scoring, retain all full blocks, including a last completed block with no successor.
    raw=app.pair(inp,'D3')
    jj,log=alg.replay(raw,inp['starts'],st.bg,'joint',True)
    eq(j,jj,'joint trace')
    q=st.bg.limit;active=q>0
    vlist=[];indices=[];own=[];joint=[];ratio=[]
    for i,end,h,u,coef,h2 in log:
        if inp['starts'][i]:
            prev=np.zeros_like(q)
            assert np.all(h==0)
        if u is None:continue
        assert end-i==64
        eq(u,np.maximum(0,np.median(raw[i:end],axis=0)-st.bg.center),'original block data')
        v=np.maximum(0,u-prev)
        _,o=alg._update(u,prev,h,q,'own')
        a=np.minimum(q,o*v);b=np.minimum(q,coef*v)
        eq(h2,np.where(active,np.minimum(u,h+b),0.),'joint state')
        assert np.all(b<=a)
        own.append(a);joint.append(b);vlist.append(v);ratio.append((coef<o)&active&(v>0))
        indices.append(i);prev=u
    v,own,joint,ratio=map(np.asarray,(vlist,own,joint,ratio))
    assert len(v)==stats(inp)['blocks']
    unequal=own!=joint
    app.save_npz(R/ds/'admissions.npz',block_start=np.array(indices),group=inp['groups'],limit=q,increment=v,own=own,joint=joint,strict_ratio_change=ratio)
    report=[]
    for g,G in enumerate(inp['groups']):
        rec=dict(dataset=ds,group=int(G),blocks=len(v),q_R=q[g,0],q_D=q[g,1])
        for suffix,k in [('R',0),('D',1),('either',None)]:
            mask=unequal[:,g].any(1) if k is None else unequal[:,g,k]
            alt=ratio[:,g].any(1) if k is None else ratio[:,g,k]
            rec['changed_'+suffix]=int(mask.sum());rec['rate_'+suffix]=float(mask.mean())
            rec['ratio_changed_'+suffix]=int(alt.sum())
        report.append(rec)
    return report
def prefix_tests(inp,x,j,st,mid=False):
    test=0
    for lo,hi in runs(inp):
        n=hi-lo
        eq(j[lo:min(lo+64,hi)],x[lo:min(lo+64,hi)].sum(axis=2),'cold start')
        cuts={1,63,64,65,n-1,n}
        if mid:cuts.add(n//2)
        for q in sorted(k for k in cuts if 0<k<=n):
            sl=slice(lo,lo+q)
            eq(alg.replay(x[sl],inp['starts'][sl],st.bg,st.mode),j[sl],'prefix')
            test+=1
    return test
def audit(ds):
    root=R/ds
    t=app.load_input(root/'T.npz',ds,'T')
    with np.load(root/'scores/keys.npz',allow_pickle=False) as a:
        for k in a.files:eq(a[k],t[k],'saved key '+k)
    st0=app.read_state(root/'frozen','S3_constant',t['groups'],ds)
    log={};comparisons=[];prefix=0
    for name in methods(ds):
        st=app.read_state(root/'frozen',name,t['groups'],ds)
        with np.load(root/'scores'/(name+'.npz'),allow_pickle=False) as sv:
            j,score,flag=[sv[k] for k in ('J','score','flag')]
            assert sv['method'].item()==name and sv['dataset'].item()==ds
            assert len(j)==len(t['row']) and np.isfinite(score).all()
            eq(ce.P.score(st.ref,j),score,'historical evidence engine')
            eq(np.any(j>st.cuts,axis=1),flag,'raw limits')
            eq(score>st.tau,flag,'strict score')
            sat=np.any(j>st.ref[-1],axis=1)
            eq(sat,score==-np.log10(1./(len(st.ref)+1.)),'saturation')
            if name in static:
                with np.load(ce.C/f'{ds}_scores.npz') as old:
                    eq(score,old[name],'static reproduction')
                    eq(flag,old[name+'_alarm'],'static reproduction flag')
            if name in S3:
                eq(sv['locked_flag'],alg.evidence(st0.ref,j)>st0.tau,'locked exact')
            x=app.pair(t,app.ROWS[name][0])
            prefix+=prefix_tests(t,x,j,st)
            if name=='S3_joint':
                counts=updates(ds,t,st,j)
                for role in ['A','B']:
                    ab=app.load_input(root/(role+'.npz'),ds,role)
                    xx=app.pair(ab,'D3')
                    y=alg.replay(xx,ab['starts'],st.bg,st.mode)
                    prefix+=prefix_tests(ab,xx,y,st,True)
                    if role=='A':eq(np.sort(y,axis=0),st.ref,'joint reference')
            log[name]=dict(saturation_count=int(sat.sum()),points=int(len(j)),score_sha=arrsha(score),flag_sha=arrsha(flag))
    chain=['S3_free','S3_own','S3_joint','S3_constant']
    for a,b in zip(chain,chain[1:]):
        with np.load(root/'scores'/(a+'.npz')) as left,np.load(root/'scores'/(b+'.npz')) as right:
            gap=left['J']-right['J'];bad=left['locked_flag'] & ~right['locked_flag']
            comparisons.append(dict(lower=a,upper=b,raw_reversals=int((gap>0).sum()),max_excess=float(gap.max(initial=0)),alarm_reversals=int(bad.sum())))
            assert not bad.any() and np.max(gap)<=1e-12
    return dict(methods=log,chain=comparisons,prefix_tests=prefix),counts
def audit_all():
    verify_scores()
    data={};records=[]
    for ds in dslist:
        v,counts=audit(ds);data[ds]=v;records.extend(counts)
        print(ds,v['prefix_tests'],v['chain'],flush=True)
    tab('block_updates.csv',records)
    dump(R/'score_checks.json',dict(datasets=data,score_lock=sha(R/'logs/scores_lock.json'),label_access=False,script_sha=sha(Path(__file__)),at=now()))
if __name__=='__main__':invoke(audit_all)
