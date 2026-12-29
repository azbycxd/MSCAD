"""Offline integrity checks on unlabelled outputs only."""
from gbase import *
def arrays(ds):
    root=R/ds
    state=npz(root/'states/state.npz')
    inp=run.data(root/'T.npz',ds,'T')
    run.verify_map(inp,state)
    pred=root/'pred'
    key=npz(pred/'keys.npz')
    for k in (*run.KEYS,*run.MAP,'starts'):eq(inp[k],key[k],k)
    return state,inp,pred
def raw_cols(t,st):
    return run.prepare(t,st['mu'])
def offsets(t,tr):
    z=np.searchsorted(tr['end_inclusive'],np.arange(len(t['row'])),side='left')-1
    for lo,hi in g.segments(t['starts'],len(z)):
        z[lo:min(lo+g.W,hi)]=-1
    return z
def validate(ds):
    state,t,pred=arrays(ds)
    groups=t['group'];target=t['target'];ng=len(np.unique(groups));n=len(t['row'])
    tr=npz(pred/'block_end.npz')
    lock=npz(pred/'locked.npz')
    eq(lock['dataset'].item(),ds,'dataset')
    x=raw_cols(t,state);stage=g.aggregate(x,target,groups);raw=g.routes(stage)
    eq(np.any(raw>state['MAIN_cuts'],axis=1),lock['raw'],'raw')
    st=t['starts'];segs=g.segments(st,n)
    ends=np.concatenate([np.arange(lo+g.W-1,hi,g.W) for lo,hi in segs])
    eq(ends,tr['end_inclusive'],'blocks')
    eq(np.concatenate([g.levels(x[a:b]) for a,b in segs]),tr['m'],'medians')
    assert not np.any(tr['used_next']>tr['live']+1e-11)
    eq(tr['used_next'][~tr['active_next']],tr['live'][~tr['active_next']],'inactive')
    for k in ['px','ps']:
        p=g.Params(*[state[k+'_'+a] for a in ('c','upper','edge')])
        q=x if k=='px' else stage
        stream=g.Streaming(p)
        online=np.empty_like(q)
        z=offsets(t,tr)
        # Independent online output on the complete stream, including every partial tail.
        for lo,hi in segs:
            for a in range(lo,hi,4096):
                b=min(hi,a+4096)
                seq=np.stack([stream.step(q[i],bool(st[i])) for i in range(a,b)])
                if k=='px':
                    ix=z[a:b]
                    want=np.maximum(0.,q[a:b]-np.where((ix>=0)[:,None],tr['used_next'][ix],0.))
                    eq(seq,want,'point stream vs previous block end')
                    online[a:b]=seq
                else:online[a:b]=seq
            # Only earlier samples visible. Retain every segment reset, interior boundary and one partial prefix.
            for length in (1,15,16,17,47,48,49,79,80,81,127,209):
                j=min(hi,lo+length)
                u=g.replay(q[lo:j],st[lo:j],p)
                eq(u,online[lo:j],'pointwise prefix before reduction')
        # NumPy may change the reduction order for single-row arrays. Match the real full-array shape.
        expect=g.aggregate(online,target,groups) if k=='px' else online
        del online
        with np.load(pred/('MAIN.npz' if k=='px' else 'STAGE.npz'),allow_pickle=False) as f:
            eq(g.routes(expect),f['routes'],'all online vs batch')
    saved={}
    for name in g.ROWS:
        rec=npz(pred/(name+'.npz'))
        assert rec['method'].item()==name and rec['dataset'].item()==ds
        y=rec['routes'];ref=state[name+'_ref'];tau=state[name+'_tau'];cuts=state[name+'_cuts']
        assert np.isfinite(y).all() and np.isfinite(rec['score']).all() and len(y)==n
        eq(ce.P.score(ref,y),rec['score'],'independent historical scoring')
        eq(rec['flag'],rec['score']>tau,'strict score')
        eq(rec['flag'],np.any(y>cuts,axis=1),'compact')
        sat=(y>ref[-1]).any(axis=1)
        eq(sat,rec['score']==-np.log10(1./(1+len(ref))),'saturation')
        saved[name]=dict(saturated=int(sat.sum()),equal=int((rec['score']==tau).sum()),n=n)
        if name=='MAIN':
            main=y
            eq(lock['main'],rec['flag'],'main')
            for i,key in enumerate(['rec_route','joint_route']):
                sl=slice(i*ng,(i+1)*ng)
                eq(lock[key],np.any(y[:,sl]>cuts[sl],axis=1),key)
        if name=='REC':
            eq(y,main[:,:ng],'REC reused')
        if name=='LIVE':
            live=y
            for a in range(0,n,8192):
                b=min(n,a+8192);ix=z[a:b]
                v=np.maximum(0,x[a:b]-np.where((ix>=0)[:,None],tr['live'][ix],0))
                eq(g.routes(g.aggregate(v,target,groups)),live[a:b],'unprotected trace')
    for key,y in [('live',live),('main',main),('raw',raw)]:
        eq(g.assess(state['MAIN_ref'],y)>state['MAIN_tau'],lock[key],'fixed boundary '+key)
    assert not np.any(lock['live']&~lock['main']) and not np.any(lock['main']&~lock['raw'])
    eq(lock['main'],lock['rec_route']|lock['joint_route'],'union')
    print(ds,'T',n,'reset',len(segs),'tails',[(j-i)%g.W for i,j in segs],'matched',flush=True)
    return dict(online_per_path=n,paths=['per_sensor','stage'],segments=len(segs),prefixes=len(segs)*24,
        tail_lengths=[int((j-i)%g.W) for i,j in segs],full_blocks=len(ends),lock_reversals=0,union_errors=0,methods=saved,
        order_inversions=[int((live>main).sum()),int((main>raw).sum())])
def verify_all():
    scored();gitcheck()
    results={ds:validate(ds) for ds in dslist}
    dump('attempt02/checks.json',dict(datasets=results,label_access=False,at=now(),score_lock=sha(R/'scores_lock.json'),verify_code=sha(Path(__file__))))
if __name__=='__main__':action(verify_all)
