"""FORMAL-01 data and DUAL independent readback from saved no-label predictions. No estimator calls."""
from fd_data import *
from fd_score import METHODS
import gc
def require_check(ds):
    cfg=js(M/f'fd_{ds}_score_lock.json')
    norm=js(M/f'fd_{ds}_normal_lock.json')
    assert cfg['normal']==sha(M/f'fd_{ds}_normal_lock.json') and norm['at']<=cfg['start']
    for pins in [norm['items'],cfg['scores'],js(M/f'fd_{ds}_source.json')['inputs'],js(M/f'fd_{ds}_gate_plan.json')['pins'],js(M/f'fd_{ds}_score_protocol.json')['code']]:
        assert all(sha(P/path)==digest for path,digest in pins.items())
    thresholds={r['method']:r for r in norm['thresholds']}
    allchecks={};cnt=0;explain={}
    for role in 'ABT':
        roleset=load(C/f'{ds}_{role}_keys.npz')
        valid=roleset['local']>=30;common=roleset['local']>=67;idx=common[valid]
        saved=load(C/f'fd_{ds}_{role}_natural.npz')
        f=load(C/f'{ds}_{role}_dual.npz')
        checks=js(M/f'fd_{ds}_{role}_checks.json')
        assert np.array_equal(saved['common'],idx)
        assert sha(C/f'{ds}_{role}_dual.npz')==checks['columns']['full']['dual_sha']
        assert all(np.array_equal(saved[k],roleset[k][valid]) and np.array_equal(saved[k],f[k]) for k in ('seg','row','sec'))
        assert len(np.unique(saved['sec']))==int(valid.sum())
        for leg,plan in METHODS.items():
            q=load(C/f'fd_{ds}_{leg}_coef.npz')
            q['all']=np.ones(len(q['target']),bool)
            path=C/f'fd_{ds}_{role}_{leg}_pred.npz'
            assert sha(path)==checks['columns'][leg]['predictions']
            v=load(path)
            for key in ('seg','row','sec'):assert np.array_equal(saved[key],v[key])
            assert np.array_equal(v['target'],q['target'])
            assert v['z'].shape==(len(idx),len(q['target']))
            if leg=='full':
                assert np.array_equal(q['target'][q['full']],f['target'])
            def column(kind,j):
                left,right={'d3':('a','c'),'d2':('z','c'),'d1':('z','a')}[kind]
                return np.abs(v[left][:,j]-v[right][:,j])
            for method,(kind,which) in plan.items():
                ref=load(C/f'fd_{ds}_{method}_reference.npz')
                assert np.array_equal(ref['target'],q['target'][q[which]])
                mx=np.zeros(len(idx))
                for col,j in enumerate(np.flatnonzero(q[which])):
                    err=column(kind,j)
                    if which=='full' and leg=='full' and kind in f:
                        assert np.array_equal(err,f[kind][:,col])
                    md=ref['median'][col];sd=ref['scale'][col]
                    if role=='A':
                        assert md==np.median(err) and sd==max(1.4826*np.median(np.abs(err-md)),1e-6)
                    np.maximum(mx,(err-md)/sd,out=mx)
                assert np.array_equal(mx,saved[method])
                selected=mx[idx];cnt+=len(mx)
                th=thresholds[method]
                if role=='B':
                    assert float(np.quantile(selected,.99,method='linear'))==th['tau']
                    assert [int((selected>th['tau']).sum()),int((selected==th['tau']).sum())]==[th['b_gt'],th['b_eq']]
                    if leg=='full' and which=='full':
                        # Attribute normal-only exceedances/ties, not an additional operating point.
                        ex=[]
                        for col,j in enumerate(np.flatnonzero(q[which])):
                            r=column(kind,j)[idx];md=ref['median'][col];sd=ref['scale'][col]
                            x=np.maximum(0,(r-md)/sd)
                            n=int(((x==selected)&(selected>=th['tau'])).sum())
                            if n:ex.append(dict(target=str(q['names'][q['target'][j]]),n=n,median_A=md,scale_A=sd))
                        explain[method]=dict(B_at_or_above=int((selected>=th['tau']).sum()),channels_attaining_max_including_ties=ex,n_scale_floor=int((ref['scale']==1e-6).sum()))
                if role=='T':
                    z=load(R/'scores'/f'{ds}_{method}_1.npz')
                    assert np.array_equal(z['score'],selected) and np.array_equal(z['flag'],selected>th['tau']) and z['tau'].item()==th['tau']
                    assert all(np.array_equal(roleset[k][common],z[k]) for k in ('seg','row','sec'))
                    del z
            del v
            gc.collect()
        allchecks[role]=dict(natural=len(idx),common=int(idx.sum()),prefix=sum(v['prefix_checks'] for v in checks['columns'].values()),identity_max=max(max(v['identity_error']) for v in checks['columns'].values()),reverse_violation_max=max(max(v['reverse_violation']) for v in checks['columns'].values()))
    print(ds,cnt,allchecks,flush=True)
    print(ds,'B',explain['DUAL' if ds=='swat' else 'S1'],flush=True)
    return dict(scores_exact=cnt,keys_exact=True,no_label_access=True,raw_residual_reference_threshold_flags='PASS',normal_tail=explain,checks=allchecks)
if __name__=='__main__':
    dump(M/'fd_readback.json',dict(at=now(),program_sha256=sha(Path(__file__)),results={ds:require_check(ds) for ds in ['swat','hai']},status='PASS'))
