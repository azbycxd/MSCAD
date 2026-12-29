"""FORMAL-01 E2/E3. Same a/c/z for all gate subsets. No test labels."""
from fd_fit import *
S=R/'scores';K=('seg','row','sec')
METHODS={'full':{'DUAL':('d3','full'),'S1':('d1','full'),'S2':('d2','full'),'S2_SKILL':('d2','eight'),'S3_SKILL':('d3','eight'),'S3_ALL':('d3','all')},'short':{'S3_SHORT':('d3','full')}}
def gate(ds,leg):
    path=C/f'fd_{ds}_{leg}_coef.npz'
    plan=M/f'fd_{ds}_gate_plan.json';lk=js(M/f'fd_{ds}_gate_lock.json')
    assert sha(plan)==lk['source']
    assert all(sha(P/k)==v for k,v in js(plan)['pins'].items())
    assert sha(path)==lk['gate'][leg]['coef_sha256']
    q=load(path);q['all']=np.ones(len(q['target']),dtype=bool)
    assert tuple(q['self_lag'])==lags[leg][0] and tuple(q['cross_lag'])==lags[leg][1]
    return q
def predict(v,q):
    segs=list(slices(v))
    assert np.array_equal(q['group'],v['group']) and np.array_equal(q['names'],v['names'])
    tgt=q['target'];sl=q['self_lag'].tolist();cl=q['cross_lag'].tolist()
    Z=np.empty((len(v['seg'])-30*len(segs),len(tgt)),dtype='f8')
    A=np.empty_like(Z);E=np.empty_like(Z)
    b=0;invariance=[];prefix_checks=0
    for h,section in enumerate(segs):
        x=v['x'][section];times=np.arange(30,len(x));e=b+len(times);Z[b:e]=x[30:,tgt]
        for j,t in enumerate(tgt):
            src=q['cross_sources'][j];src=src[src>=0]
            ss=[(t,l) for l in sl];cs=[(k,l) for k in src for l in cl]
            assert t not in src and min(sl)>0 and np.all(q['group'][src]==q['group'][t])
            assert len(src)==len(np.unique(src)) and (q['cross_w'][j,len(cs):]==0).all()
            for dest,specs,w,c in [(A,ss,q['self_w'][j],q['self_b'][j]),(E,cs,q['cross_w'][j,:len(cs)],q['cross_b'][j])]:
                model=W.LinearModel(w[:,None],np.array([c]))
                design=W.design(x,times,specs)
                dest[b:e,j]=model.predict(design)[:,0]
                for k in (1,97):
                    if len(times)>=k:
                        assert np.array_equal(design[:k],W.design(x[:30+k],times[:k],specs))
                        prefix_checks+=1
                if h==0:
                    probe=x[:31].copy();probe[30,t]+=1.
                    assert not probe[30,t]==x[30,t]
                    assert np.array_equal(design[:1],W.design(probe,times[:1],specs))
                del design
        b=e
    assert b==len(Z) and all(np.isfinite(a).all() for a in (Z,A,E))
    return dict(z=Z,a=A,c=E),prefix_checks
def gen(ds,role):
    v=roles(ds,role)
    keys0=load(C/f'{ds}_{role}_keys.npz')
    fc.same_keys(tuple(v[k] for k in K),tuple(keys0[k] for k in K))
    local=np.concatenate([np.arange(s.stop-s.start) for s in slices(v)])
    assert np.array_equal(local,keys0['local'])
    valid=local>=30;common=local[valid]>=67
    keys={k:v[k][valid] for k in K};diagnostics={}
    assert common.sum()==fc.expected_counts(ds)[role+'_common']
    q=gate(ds,'full')
    v['x']=transform(ds,v['x'],q['mean'],q['scale'])
    scores={}
    for leg,plan in METHODS.items():
        q=gate(ds,leg);target=q['target']
        pack,nchecks=predict(v,q)
        rawdict={'d1':np.abs(pack['z']-pack['a']),'d2':np.abs(pack['z']-pack['c']),'d3':np.abs(pack['a']-pack['c'])}
        ident_max=[];rev_max=[]
        for j in range(len(target)):
            z,a,c=[pack[k][:,j] for k in ('z','a','c')]
            d1,d2,d3=[rawdict[k][:,j] for k in ('d1','d2','d3')]
            error=np.abs(d3-np.abs((z-c)-(z-a)))
            violation=np.maximum(0,np.abs(d3-d2)-d1)
            bound=8*np.finfo('f8').eps*(1+np.abs(z)+np.abs(a)+np.abs(c))
            assert (error<=bound).all() and (violation<=bound).all()
            ident_max.append(error.max());rev_max.append(violation.max())
        name=C/f'fd_{ds}_{role}_{leg}_pred.npz'
        npz(name,**keys,**pack,target=target)
        diagnostics[leg]=dict(count=len(common),target=q['names'][target],identity_error=ident_max,reverse_violation=rev_max,numerical_bound='8*eps64*(1+|z|+|a|+|c|)',current_target_only='first legal row of segment one per target: modified z_t in local copy, self & cross designs byte-identical, hence identical S3 for that target at t only',prefix_checks=nchecks,predictions=sha(name))
        del pack
        if leg=='full':
            path=C/f'{ds}_{role}_dual.npz';keep=q['full']
            npz(path,**keys,target=target[keep],**{k:np.ascontiguousarray(rawdict[k][:,keep]) for k in ('d2','d3')})
            diagnostics[leg]['dual_sha']=sha(path)
        for method,(col,mask) in plan.items():
            keep=q[mask];sub=np.ascontiguousarray(rawdict[col][:,keep])
            assert keep.any(),(method,'NO TARGET')
            ref=C/f'fd_{ds}_{method}_reference.npz'
            if role=='A':
                m,s=fc.dual_reference(sub);npz(ref,median=m,scale=s,target=target[keep])
            state=load(ref)
            assert np.array_equal(target[keep],state['target'])
            scores[method]=fc.dual_score(sub,(state['median'],state['scale']))
            assert np.isfinite(scores[method]).all()
            del sub
        del rawdict
    npz(C/f'fd_{ds}_{role}_natural.npz',**keys,common=common,**scores)
    dump(M/f'fd_{ds}_{role}_checks.json',dict(dataset=ds,role=role,columns=diagnostics,natural=len(common),common=common.sum(),natural_hash=sha(C/f'fd_{ds}_{role}_natural.npz'),raw_hash=sha(raw(ds,role)),keys=keyhash(*[keys[k] for k in K]),exact_key_alignment=True,label_access=False,at=now()))
    return scores,keys,common
def normal(ds):
    assert js(R/'protocol.json')['nature']==tag
    deps=[R/'protocol.json',Path(__file__),M/f'fd_{ds}_gate_lock.json',M/'key_lock.json',M/f'fd_{ds}_binding.json',R/'src/fd_fit.py',Path(fc.__file__)]
    dump(M/f'fd_{ds}_score_protocol.json',dict(at=now(),methods=METHODS,code={rel(f):sha(f) for f in deps},solver='source major, lag minor, W.LinearModel exact',S3='DUAL alias',natural_start=30,common=67,test_access=False,identity_bound='8*eps64*(1+|z|+|a|+|c|)',quantile='B 0.99 linear strict, saturated=tau>=max(B)'))
    gen(ds,'A');print(ds,'A',flush=True)
    s,k,common=gen(ds,'B')
    th=[]
    for m,x in s.items():
        b=x[common];q=fc.q99(b)
        path=C/f'fd_{ds}_{m}_reference.npz'
        th.append(dict(dataset=ds,method=m,seed=1,**q,b_rate=q['b_gt']/q['n_b'],b_max=float(b.max()),b_max_count=int((b==b.max()).sum()),saturated=q['tau']>=float(b.max()),ref_sha=sha(path),target_count=len(load(path)['target'])))
    table(D/f'fd_{ds}_thresholds.csv',th)
    q=gate(ds,'full');keep=q['full'];ref=load(C/f'fd_{ds}_DUAL_reference.npz')
    deploy=C/f'{ds}_dual_deploy.npz'
    npz(deploy,**{k:q[k] for k in ['names','group','mean','scale']},**{k:q[k][keep] for k in ['target','cross_sources','self_w','self_b','cross_w','cross_b']},s3_med=ref['median'],s3_scale=ref['scale'],tau=next(t['tau'] for t in th if t['method']=='DUAL'))
    contents=[M/f'fd_{ds}_score_protocol.json',*C.glob('fd_'+ds+'_*_reference.npz'),deploy,D/f'fd_{ds}_thresholds.csv']
    for role in 'AB':contents.extend([M/f'fd_{ds}_{role}_checks.json',C/f'fd_{ds}_{role}_natural.npz',C/f'{ds}_{role}_dual.npz'])
    dump(M/f'fd_{ds}_normal_lock.json',dict(at=now(),thresholds=th,items={rel(p):sha(p) for p in contents},test_access=False))
    print(ds,'B frozen',[(t['method'],t['tau']) for t in th],flush=True)
def test(ds):
    lock=js(M/f'fd_{ds}_normal_lock.json');assert all(sha(P/k)==v for k,v in lock['items'].items())
    proto=js(M/f'fd_{ds}_score_protocol.json');assert all(sha(P/k)==v for k,v in proto['code'].items())
    start=now()
    s,k,common=gen(ds,'T')
    out={};assets=[]
    for t in lock['thresholds']:
        m=t['method'];tau=t['tau'];v=s[m][common];path=S/f'{ds}_{m}_1.npz'
        npz(path,score=v,flag=v>tau,**{j:k[j][common] for j in K},tau=tau)
        out[rel(path)]=sha(path)
        leg='short' if m=='S3_SHORT' else 'full'
        cfg=js(M/f'fd_{ds}_gate_lock.json')
        assets.append(dict(dataset=ds,method=m,seed=1,version='HAI 21.03' if ds=='hai' else 'SWaT 2015 Physical v1/v0',training='file Train discovery 80%, all Train refit, alpha=1',selection='8 positive skills on selection + V/halves and stability' if m not in ('S2_SKILL','S3_SKILL','S3_ALL') else 'no gate' if m=='S3_ALL' else '8 positive skills',scaler=cfg['scaler'],channel_order='tables/fd_'+ds+'_train_schema.csv',feature_metadata='tables/fd_'+ds+'_'+leg+'_gate.csv',source='manifests/fd_'+ds+'_gate_plan.json',key_sha256=keyhash(*[k[j][common] for j in K]),file=rel(path),sha256=out[rel(path)],coef_sha256=cfg['gate'][leg]['coef_sha256'],decision='Normal-only deterministic refit, independent F scoring, shared per lag family'))
    table(D/f'fd_{ds}_assets.csv',assets)
    dump(M/f'fd_{ds}_score_lock.json',dict(start=start,at=now(),normal=sha(M/f'fd_{ds}_normal_lock.json'),checks=sha(M/f'fd_{ds}_T_checks.json'),scores=out,labels=False))
    print(ds,'T blind ready',len(s),flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        try:
            if cmd=='merge':
                for k in ['thresholds','assets']:table(D/f'fd_{k}.csv',[row for ds in ['hai','swat'] for row in csvrows(D/f'fd_{ds}_{k}.csv')])
            else:
                ds,task=cmd.split(':');{'normal':normal,'test':test}[task](ds)
        except Exception:
            dump(R/'logs'/f'fd_score_error_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            traceback.print_exc()
