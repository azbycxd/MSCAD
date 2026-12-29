"""F E4/E5 and single-factor P1; no access to labels or evaluation scores."""
from fm import *
from dataclasses import replace
import importlib.util,difflib
KEY=['seg','row','sec']
def key(a):return tuple(a[k] for k in KEY)
def archive(d,role,seed):
    return [cache/f'{d}_{role}_{s}.npz' for s in ('keys','rec_'+str(seed),'dual')]
def fetch(d,role,seed):
    paths=archive(d,role,seed)
    raw,r,q=[load(z) for z in paths]
    assert np.array_equal(raw['names'],r['names'])
    assert all(str(k).lower() not in ('label','labels','y') for data in [raw,r,q] for k in data)
    ix=raw['local']>=63;ki=tuple(x[ix] for x in key(raw));fc.same_keys(ki,key(r))
    dx=raw['local']>=30;fc.same_keys(tuple(x[dx] for x in key(raw)),key(q))
    sel=ix[dx];fc.same_keys(tuple(x[sel] for x in key(q)),ki)
    mask=raw['local'][ix]>=67
    assert len(mask)==fc.expected_counts(d)[role+'_stage'] and int(mask.sum())==fc.expected_counts(d)[role+'_common']
    target=q['target'].astype('i8')
    expected=[row['index'] for row in rows(tb/'target_diff.csv') if row['dataset']==d and row['full_retained']=='True']
    assert sorted(target.tolist())==sorted(map(int,expected))
    x=fc.Batch(np.asarray(r['r'],dtype='f8',order='C'),np.asarray(q['d3'][sel],dtype='f8',order='C'),target,raw['group'],raw['names'],ki)
    x2=replace(x,d=np.asarray(q['d2'][sel],dtype='f8',order='C'),kind='S2')
    return x,x2,mask
def gmodule(w,iso):
    if not iso:return fc.guard(P)
    old=H/'src/guard.py'
    assert sha(old)==fc.GUARD_SHA
    path=R/'src'/f'fguard_w{w}.py'
    assert path.read_bytes()==old.read_bytes().replace(b'\nW = 16\n',f'\nW = {w}\n'.encode())
    assert path.read_bytes().count(f'\nW = {w}\n'.encode())==1
    spec=importlib.util.spec_from_file_location('formal_guard_w'+str(w),path)
    g=importlib.util.module_from_spec(spec);sys.modules[spec.name]=g;spec.loader.exec_module(g)
    assert g.W==w
    return g
def prepare_iso():
    old=H/'src/guard.py';assert sha(old)==fc.GUARD_SHA
    src=old.read_bytes();assert src.count(b'\nW = 16\n')==1
    for w in [16,8,32]:
        path=R/'src'/f'fguard_w{w}.py'
        with path.open('xb') as f:f.write(src.replace(b'\nW = 16\n',f'\nW = {w}\n'.encode()))
        text(mn/f'guard_w{w}.diff',''.join(difflib.unified_diff(src.decode().splitlines(True),read(path).splitlines(True),fromfile='guard.py',tofile=path.name)) or 'IDENTICAL\n')
def fspec(m):
    return dict(mu=m['mu'],names=m['mapping'][0],target=m['mapping'][1],group=m['mapping'][2],**vars(m['params']),**m['cal'])
def same(x,y):
    assert x.keys()==y.keys()
    for k in x:assert np.array_equal(x[k],y[k]),k
def fitted(path,m):
    z=load(path)
    return dict(name=m,kind='S2' if m==fc.S2 else 'S3',mu=z['mu'],mapping=tuple(z[k] for k in ('names','target','group')),params=g.Params(z['c'],z['upper'],z['edge']),cal={k:z[k] for k in ('ref','cuts','tau','n_b','b_gt','b_eq','saturated')})
def counter(d,name,seed,score,quantile=.99):
    tau=float(np.quantile(score,quantile,method='linear'));top=float(score.max())
    return dict(nature=TAG,dataset=d,method=name,seed=seed,q=quantile,tau=tau,n_b=len(score),b_gt=int((score>tau).sum()),b_eq=int((score==tau).sum()),b_rate=float((score>tau).mean()),b_max=top,b_max_count=int((score==top).sum()),saturated=bool(tau>=top))
def prefix(x,model,yy):
    # Identical causal sample order at every reset and across multiple complete blocks.
    raw,starts=fc._mapped(g,x,model['mu'],model['mapping'])
    counts=0;edge=0
    for i,j in g.segments(starts,len(raw)):
        z=raw[i:min(j,i+g.W*12+3)]
        stream=g.Streaming(model['params'])
        v=np.stack([stream.step(q,starts=k==0) for k,q in enumerate(z)])
        assert np.array_equal(g.routes(v),yy[i:i+len(z)])
        assert np.array_equal(g.routes(g.replay(z,np.arange(len(z))==0,model['params'])),yy[i:i+len(z)])
        assert np.array_equal(v[:g.W],z[:g.W])
        edge+=1;counts+=len(z)
    return dict(streamed=counts,segment_resets=edge,prefix_exact=True)
def go():
    global g
    cfg=proto()
    d=sys.argv[1];seed=int(sys.argv[2]);iso=len(sys.argv)>3;w=int(sys.argv[3]) if iso else 16
    assert d in dslist and seed in [1,42,43] and (not iso or seed==1 and w in [8,16,32])
    if iso or seed!=1:assert (mn/'P0_complete.json').exists()
    group=f'{d}_stage_s{seed}'+(f'_w{w}' if iso else '')
    g=gmodule(w,iso)
    names=(['STAGE'] if iso else stage if seed==1 else rep[1:])
    def code(m):return m if not iso else f'STAGE_W{w}'
    def stem(m):return f'{d}_{code(m)}_{seed}'
    def fitpath(m):return cache/(stem(m)+'_fit.npz')
    plan=mn/(group+'_plan.json');lock=mn/(group+'_lock.json')
    if not plan.exists():
        pins=ha([*archive(d,'A',seed),*archive(d,'B',seed),tb/'target_diff.csv',Path(__file__),Path(g.__file__),PK/'formal_core.py',R/'protocol.json',mn/'key_lock.json'])
        dump(plan,dict(dataset=d,seed=seed,width=w,nature=TAG,at=time0(),methods=names,pins=pins,mode='normal only',common_B=67,natural=63))
    validate(js(plan)['pins'])
    if not lock.exists():
        a,a2,ma=fetch(d,'A',seed);b,b2,mb=fetch(d,'B',seed)
        thresholds=[];evidence={};pin=[]
        for m in names:
            aa,bb=(a2,b2) if m==fc.S2 else (a,b)
            model=fc.fit_stage(g,aa,bb,mb,m)
            components=fspec(model)
            if not fitpath(m).exists():save(fitpath(m),**components)
            same(load(fitpath(m)),components);pin.append(fitpath(m))
            sa,u,ya=fc.score_stage(g,aa,model);sb,v,yb=fc.score_stage(g,bb,model)
            assert np.isfinite(sa).all() and np.isfinite(sb).all()
            cal=model['cal'];th=counter(d,code(m),seed,sb[mb])
            for k in ('tau','n_b','b_gt','b_eq'):assert th[k]==cal[k]
            th.update(ref_saturated=bool(cal['saturated']),equal_max_A=int((sb[mb]==np.log10(len(sa)+1)).sum()))
            thresholds.append(th)
            evidence[m]=dict(A=len(sa),B=len(sb),compact_exact=True,ref=sha(fitpath(m)))
            if m=='STAGE':
                rA=ya[:,:ya.shape[1]//2].copy();rB=yb[:,:yb.shape[1]//2].copy()
                if not iso and seed==1:
                    identical=fc.fit_stage(g,replace(aa,kind='S2'),replace(bb,kind='S2'),mb,'STAGE_S2')
                    same(fspec(identical),components)
                    for inp,old in ((aa,(sa,u,ya)),(bb,(sb,v,yb))):
                        assert all(np.array_equal(z,z0) for z,z0 in zip(fc.score_stage(g,replace(inp,kind='S2'),identical),old))
                    evidence[m].update(same_d_S2_exact=True)
            if m=='STAGE_S2':
                assert np.array_equal(ya[:,:rA.shape[1]],rA) and np.array_equal(yb[:,:rB.shape[1]],rB)
                evidence[m].update(rec_identical=True)
            if m=='STAGE' or (not iso and seed==1):
                f=cache/(stem(m)+'_B.npz')
                fields=dict(score=sb,flag=v,seg=bb.keys[0],row=bb.keys[1],sec=bb.keys[2])
                if not f.exists():save(f,**fields)
                same(load(f),fields);pin.append(f)
            if iso and w==16:
                same(components,load(cache/f'{d}_STAGE_1_fit.npz'))
                same(fields,load(cache/f'{d}_STAGE_1_B.npz'))
        dump(lock,dict(frozen=time0(),inputs=sha(plan),files=ha(pin),checks=evidence,thresholds=thresholds,test_access=False))
        del a,b,a2,b2
    record=js(lock);assert record['inputs']==sha(plan);validate(record['files'])
    ev={};pins=[];t,t2,mt=fetch(d,'T',seed)
    common=dict(zip(KEY,[k[mt] for k in t.keys]))
    for m in names:
        inp=t2 if m==fc.S2 else t;mod=fitted(fitpath(m),m)
        s,flag,yy=fc.score_stage(g,inp,mod)
        assert np.isfinite(s).all() and np.array_equal(flag,s>mod['cal']['tau'])
        ev[m]=dict(compact_T_exact=True,n=len(s),common=int(mt.sum()))
        if m=='STAGE':
            rT=yy[:,:yy.shape[1]//2].copy()
            ev[m].update(prefix(inp,mod,yy))
            if not iso and seed==1:
                side=fc.locked_effects(g,t,mod);assert np.array_equal(side['stage'],flag)
                f=cache/f'{d}_fixed.npz'
                fixed={**common,**{k:v[mt] for k,v in side.items()}}
                if not f.exists():save(f,**fixed)
                same(fixed,load(f));pins.append(f)
        if m==fc.S2:
            assert np.array_equal(yy[:,:rT.shape[1]],rT)
            ev[m].update(rec_identical=True,**prefix(inp,mod,yy))
        fields=dict(**common,score=s[mt],flag=flag[mt],tau=np.asarray(mod['cal']['tau']))
        dest=sc/(stem(m)+'.npz')
        if iso and w==16:
            same(fields,load(sc/f'{d}_STAGE_1.npz'));ev[m].update(W16_common_exact=True)
            assert np.array_equal(s,load(cache/f'{d}_STAGE_1_Tnatural.npz')['score'])
        else:
            if not dest.exists():save(dest,**fields)
            same(fields,load(dest));pins.append(dest)
        if m=='STAGE' and not iso and seed==1:
            pth=cache/f'{d}_STAGE_1_Tnatural.npz'
            if not pth.exists():save(pth,score=s)
            assert np.array_equal(s,load(pth)['score']);pins.append(pth)
    validate(record['files'])
    rec=dict(at=time0(),lock=sha(lock),test_inputs=ha(archive(d,'T',seed)),results=ha(pins),exact=ev,labels=False)
    dump(mn/(group+'_scores.json'),rec)
    if not iso and seed==1:dump(mn/f'{d}_STAGE_1_pass.json',dict(at=time0(),A_B_T_compact_exact=True,normal=sha(lock),scoring=sha(mn/(group+'_scores.json'))))
    print(group,'PASS',ev,flush=True)
if __name__=='__main__':execute(prepare_iso if sys.argv[1]=='prepare_iso' else go)
