"""Build actual uncompressed, loadable inference bundles. No optimizers, test points, files or precomputed errors."""
from fe_common import *
def feed(d):
    q=cache/f'{d}_B_raw.npz'
    receipt_file=feedreceipt(d)
    if receipt_file.exists():
        info=js(receipt_file);validate_hashes(info['files']);return
    assert sha(q)==js(mn/f'fd_{d}_normal.json')['raw']['B']
    a=load(q)
    n=TOTAL
    assert a['x'].dtype==np.float64 and np.isfinite(a['x'][:n]).all()
    assert (a['seg'][:n]==1).all() and a['row'][0]==fc.normal_split(fc.N_ROWS[d][0])[2][0]
    assert all((np.diff(a[k][:n])==1).all() for k in ['row','sec'])
    s={k:a[k][:n] for k in ('seg','row','sec','x')}
    savef(inputfile(d),**s,names=a['names'])
    assert all(np.array_equal(v,s[k]) for k,v in load(inputfile(d),s).items())
    dump(receipt_file,dict(nature=TAG,at=time0(),dataset=d,role='B only',files=ha([q,inputfile(d)]),segment=1,n=TOTAL,prefix_rows=[int(a['row'][0]),int(a['row'][BURN-1])],warmup_rows=[int(a['row'][BURN]),int(a['row'][BURN+PRE-1])],timed_rows=[int(a['row'][BURN+PRE]),int(a['row'][TOTAL-1])],timed_seconds=[int(a['sec'][BURN+PRE]),int(a['sec'][TOTAL-1])]))
def pack(d,m):
    corecheck()
    assert m in METHODS and d in DS
    E.mkdir(exist_ok=True)
    feed(d)
    path=modelpath(d,m)
    if receipt(d,m).exists():
        old=js(receipt(d,m));validate_hashes(old['files'])
        assert old['script']==sha(Path(__file__))
        print(d,m,'already packaged',flush=True);return
    files=[inputfile(d),feedreceipt(d)]
    a=load(inputfile(d),('names',))
    arrays={'names':a['names']}
    kinds={'names':'mapping'}
    def insert(prefix,base,keys,kind='stats'):
        for k in keys.split():
            name=prefix+k
            assert name not in arrays
            arr=np.asarray(base[k])
            if arr.dtype.kind=='f':assert np.isfinite(arr).all() or k=='cuts'
            assert not arr.dtype.hasobject
            kinds[name]=kind;arrays[name]=arr
    trainable=ridge=0
    if m!='DUAL':
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        import fn_models as fn
        arch=engine(m)
        model=fn.load_model(d,arch,torch.device('cpu'),1)
        assert not model.training
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        trainable_keys={k for k,v in model.named_parameters() if v.requires_grad}
        for k,v in model.state_dict().items():
            arrays['nn.'+k]=v.detach().cpu().numpy()
            kinds['nn.'+k]='neural' if k in trainable_keys else 'stats'
        q=cache/f'fn_{d}_{arch}_1.npz'
        files+=[Path(fn.__file__),Path(fn.weights_path(d,arch,1)),q]
        params=load(q)
        insert('nnsc.',params,'min scale' if arch=='USAD' else 'mean scale')
        if m=='GDN':insert('nnsc.',params,'median iqr')
        if not stage(m):insert('',params,'tau')
    if hasridge(m):
        q=cache/f'{d}_dual_deploy.npz';files.append(q)
        z=load(q)
        assert np.array_equal(z['names'],a['names'])
        insert('dual.',z,'mean scale')
        insert('dual.',z,'cross_sources target','mapping')
        insert('dual.',z,'self_w self_b cross_w cross_b','ridge')
        t=z['target'];src=z['cross_sources'];w=z['cross_w']
        assert np.all((src>=-1)&(src<len(a['names']))) and (src!=t[:,None]).all()
        assert not w.reshape(*src.shape,6)[src<0].any()
        assert z['self_w'].shape==(len(t),5)
        ridge=int(len(t)*7+(src>=0).sum()*6)
        if m=='DUAL':
            insert('dual.',z,'s3_med s3_scale')
            insert('',z,'tau')
        else:
            q=cache/f'{d}_STAGE_1_fit.npz';files.append(q)
            x=load(q)
            assert all(np.array_equal(x[k],z[k]) for k in ['target','group','names'])
            insert('bg.',x,'group','mapping')
            insert('bg.',x,'mu c upper edge')
            if m=='STAGE_ALARM':
                insert('bg.',x,'cuts')
            else:
                x['ref']=np.asfortranarray(x['ref'])
                assert (x['ref'][1:]>=x['ref'][:-1]).all()
                insert('bg.',x,'ref','reference')
                insert('',x,'tau')
    assert all(a.dtype.kind in 'biufU' for a in arrays.values())
    desc={k:dict(category=kinds[k],elements=int(x.size),dtype=str(x.dtype),bytes=int(x.nbytes),shape=list(x.shape),sha256=arrsha(x)) for k,x in arrays.items()}
    totals={kind:dict(count=sum(x['elements'] for x in desc.values() if x['category']==kind),bytes=sum(x['bytes'] for x in desc.values() if x['category']==kind)) for kind in ['neural','stats','mapping','reference','ridge']}
    assert totals['neural']['count']==trainable and totals['ridge']['count']>=ridge
    tmp=path.with_suffix('.incomplete')
    savef(tmp,**arrays)
    with np.load(tmp,allow_pickle=False) as check:
        assert set(check.files)==set(desc)
        for k,v in desc.items():
            assert arrsha(check[k])==v['sha256']
    assert not path.exists()
    tmp.rename(path)
    files.append(path)
    meta=dict(nature=TAG,run_id=ID,dataset=d,method=m,serialization='np.savez uncompressed; network state + numeric data + channel map; no optimizer, sample data or source code',
        script=sha(Path(__file__)),files=ha(files),contents=desc,totals=totals,inference_bytes=path.stat().st_size,
        trainable_params=trainable,ridge_coefficients=ridge,ridge_padding=totals['ridge']['count']-ridge,at=time0(),seed=1)
    dump(receipt(d,m),meta)
    print(d,m,'serialized',path.stat().st_size,'params',trainable,'ridge',ridge,flush=True)
if __name__=='__main__':
    dataset=sys.argv[1]
    corecheck();E.mkdir(exist_ok=True)
    feed(dataset)
    for method in sys.argv[2:]:pack(dataset,method)
