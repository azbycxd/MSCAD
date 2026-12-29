"""P1 REC secondary seeds. Frozen official weights only; r unavailable from historical means."""
from fn_base import *
import importlib.util
def batches(x):
    v=np.lib.stride_tricks.sliding_window_view(x,64,axis=0).transpose(0,2,1)
    for i in range(0,len(v),256):
        batch=np.ascontiguousarray(v[i:i+256])
        yield batch,np.arange(i,i+len(batch))
def native_score(fn,d,s,role,model,params,expected):
    assert not model.training and not any(p.training for p in model.modules())
    z,loc=raw(d,role,True)
    x=standardize(d,'REC',params,z['x'])
    eq(expected,z['names'],'fixed order')
    assert x.dtype==np.float32 and np.isfinite(x).all()
    breaks=split(z);errors=[];means=[];audit=[]
    with torch.inference_mode():
        for i,j in breaks:
            sec=z['sec'][i+63:j]
            em,a,checks=fn._segment(d,model,sec,batches(x[i:j]),[x[i+63],x[j-1]])
            assert a.shape==(j-i-63,) and em.shape==(len(a),len(expected)) and np.all(em>=0)
            errors.append(em);means.append(a)
            audit.append(dict(seg=int(z['seg'][i]),row0=int(z['row'][i]),row1=int(z['row'][j-1]),n=len(a),first_last_channels=checks))
    r=np.concatenate(errors)
    sc=np.concatenate(means).astype(np.float64)
    take=loc>=63;keys=pointkeys(z,take)
    assert len(sc)==int(take.sum()) and np.isfinite(sc).all()
    for k,v in [('row',63),('seg',0),('sec',63)]:
        eq(keys[k]-v,z[k][np.flatnonzero(take)-63],k)
    # Independent, label-blind audit against the historical scalar on the same physical windows.
    p=weights_path(d,'REC',s).parent
    old=p/('test_raw_scores.npz' if role=='T' else 'validation_raw_scores.npz')
    bind(old,js(p/'manifest.json')['artifacts'][old.name])
    raw_lengths={'swat':([298837,151082],[99000]),'hai':([43201,118801,108001,39601,92401],[43201,45361,95761])}[d][role!='T']
    offsets=np.cumsum([0]+[n-63 for n in raw_lengths])
    first={'swat':([0,298837],[396000]),'hai':([0]*5,[172800,181440,383040])}[d][role!='T']
    ii=keys['seg'].astype('i8')-1
    index=offsets[ii]+keys['row'].astype('i8')-np.asarray(first)[ii]-63
    assert (index>=offsets[ii]).all() and (index<offsets[ii+1]).all() and (np.diff(index)>0).all()
    with np.load(old,allow_pickle=False) as ar:
        assert len(ar['endpoint_mae'])==offsets[-1]
        same=ar['endpoint_mae'][index]
        if d=='hai':
            files=np.array([('test' if role=='T' else 'train')+str(i+1)+'.csv.gz' for i in range(len(first))])
            eq(ar['source_file'][index],files[ii],'HAI files')
            if role=='T':eq(ar['raw_index'][index],keys['row'],'HAI T raw rows')
        elif role=='T':
            eq(ar['timestamp'][index],keys['sec'],'SWaT seconds');eq(ar['segment_id'][index],ii,'SWaT segments')
        else:assert (ar['split'][index]=='Normal Validation').all()
    delta=np.abs(sc-same)
    assert np.isfinite(delta).all()
    report=dict(dataset=d,seed=s,role=role,at=now(),n=len(sc),source_score_sha=sha(old),max_absolute_diff=float(delta.max()),n_different=int(np.count_nonzero(delta)),natural_score_sha=digest(sc),segments=audit)
    target=M/f'fn_{d}_REC_{s}_{role}_checks.json'
    if not target.exists():put(target,report)
    print('NATIVE',d,s,role,len(sc),report['max_absolute_diff'],report['n_different'],flush=True)
    npz(C/f'{d}_{role}_rec_{s}.npz',r=r.astype('f8'),names=z['names'],**keys)
    return sc[loc[take]>=67],pointkeys(z,loc>=67)
def go():
    d,s=sys.argv[1:3];s=int(s);m='REC'
    assert d in ('hai','swat') and s in (42,43)
    b=weights_path(d,m,s).parent
    assets=bind(TAB/'fn_assets.csv',js(M/'fn_assets.json')['sha256'])
    with assets.open(encoding='utf-8-sig',newline='') as f:
        row=next(a for a in csv.DictReader(f) if a['dataset']==d and a['method']==m and int(a['seed'])==s)
    pin=json.loads(row['files_sha256']);checkfiles(pin)
    pin.update(hashes(baseinputs(d,m,s)+[assets,M/'fn_assets.json',b/'validation_raw_scores.npz']))
    assert pin[rel(weights_path(d,m,s))]==row['model_sha256'] and row['train_only_scaler_exact']=='True'
    fp=FEAS/'src/rec.py'
    spec=importlib.util.spec_from_file_location('frozen_feas',fp);fn=importlib.util.module_from_spec(spec);spec.loader.exec_module(fn)
    assert fn.WINDOW==64 and fn.BATCH==256
    torch.manual_seed(s);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    model=load_model(d,m,'cuda:0',s)
    def state():return {k:digest(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}
    initial=state()
    names=js(b/'feature_order.json')['features']
    mode='Frozen STAB R0. Missing per-channel errors: read-only FEAS._segment on new F spans, native mean. Old means only for physical-key cross-check, no old threshold or calibration.'
    tag=slug(d,m,s)
    if not (M/f'fn_norm_{tag[3:]}.json').exists():
        put(M/f'{tag}_inputs.json',dict(at=now(),mode=mode,pins=pin,device=torch.cuda.get_device_name(0),torch=torch.__version__,cudnn=torch.backends.cudnn.version(),tf32=bool(torch.backends.cudnn.allow_tf32),state=initial))
        params=scaler(d,m,s)
        native_score(fn,d,s,'A',model,params,names)
        val,keys=native_score(fn,d,s,'B',model,params,names)
        assert state()==initial
        freeze(d,m,s,val,keys,params,pin,mode)
    params=frozen(d,m,s)
    tinputs=hashes([b/'test_raw_scores.npz',C/f'{d}_T_raw.npz'])
    values,keys=native_score(fn,d,s,'T',model,params,names)
    assert state()==initial
    saveT(d,m,s,values,keys,params,tinputs,mode)
if __name__=='__main__':record(go)
