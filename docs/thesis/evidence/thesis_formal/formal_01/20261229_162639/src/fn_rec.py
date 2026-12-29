"""Reindex the uncalibrated FEAS errors by physical file, raw row, second. All score archives are opened member-wise only."""
from fn_base import *
def verify(d):
    b=weights_path(d,'REC').parent;man=js(b/'manifest.json');pro=js(b/'protocol.json')
    assert man['status']=='COMPLETED' and man['formal_seed'] and man['seed']==1
    assert pro['training']['loss']=='SmoothL1Loss' and pro['architecture']=='R0 Final'
    for q in ['best.pt','protocol.json','feature_order.json','scaler_provenance.json','checkpoint_reference.json']:bind(b/q,man['artifacts'][q])
    cp=js(b/'checkpoint_reference.json')
    assert cp['source_sha256']==cp['copied_sha256']==man['checkpoint_sha256']
    bind(P/cp['formal_source'],man['checkpoint_sha256'])
    x,_=raw(d,'train')
    eq(js(b/'feature_order.json')['features'],x['names'],'names')
    g=js(GUARD/'inputs.json')['files']
    for f in [FEAS/'normal_freeze.json',FEAS/f'receipts/{d}_binding.json']:
        bind(f,g[rel(f)]['sha256'])
    fp=js(FEAS/'normal_freeze.json')['datasets'][d]
    eq(fp['map']['columns'],x['names'],'original REC order')
    assert pro['architecture_signature']['parameter_count']==sum(a.numel() for a in load_model(d,'REC','cpu').parameters())
def source(d,test):
    b=weights_path(d,'REC').parent
    q=b/('test_raw_scores.npz' if test else 'validation_raw_scores.npz')
    if test:
        meta=js(FEAS/f'receipts/{d}_binding.json');di=meta['rec']
        p=bind(FEAS/f'cache/{d}_verified.npz',meta['cache'])
        z=arrays(p,['file','idx','time','r'])
        keyrow=z['idx'].astype(np.int64);seg=z['file'].astype(np.int64)
        if d=='swat':keyrow=keyrow+(seg==2)*298837
    else:
        meta=js(FEAS/'normal_freeze.json')['datasets'][d];di=meta['diagnostics']
        p=bind(FEAS/f'cache/{d}_normal.npz',meta['file_hash'])
        z=arrays(p,['key','time','r'])
        keyrow=z['key'][:,1];seg=z['key'][:,0]+1
    bind(p,js(GUARD/'inputs.json')['files'][rel(p)]['sha256'])
    bind(q,di['raw_sha256']);bind(b/'best.pt',di['weights_sha256']);bind(scalednorm(d,'REC'),di['scaler_sha256'])
    assert js(b/'feature_order.json')['sha256']==di['feature_order_sha256']
    assert di['ok'] and di['unchanged_model_eval'] and di['weight_and_bn_unchanged'] and di['max_abs']==0
    assert digest(z['r'])==di['matrix_sha256'] and digest(z['time'])==di['timestamp_sha256']
    assert z['r'].dtype==np.float32 and np.isfinite(z['r']).all() and z['r'].min()>=0
    with np.load(q,allow_pickle=False) as arr:
        score=arr['endpoint_mae']
        if test and d=='hai':eq(arr['raw_index'],keyrow,'HAI raw row')
        if test and d=='swat':eq(arr['timestamp'],z['time'],'SWaT raw second')
    assert digest(score)==di['historical_sha256'] and di['historical_sha256']==di['score_sha256']
    assert len(score)==len(keyrow)==len(z['time'])==len(seg)
    assert np.all(np.diff(seg.astype('i8')*1000000+keyrow)>0)
    return seg,keyrow,z['time'],z['r'],score
def match(d,role,v):
    fs,fr,ft,err,s=v
    z,loc=raw(d,role)
    take=loc>=63;common=loc[take]>=67
    a=pointkeys(z,take)
    ix=np.searchsorted(fs*1000000+fr,a['seg'].astype('i8')*1000000+a['row'])
    for path,k in [(fs,'seg'),(fr,'row'),(ft,'sec')]:eq(path[ix],a[k],k)
    assert np.all(np.diff(ix)>0)
    assert np.all(a['row']-63>=z['row'][np.flatnonzero(take)-63])
    # The 64-point input of every mapped error is wholly in the new raw span.
    for k,step in [('row',63),('seg',0),('sec',63)]:eq(a[k]-step,z[k][np.flatnonzero(take)-63],k)
    p=C/f'{d}_{role}_rec_1.npz'
    npz(p,r=err[ix].astype('f8'),names=z['names'],**a)
    return s[ix][common].astype('f8'),pointkeys(a,common)
def go():
    d=sys.argv[1];m='REC';s=1;b=weights_path(d,m).parent
    verify(d)
    mode='Frozen FEAS channel errors and STAB original native endpoint MAE, matched by segment, row, second; only intact 64-point windows; SWaT segment 2 offset +298837. No tail/rank/threshold reused.'
    if not (M/f'fn_norm_{d}_REC_1.json').exists():
        paths=baseinputs(d,m,s)+[b/k for k in ['validation_raw_scores.npz','protocol.json','checkpoint_reference.json','feature_order.json','manifest.json']]+[FEAS/f'cache/{d}_normal.npz',FEAS/'normal_freeze.json',FEAS/'src/rec.py',P/'models/backbone_ae.py',GUARD/'inputs.json']
        pins=hashes(paths);put(M/f'fn_{d}_rec1_inputs.json',dict(at=now(),mode=mode,pins=pins))
        v=source(d,False);match(d,'A',v);score,keys=match(d,'B',v);del v
        freeze(d,m,s,score,keys,scaler(d,m,s),pins,mode)
    params=frozen(d,m,s)
    tinputs=hashes([FEAS/f'cache/{d}_verified.npz',FEAS/f'receipts/{d}_binding.json',b/'test_raw_scores.npz',C/f'{d}_T_raw.npz'])
    v=source(d,True);score,keys=match(d,'T',v)
    saveT(d,m,s,score,keys,params,tinputs,mode)
if __name__=='__main__':record(go)
