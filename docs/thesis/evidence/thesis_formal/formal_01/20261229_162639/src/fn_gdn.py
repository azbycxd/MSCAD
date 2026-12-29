"""F E1 baselines. Only read-only accessors from B1/B2/B3. No old OUT execution."""
from fn_base import *
from data.transforms import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import run_lstm_ae_unified as lstm,run_usad_unified as usad,run_gdn_unified as gdn
RULE='Original model and scaler. Independent normal B raw spans before windowing. Strict q99 on every B endpoint local>=67. T has no calibration feedback.'
def check(d,m):
    z,_=raw(d,'train',True)
    sc=scalednorm(d,m);aux=sc.with_suffix('.json');meta=js(aux)
    name=METHODS[m];model=weights_path(d,m)
    path=E2/f'raw_scores/{d}/{name}/provenance.json';link=js(path)
    assert link['method']==meta['method']==m and not link['test_labels_used_for_score'] and not link['test_tuning']
    assert m=='GDN' and link['checkpoint']==rel(model)
    assert P/link['pipeline_source']==BASE/'run_gdn_unified.py' and gdn.BASE_PATH==P/meta['source_script']==BASE/'run_lstm_ae_unified.py'
    bind(model,link['checkpoint_sha256'])
    smeta=next(k for k in link['reconstructed_artifacts'] if k['path']==rel(sc))
    assert smeta['sha256']==meta['artifact_sha256']==sha(sc)
    assert sourcehash(d)==meta['source_dataset_hash']
    assert hashlib.sha256('\n'.join(z['names']).encode()).hexdigest()==meta['feature_order_sha256']
    paths=baseinputs(d,m,1)+[P/link['pipeline_source'],aux,path,P/meta['source_script'],model.parent/'manifest.json',model.parent/'training_history.csv',O/'thesis_baselines/baseline_manifest.json',P/'scripts/thesis/00_audit/recover_e2_r1d_artifacts.py',P/'data/transforms.py',BASE/'run_lstm_ae_unified.py']
    proto=js(model.parent/'manifest.json')
    assert proto['status'].endswith('_BASELINE_COMPLETED')
    mod={'LSTM-AE':lstm,'GDN':gdn,'USAD':usad}[m]
    assert (mod.SEED,mod.LR,mod.PATIENCE,mod.WEIGHT_DECAY)==(1,.001,10,0.)
    assert mod.MAX_EPOCHS==(30 if m=='GDN' else 100)
    assert (lstm.TRAIN_BATCH,usad.BATCH,gdn.BATCH)==(128,256,32)
    assert (gdn.EPSILON,gdn.HISTORY,gdn.TOP_K,gdn.DIM)==(.01,64,5,64)
    if d=='hai':paths.append(O/'thesis_hai21_a0_audit/variable_schema.csv')
    params=scaler(d,m,1)
    train=[z['x'][i:j] for i,j in split(z)]
    assert [len(x) for x in train]==([172800,181440,383040] if d=='hai' else [396000])
    if m=='USAD':
        a=MinMaxScaler((0,1),clip=False)
        for piece in train:a.partial_fit(piece.astype('f4'))
        eq(params['min'],a.min_,'USAD min');eq(params['scale'],a.scale_,'USAD scale')
        assert params['scale'].dtype==np.float32
    else:
        a=StandardScaler()
        if d=='swat':a.fit(train[0])
        else:a.fit_many(train)
        eq(params['mean'],a.mean_[0],'exact mean')
        eq(params['scale'],a.effective_scale_[0],'exact scale')
    for piece in train:
        check=a.transform(piece.astype('f4') if m=='USAD' or d=='swat' else piece).astype('f4')
        eq(standardize(d,m,params,piece),check,'exact preprocessing')
    return hashes(paths)
def infer(d,m,model,params,role,device):
    z,loc=raw(d,role,True)
    x=standardize(d,m,params,z['x'])
    assert x.dtype==np.float32 and np.isfinite(x).all()
    parts=[x[i:j] for i,j in split(z)]
    if m=='GDN':
        store=gdn.ForecastStore.from_segments(parts)
        eq(store.starts+64,np.flatnonzero(loc>=64),'forecast endpoint')
        err=gdn.raw_errors(model,store,device)
        assert err.shape==((loc>=64).sum(),len(z['names']))
        npz(C/f'fn_{d}_gdn_{role}_errors.npz',errors=err,**pointkeys(z,loc>=64))
        if role=='A':
            params.update(median=np.median(err,axis=0),iqr=np.quantile(err,.75,axis=0)-np.quantile(err,.25,axis=0))
        scores=gdn.native_scores(err,params['median'],params['iqr'],parts)
        # Independently redo every segment's prefix and reset checks with fresh cumsums.
        ix=loc[loc>=64];u=(err-params['median'])/(np.abs(params['iqr'])+.01)
        pos=0
        for v in parts:
            n=len(v)-64
            assert ix[pos]==64 and ix[pos+n-1]==len(v)-1 and np.all(scores[pos:pos+3]==0)
            c=np.cumsum(u[pos:pos+n],axis=0)
            h=c[3:].copy();h[1:]-=c[:-4]
            eq(np.max(h/4,axis=1),scores[pos+3:pos+n],'GDN reset and cumsum')
            prefix=np.cumsum(u[pos:pos+64],axis=0)
            eq(prefix,c[:len(prefix)],'GDN prefix')
            pos+=n
        assert pos==len(err)
    else:
        assert role=='B'
        store=lstm.WindowStore.from_segments(parts,common_endpoint_mask=False)
        eq(store.starts+63,np.flatnonzero(loc>=63),'endpoint')
        scores=(usad if m=='USAD' else lstm).score_model(model,store,device)
        ix=loc[loc>=63]
    assert np.isfinite(scores).all()
    return scores[ix>=67],pointkeys(z,loc>=67)
def reuse(d,m):
    z,loc=raw(d,'T')
    prov=E2/f'raw_scores/{d}/{METHODS[m]}/provenance.json';link=js(prov)
    q=bind(P/link['archive'],link['archive_sha256'])
    fields=['score','file_id','local_index','global_index','valid_endpoint']
    if d=='swat':fields.append('timestamp')
    a=arrays(q,fields)
    keys=pointkeys(z,loc>=67)
    length={'swat':[298837,151082],'hai':[43201,118801,108001,39601,92401]}[d]
    fi=np.concatenate([np.full(n-64,i) for i,n in enumerate(length)])
    ri=np.concatenate([np.arange(64,n) for n in length]);off=np.cumsum([0]+length)
    expected=np.array([str(i) if d=='swat' else 'test%d.csv.gz'%(i+1) for i in range(len(length))])
    eq(a['file_id'],expected[fi],'identity files')
    eq(ri,a['local_index'],'local index');eq(ri+off[fi],a['global_index'],'global index')
    assert a['valid_endpoint'].all()
    global_id=keys['row'] if d=='swat' else keys['row']+off[keys['seg']-1]
    idx=np.searchsorted(a['global_index'],global_id)
    assert (np.diff(idx)>0).all() and (idx<len(fi)).all()
    eq(a['global_index'][idx],global_id,'physical index')
    eq(fi[idx]+1,keys['seg'],'physical segment')
    if d=='swat':eq(a['timestamp'][idx],keys['sec'],'SWaT timestamp')
    else:
        # HAI E2 rows have file + raw row + global index. Independently bind seconds to signed FEAS file/row/time.
        receipt=FEAS/'receipts/hai_binding.json'
        bind(receipt,js(GUARD/'inputs.json')['files'][rel(receipt)]['sha256'])
        p=bind(FEAS/'cache/hai_verified.npz',js(receipt)['cache'])
        keymat=arrays(p,['file','idx','time'])
        allg=keymat['idx']+off[keymat['file'].astype(int)-1]
        eq(allg[np.searchsorted(allg,global_id)],global_id,'HAI global index')
        eq(keymat['time'][np.searchsorted(allg,global_id)],keys['sec'],'HAI timestamp')
    assert np.all(ri[idx]>=67)
    take=np.flatnonzero(loc>=67)
    eq(z['seg'][take-63],keys['seg'],'window no reset')
    eq(z['row'][take-63]+63,keys['row'],'raw row')
    eq(z['sec'][take-63]+63,keys['sec'],'absolute time')
    assert np.isfinite(a['score']).all()
    paths=[q,prov,C/f'{d}_T_raw.npz']
    if d=='hai':paths.extend([receipt,p])
    return a['score'][idx],keys,hashes(paths)
def main():
    d,m=sys.argv[1:3];s=1
    assert d in ['swat','hai'] and m in ['GDN','LSTM-AE','USAD']
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pins=check(d,m);tag=slug(d,m,s)
    print('Scaler, weight, feature, source checks passed',d,m,device,flush=True)
    model=load_model(d,m,device)
    if not (M/f'fn_norm_{tag[3:]}.json').exists():
        put(M/f'{tag}_inputs.json',dict(at=now(),mode=RULE,pins=pins,device=str(device),torch=torch.__version__,cudnn=torch.backends.cudnn.version(),train_only_scaler_exact=True))
        params=scaler(d,m,s)
        if m=='GDN':infer(d,m,model,params,'A',device)
        b,keys=infer(d,m,model,params,'B',device)
        freeze(d,m,s,b,keys,params,pins,RULE)
    params=frozen(d,m,s)
    if m=='GDN':
        paths=hashes([C/f'{d}_T_raw.npz'])
        score,keys=infer(d,m,model,params,'T',device)
        policy='Original raw_errors; A median/IQR, new per-span native_scores with independent cumsum. Historical scores not used.'
    else:
        score,keys,paths=reuse(d,m)
        policy='E2-R1D uncalibrated endpoint MSE. Matched original files, raw row, time or signed row-time crosswalk, intact 64-point windows, no overlapping test prefixes or state.'
    saveT(d,m,s,score,keys,params,paths,policy)
if __name__=='__main__':record(main)
