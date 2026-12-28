"""CH4-REF-01. HAI E2-R1D frozen baseline archive alignment only.
No inference or parameter reconstruction. Labels accessed only via verify_full().
"""
from refcommon import *
from pathlib import Path
import hashlib

_BASE = O/'thesis_baselines'
_E2 = O/'thesis_evaluation/literature_compatible'
_RAW = _E2/'raw_scores/hai'
_ART = _E2/'recovery/reconstructed_artifacts/hai'
_H = O/'thesis_hai21_a0_audit'
_DATA = R/'dataset/hai/hai-21.03'
_SRC = R/'scripts/thesis'
_NAMES = {'LSTM-AE':'lstm_ae','USAD':'usad','GDN':'gdn'}
_TRAIN = [f'train{i}.csv.gz' for i in range(1,4)]
_TEST = [f'test{i}.csv.gz' for i in range(1,6)]
_ARCH = ['reconstructed_scaler','validation_median_iqr']

def inputs():
    paths=[_BASE/'baseline_manifest.json',_BASE/'latentflow_2026/manifest.json',
           _E2/'common_masks/hai_common_mask.npz',_E2/'common_masks/common_mask_manifest.json',
           _E2/'final/manifest.json', _H/'file_manifest.csv',_H/'variable_schema.csv',
           F/'cache/hai_verified.npz',F/'normal_freeze.json',
           _SRC/'00_audit/recover_e2_r1d_artifacts.py',_SRC/'00_audit/persist_e2_r1_raw_scores.py']
    paths.extend(_DATA/f for f in _TRAIN+_TEST)
    for slug in _NAMES.values():
        paths.append(_SRC/f'01_baseline/run_{slug}_unified.py')
        paths.extend(_BASE/slug/name for name in ('manifest.json','hai_metrics.json',
                                                'hai_event_metrics.csv','hai_state_dict.pt'))
        paths.extend(_RAW/slug/name for name in ('test_raw_scores.npz','provenance.json',
                                                'strict_reproduction.json','common_mask_validation.json'))
        for key in (_ARCH if slug=='gdn' else _ARCH[:1]):
            paths.extend(_ART/slug/(key+suf) for suf in ['.npz','.json'])
    return paths

def dependency(shared,forecast):
    """Input is one uninterrupted file of raw shared-row flags. Output indexed by raw t.
    Truncated legacy warm-up scores are zero; retain a full 64-row purge even there.
    """
    shared=np.asarray(shared,bool)
    req(shared.ndim==1,'shared raw rows')
    t=np.arange(len(shared))
    prefix=np.r_[0,np.cumsum(shared,dtype=np.int64)]
    def clear(width):
        return prefix[1:]==prefix[np.maximum(t+1-width,0)]
    valid=t>=64
    purge64=(t>=63)&clear(64)
    if not forecast:
        return valid,purge64,valid&purge64,valid&purge64
    # GDN forecast at t uses [t-64,t-1] and target t. Trailing four errors
    # therefore use [t-67,t]. No previous-file input for first 3 outputs.
    clean=valid & purge64 & ((t<67)|clear(68))
    # Strict arithmetic-state sensitivity: avoid even the subtracted
    # cumulative sum prefix (no suppressed input in either prefix).
    state_clean=clean & (prefix[1:]==0)
    return valid,purge64,clean,state_clean

def _bind():
    protocol=js(_BASE/'baseline_manifest.json')
    policy=protocol['common'];split=protocol['datasets']['HAI21']
    req(policy['window']==64 and policy['threshold']['quantile']==.99 and
        policy['threshold']['comparator']=='>' and split['features']==79 and
        split['test_files']==_TEST and split['train_files']==_TRAIN,'B0 HAI protocol')
    cols=pd.read_csv(_H/'variable_schema.csv',usecols=['column_name'])['column_name'].tolist()
    req(len(cols)==79 and cols==js(F/'normal_freeze.json')['datasets']['hai']['map']['columns'],'column order')
    ch=hashlib.sha256('\n'.join(cols).encode()).hexdigest()
    manifest=pd.read_csv(_H/'file_manifest.csv',usecols=['file','sha256','rows','start_timestamp','end_timestamp']).set_index('file')
    agg=hashlib.sha256()
    for f in _TRAIN + _TEST:
        p=_DATA/f
        hh=sha(p)
        req(hh==manifest.loc[f,'sha256'],('source SHA256',f))
        if f in _TRAIN:
            agg.update(p.relative_to(R).as_posix().encode())
            agg.update(bytes.fromhex(hh))
    with np.load(C/'hai_shared_rows.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in ('file','idx','time','shared')}
    count=0
    chunks=[]
    for i,f in enumerate(_TEST,1):
        n=int(manifest.loc[f,'rows']);s=slice(count,count+n);count+=n
        start=int(np.datetime64(manifest.loc[f,'start_timestamp'],'s').astype('i8'))
        end=int(np.datetime64(manifest.loc[f,'end_timestamp'],'s').astype('i8'))
        req(np.all(raw['file'][s]==i) and np.array_equal(raw['idx'][s],np.arange(n))
            and np.array_equal(raw['time'][s],np.arange(start,end+1)),('A1 key/clock',f))
        chunks.append(dependency(raw['shared'][s],True))
    req(all(k.shape==(count,) for k in raw.values()),'A1 raw key lengths')
    all64=raw['idx']>=63
    valid,purged,clean,state=[np.concatenate(v)[all64] for v in zip(*chunks)]
    with np.load(C/'hai_masks.npz',allow_pickle=False) as masks,np.load(F/'cache/hai_verified.npz',allow_pickle=False) as old:
        req(masks['FULL'].all() and np.array_equal(masks['PURGED64'],purged),'A2 64-row agreement')
        for key in ['file','idx','time']:
            req(np.array_equal(masks[key],old[key]) and np.array_equal(old[key],raw[key][all64]),key)
    manifest=js(_E2/'common_masks/common_mask_manifest.json')['datasets']['HAI21']
    copied=js(_E2/'final/manifest.json')['source_hashes']
    common=_E2/'common_masks/hai_common_mask.npz'
    req(sha(common)==manifest['sha256']==copied['HAI21_common_mask_sha256'],'E2 mask hash')
    idx=raw['idx']>=64
    names=np.asarray(['']+_TEST)[raw['file'][idx].astype(int)]
    req(valid.sum()==manifest['n_common']==401685 and len(valid)==401690,'FULL counts')
    keys=dict(file_id=names,segment_id=names,local_index=raw['idx'][idx],
              global_index=np.flatnonzero(idx),valid_endpoint=np.ones(int(idx.sum()),bool))
    with np.load(common,allow_pickle=False) as m:
        for k,a in keys.items():req(np.array_equal(m[k],a),('E2 mask',k))
        req(np.array_equal(m['timestamp'],raw['time'][idx]),'E2 raw timestamp')
    return (keys,valid,purged,clean,state,ch,agg.hexdigest(),copied)

def _one(name,slug,binding):
    keys,valid,purged,clean,state,ch,agg,copied=binding
    p=_RAW/slug
    base=_BASE/slug
    req(js(base/'manifest.json')['status']==slug.upper()+'_BASELINE_COMPLETED',name+' training status')
    prov=js(p/'provenance.json')
    req(prov['method']==name and prov['dataset']=='HAI21' and prov['artifact_origin']=='DETERMINISTIC_RECONSTRUCTION'
        and not prov['test_labels_used_for_score'] and not prov['test_tuning'] and not prov['training'],name+' provenance')
    req(R/prov['pipeline_source']==_SRC/f'01_baseline/run_{slug}_unified.py',name+' runner')
    archive=p/'test_raw_scores.npz'
    req(R/prov['archive']==archive and sha(archive)==prov['archive_sha256']==copied['HAI21_'+name+'_raw_score_sha256'],name+' E2-R1D/R2 SHA')
    req(R/prov['checkpoint']==base/'hai_state_dict.pt' and sha(base/'hai_state_dict.pt')==prov['checkpoint_sha256'],name+' checkpoint SHA')
    artifacts={R/x['path']:x['sha256'] for x in prov['reconstructed_artifacts']}
    for k in (_ARCH if slug=='gdn' else _ARCH[:1]):
        a=_ART/slug/(k+'.npz')
        meta=js(a.with_suffix('.json'))
        req(sha(a)==artifacts[a]==meta['artifact_sha256'] and R/meta['artifact_path']==a
            and meta['source_dataset_hash']==agg and meta['feature_order_sha256']==ch and meta['feature_count']==79
            and meta['method']==name and meta['dataset']=='HAI21' and not meta['test_labels_used']
            and meta['source_split']==('Normal Validation only' if k=='validation_median_iqr'
                                        else 'train1..3 each ordered prefix floor(0.8*N)'),(name,'artifact',k))
    hist=js(base/'hai_metrics.json');check=js(p/'strict_reproduction.json')
    tau=hist['threshold']
    req(check['status']=='PASS' and check['max_absolute_difference']==0 and check['raw_score_status']=='RAW_SCORE_REPRODUCED'
        and tau==check['actual']['threshold']==hist['validation_score_q99']
        and hist['endpoint_count']==int(valid.sum())==check['actual']['n'],name+' historic reproduction')
    expected={k.lower():hist[k] for k in ['AUROC','AUPR','Precision','Recall','F1','FPR','TN','FP','FN','TP']}
    req(all(v==check['actual'][k] for k,v in expected.items()),name+' B0 strict metrics')
    expected['event_hits']=hist['events']['ALL']['event_hit_count']
    with np.load(archive,allow_pickle=False) as z:
        for k,a in keys.items():req(np.array_equal(a,z[k]),(name,'key',k))
        v=z['score']
        req(v.dtype==np.float64 and np.isfinite(v).all() and v.shape==(int(valid.sum()),)
            and str(z['score_orientation'])=='higher=more_anomalous',name+' score')
    if slug=='gdn':
        req(np.all(v[keys['local_index']<67]==0),name+' warm-up')
    else:clean=state=valid&purged
    scores=np.full(len(valid),np.nan,dtype=np.float64)
    scores[valid]=v
    out=dict(score=scores,threshold=tau,valid=valid.copy(),clean=clean.copy(),state_clean=state.copy(),expected=expected)
    detail=dict(status='BOUND',source=prov['archive'],sha256=prov['archive_sha256'],checkpoint_sha256=prov['checkpoint_sha256'],
                calibration=prov['reconstructed_artifacts'],columns_sha256=ch,train_sha256=agg,score=prov['score_definition'],
                threshold=tau,threshold_source='Normal Validation q99',valid=int(valid.sum()),
                key_join='HAI21 file/local/global -> E2 common timestamps -> raw timestamps -> CH4 endpoints. No row trimming.',
                valid_min_index=64,clean=int(clean.sum()),state_clean=int(state.sum()),purged64=int((valid&purged).sum()),
                extra_loss=int((valid&purged&~clean).sum()),dependency=(
                'GDN: t=64..66 fixed zeros. From t=67 four trailing forecasts read [t-67,t]. '
                'PURGED64 alone may include shared input. 68-row support is mathematical only. '
                'Prefix cumsum subtraction may retain rounding, so state_clean excludes any shared cumulative prefix.'
                if slug=='gdn' else 'Independent window [t-63,t] at each t>=64. No score smoothing.'))
    return out,detail

def prepare():
    """No test labels. Isolate any failed optional baseline from all other tasks."""
    methods,details={},{}
    try: binding=_bind()
    except Exception as e:
        return {},{k:dict(status='BLOCKED',reason=repr(e),missing='HAI source, A1/A2 or E2 common identities') for k in _NAMES}
    for name,slug in _NAMES.items():
        try:methods[name],details[name]=_one(name,slug,binding)
        except Exception as e:
            details[name]=dict(status='FAILED_CHECK',reason=repr(e),source=str(_RAW/slug),
                               missing='Same-run raw scores, metadata or source evidence')
    return methods,details

def verify_full(name,score,threshold,valid,y):
    """Post-freeze only. Check native archive labels plus each original event."""
    slug=_NAMES[name]
    with np.load(_RAW/slug/'test_raw_scores.npz',allow_pickle=False) as z:
        req(np.array_equal(z['label'],np.asarray(y)[valid]),name+' native labels')
        req(np.array_equal(z['score'],score[valid]),name+' native scores')
        ff=z['file_id'];idx=z['local_index']
    alarm=score[valid]>threshold
    ledger=pd.read_csv(_BASE/slug/'hai_event_metrics.csv')
    req(len(ledger)==ledger.event_id.nunique()==50,name+' events')
    for f,g in ledger.groupby('file',sort=False):
        take=ff==f
        tx=idx[take];aa=alarm[take]
        for _,event in g.iterrows():
            mask=(tx>=event['start_index'])&(tx<=event['end_index_inclusive'])
            n=int(mask.sum());k=int(aa[mask].sum())
            req(n==event['valid_endpoint_count'] and n>0 and abs(k/n-event['predicted_anomaly_fraction'])<1e-12
                and (10*k>=n)==(str(event['hit_at_0.10']).lower()=='true'),(name,event['event_id']))
    return True
