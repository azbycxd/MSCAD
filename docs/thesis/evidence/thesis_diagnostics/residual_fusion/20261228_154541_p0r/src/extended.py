"""P0-R Normal-only lineage, evidence and ordered endpoint validation."""
from base_r import *
import pandas as pd
from decimal import Decimal
import zipfile,pickletools
from core import split,q99,evidence
FIELDS=['z','ps','pc']
SELF=(1,5,10,20,30);CROSS=(0,1,5,10,20,30)
FROZEN=[(172800,216001,172863,194431,194432,216000),(181440,226801,181503,204151,204152,226800),(383040,478801,383103,430951,430952,478800)]
def extra_source():
    check_inputs()
    authcheck()
    fset=[O/'thesis_evaluation/literature_compatible/recovery/reconstructed_artifacts/swat/ours/reconstructed_scaler.npz',E/'swat_dual_coefficients.npz',O/'thesis_midterm_s1/cache/attack_v0_features.npy',R.parent/'mscad.zip']
    more={}
    for p in fset:
        if p.is_file():
            check_share(p)
            more[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
    for p in [R/'scripts/thesis/03_ablation/run_innovation2_a1.py',VA/'real_helper.py',VA/'stats_v5.py',VA/'real_v6.py',CO/'run_hai21_b1_real.py',CO/'run_hai21_final_unified.py',CO/'run_wadi_b1_external.py',R/'scripts/thesis/05_efficiency/run_efficiency_e1.py',R/'scripts/thesis/04_multiseed/run_stability_p1.py',CO/'run_innovation3b_tail_fusion_final.py']:
        dest=D/'source_copies'/(p.name+'.txt')
        dest.parent.mkdir(exist_ok=True)
        with dest.open('xb') as fp:fp.write(p.read_bytes())
        require(sha(dest)==sha(p),'source copy')
    require(sha(O/'thesis_midterm_s1/cache/attack_v0_features.npy')==js(P/'snapshots/03_search.json')['extra_inputs'][str(O/'thesis_midterm_s1/cache/attack_v0_features.npy')],'SWaT cache hash only')
    a=js(P/'snapshots/04_binding_swat.json')
    order=[r['target'] for r in rows(O/'thesis_swat_final_unified/dual_targets_unified_frozen.csv')]
    require(len(a['candidate_names'])==25 and len(order)==15 and [a['candidate_names'][i] for i in a['primary_indices']]==order,'SWaT frozen names')
    n=js(P/'snapshots/03_normal_hai.json')
    targets=n['targets']
    prov=js(E2REF.with_suffix('.json'));t=js(O/'thesis_stability/hai/tail/seed_1/manifest.json')['dual_artifact_hashes']
    names=[r['column_name'] for r in rows(H/'variable_schema.csv')]
    require(prov['feature_order_sha256']==hashlib.sha256('\n'.join(names).encode()).hexdigest(),'feature order')
    require(t['reference']==prov['artifact_sha256']==sha(E2REF),'E2 reference binding')
    # The target vector is stored as object. Read string opcodes without executing pickle.
    with zipfile.ZipFile(E2REF) as z:
        raw=z.read('target.npy');skip=10+int.from_bytes(raw[8:10],'little')
        require(raw[:8]==b'\x93NUMPY\x01\x00','npy version')
        refnames=[arg for op,arg,_ in pickletools.genops(raw[skip:]) if isinstance(arg,str) and arg in targets]
    require(refnames==targets,'reference order')
    with np.load(E2REF,allow_pickle=False) as z:
        require(z['coefficient_sha256'].item()==t['coefficients']==sha(E/'hai21_dual_coefficients.npz'),'prior E1 hash')
        require(z['target_sha256'].item()==t['targets']==n['target_sha256'],'prior E1 target hash')
        diff={}
        for j,k in enumerate(['median','scale']):
            x=np.abs(z[k]-np.array(n['params']['S3'])[:,j])
            diff[k]=dict(count=int((x!=0).sum()),max_abs=float(x.max()),max_target=targets[x.argmax()])
    save('supplemental_inputs.json',files=more,hash_algorithm='SHA256 over file bytes; SWaT checksums and headers only',swat_primary_names=order,swat_mapping=a['primary_indices'],E2_reference_comparison=diff,
         feature_hash=prov['feature_order_sha256'],E2_R1D_binding=t,source_copies={p.name:sha(p) for p in (D/'source_copies').iterdir()},
         use='E1 tail ECDF only. E1 coefficients and E2 reference excluded for v6 Normal.')
def clock_data(n):
    data=[]
    files={x['file']:x for x in rows(H/'file_manifest.csv') if x['split']=='train'}
    for i,s in enumerate(n['segments']):
        name=s['file'];x=files[name]
        b,end,al,ah,bl,bh=FROZEN[i]
        require([s['validation_start'],s['end_exclusive'],*s['A'],*s['B']]==list(FROZEN[i]),'P0-R manifest boundary')
        times=pd.to_datetime(pd.read_csv(T/name,compression='gzip',usecols=[0],low_memory=False).iloc[:,0]).to_numpy(dtype='datetime64[s]').astype('int64')
        require(len(times)==end and (np.diff(times)==1).all(),'continuity')
        start=int(np.datetime64(x['start_timestamp'],'s').astype(np.int64))
        require(times[0]==start and times[-1]==int(np.datetime64(x['end_timestamp'],'s').astype(np.int64)),'timestamps')
        idx=np.arange(b+30,end,dtype=np.int64);loc=idx-b
        actual=dict(file_code=np.full(len(idx),i,np.int64),raw_index=idx,timestamp=times[idx],valid=loc>=63,is_A=(idx>=al)&(idx<=ah))
        expected=dict(file_code=np.full(end-b-30,i,np.int64),raw_index=b+np.arange(30,end-b),timestamp=start+idx,valid=idx>=al,is_A=(loc>=63)&(loc<63+(end-b-63)//2))
        gate_keys(actual,expected)
        require(np.array_equal(idx[actual['valid']&~actual['is_A']],np.arange(bl,bh+1)),'B keys')
        data.append(dict(**actual,validation_index=loc,valid_30=loc>=30,is_B=idx>=bl))
    return data
def grouped_reference(state,validation,names,n,ps):
    # Restore the original W matrix exactly from the leave-target-out compressed columns.
    api=state['helper']
    meta0=js(A/'ridge_state.json');primary=n['targets'];full={}
    with np.load(A/'ridge_state.npz',allow_pickle=False) as z:
        order=list(meta0);require(order==z['target_names'].tolist(),'candidate order')
        schema=rows(H/'variable_schema.csv')
        usable={r['column_name'] for r in schema if r['nonconstant'].lower()=='true'}
        for x in rows(H/'process_groups.csv'):
            group=x['process'];g=[names.index(s) for s in x['channel_names'].split(';') if s in usable]
            targets=[t for t in order if meta0[t]['group']==group]
            if not targets:continue
            spec=[(s,l) for s in g for l in CROSS]
            w=np.zeros((len(spec),len(targets)),np.float64);c=np.empty(len(targets),np.float64)
            for j,t in enumerate(targets):
                i=order.index(t);ti=names.index(t);mask=[s!=ti for s,l in spec]
                require(z[f'source_indices_{i}'].tolist()==[s for s in g if s!=ti],'source indices')
                w[mask,j]=z[f'cross_coef_{i}'][:,0];c[j]=z[f'cross_intercept_{i}'][0]
            model=api.LinearModel(w,c)
            pc=np.concatenate([model.predict(api.design(v,np.arange(30,len(v),dtype=np.int64),spec)) for v in validation])
            for j,t in enumerate(targets):
                if t in primary:full[t]=np.abs(ps[:,primary.index(t)]-pc[:,j])
    require(set(full)==set(primary),'normal coverage')
    return full
def official_stats(n,names,state,val,arrays,d3):
    full=grouped_reference(state,val,names,n,arrays['ps'])
    helper=formal_block(CO/'run_hai21_b1_real.py',['robust'],dict(np=np,ROBUST_FLOOR=1e-6))
    refs={t:helper.robust(v) for t,v in full.items()}
    require([list(refs[t]) for t in n['targets']]==n['params']['S3'],'v6 original group median or scale')
    statsformal=formal_block(VA/'stats_v5.py',['normal_statistics_v5'],dict(np=np,pd=pd,TAG='RETROSPECTIVE_VALIDITY_AUDIT'))
    lengths=[len(v)-30 for v in val]
    parts=[dict(zip(FIELDS,p)) for p in zip(*(np.split(arrays[k],np.cumsum(lengths)[:-1]) for k in FIELDS))]
    # Binding to v6, no candidate selection or deployment of a new reference.
    result=statsformal.normal_statistics_v5(dict(targets=n['targets'],skill_targets=n['targets'],all_targets=n['targets'],
        dataset='hai',val_predictions=parts,full_disagreements=full,references=refs,validation_s3=np.split(d3,np.cumsum(lengths)[:-1]),threshold=q99(d3)))
    records=result['reference_rows']
    before=rows(V/'normal_reference_hai.csv')
    common=[x for x in rows(V/'normal_stats.csv') if x['dataset']=='hai']
    require(len(records)==len(before)==len(common)==162,'normal reference row count')
    errors=[]
    for x,r,y in zip(records,before,common):
        require(set(x)==set(r),'v6 normal fields')
        for name,v in x.items():
            for label,expect in [('reference',r[name]),('stats',y[name])]:
                if v is None:ok=expect==''
                elif isinstance(v,(str,bool)):ok=str(v)==expect
                else:ok=Decimal(str(v))==Decimal(expect)
                if not ok:errors.append(dict(source=label,target=x['target'],score=x['score'],field=name,expected=expect,actual=v))
    save('snapshots/exact_v6.json',status='FAILED' if errors else 'COMPLETED',compared_rows=len(records),fields=list(before[0]),n_comparisons=2*len(records)*len(before[0]),differences=errors,grouped_mad_exact=True,
        comparison='exact Decimal for numeric CSV fields. All common fields including target order, scales, residual diagnostics and thresholds. Table-only supplemental fields outside normal_reference ignored.',
        normal_hashes={k:meta(v) for k,v in result['normal_scores'].items()},source='v6 stats_v5.normal_statistics_v5')
    require(not errors,('v6 exact match',errors[:3]))
    return result
def save_predictions(n,clocks,arrays):
    inventory={};lineage=[]
    start=0
    for i,(seg,key) in enumerate(zip(n['segments'],clocks)):
        end=start+len(key['raw_index'])
        payload=dict(**key,z=arrays['z'][start:end],pred_self=arrays['ps'][start:end],pred_cross=arrays['pc'][start:end],
            target_order=np.array(n['targets']),source_file=np.array(seg['file']),audit_label=np.array(TAG),source_level=np.array('RECONSTRUCTED_NORMAL_V6'),coefficient_sha256=np.array(sha(A/'ridge_state.npz')))
        name='normal/train'+str(i+1)+'_validation_predictions.npz'
        with (D/name).open('xb') as f:np.savez(f,**payload)
        with np.load(D/name,allow_pickle=False) as z:
            for k,x in payload.items():identical(x,z[k],name+' '+k)
        inventory[name]=dict(sha256=sha(D/name),arrays={k:meta(x) for k,x in payload.items()})
        for role in ['A','B']:
            mask=key['is_'+role]
            ii=key['raw_index'][mask];tt=key['timestamp'][mask]
            keys=np.column_stack((key['file_code'][mask],ii))
            pinned(keys,seg[role+'_keys'],seg['file']+role)
            lineage.append(dict(dataset='HAI21',file=seg['file'],source_level='RECONSTRUCTED_NORMAL_V6',segment=role,
              validation_start=seg['validation_start'],validation_end_exclusive=seg['end_exclusive'],first_30=seg['validation_start']+30,n_30=end-start,
              first_63=seg['validation_start']+63,n_63=seg['points'],first_index=ii[0],last_index=ii[-1],count=len(ii),
              first_time=str(np.datetime64(int(tt[0]),'s')),last_time=str(np.datetime64(int(tt[-1]),'s')),key_sha256=meta(keys)['sha256'],time_sha256=meta(tt)['sha256'],prediction_file=name,sha256=inventory[name]['sha256']))
        start=end
    require(start==184233,'normal endpoint total')
    csvout('normal_segments.csv',lineage)
    return inventory
if __name__=='__main__':run('scope_and_source',extra_source)
