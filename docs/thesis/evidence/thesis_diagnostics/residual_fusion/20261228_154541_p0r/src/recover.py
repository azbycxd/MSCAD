"""Restore only HAI Normal validation predictions using the archived full-candidate fitted coefficients."""
from base_r import *
from extended import clock_data,official_stats,save_predictions
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
import pandas as pd
from decimal import Decimal
from core import split,crop,q99,evidence,tau_b
LSELF=[1,5,10,20,30];LCROSS=[0,1,5,10,20,30]
def verify(ok,k):
    require(ok,'gate failed: '+k)
def archive():
    n=js(P/'snapshots/03_normal_hai.json')
    target=n['targets'];ordered=[r['target'] for r in rows(U/'dual_targets_unified_frozen.csv')]
    schema=rows(H/'variable_schema.csv');names=[r['column_name'] for r in schema]
    require(target==ordered and len(set(target))==54 and len(set(names))==79,'targets')
    sm={r['column_name']:r for r in schema}
    groups={x['process']:[nm for nm in x['channel_names'].split(';') if nm in sm and sm[nm]['nonconstant'].lower()=='true'] for x in rows(H/'process_groups.csv')}
    all_targets=[nm for xx in groups.values() for nm in xx if sm[nm]['variable_kind']=='continuous' and len(xx)>=2]
    a=js(A/'manifest.json');info=js(A/'ridge_state.json')
    verify(a['candidate_count']==56 and a['alpha']==1 and a['self_lags']==LSELF and a['cross_lags']==LCROSS and a['max_lag']==30,'lag and coefficient recipe')
    verify(sha(U/'dual_targets_unified_frozen.csv')==n['target_sha256'],'target checksum')
    verify(len(all_targets)==56 and [t for t in all_targets if t in target]==target,'primary order')
    verify(js(V/'normal_statistics_v5_comparison.json')['status']=='PASS' and sha(V/'normal_stats.csv')==n['normal_stats_hash'],'v6 original binding')
    helper=formal_block(CO/'run_wadi_b1_external.py',['LinearModel','design'],dict(np=np,dataclass=dataclass))
    pred=formal_block(VA/'real_helper.py',['predictions'],dict(np=np)).predictions
    records=[];models={};e1_compare=[];coef_checks=[]
    tail=js(O/'thesis_stability/hai/tail/seed_1/manifest.json')['dual_artifact_hashes']
    verify(sha(E/'hai21_dual_coefficients.npz')==tail['coefficients'] and sha(E/'hai21_tail_calibration.npz')==tail['tail'],'E1 identities')
    with np.load(A/'ridge_state.npz',allow_pickle=False) as data,np.load(E/'hai21_dual_coefficients.npz',allow_pickle=False) as e:
        verify(data['target_names'].tolist()==all_targets==list(info)==a['selected_targets'],'candidate order')
        ordering=json.loads(e['feature_ordering_json'].item())
        verify([item['target'] for item in ordering]==target,'E1 order')
        for j,t in enumerate(target):
            x=info[t];idx=all_targets.index(t);ti=names.index(t)
            src=[s for s in groups[x['group']] if s!=t];ids=[names.index(s) for s in src]
            verify(x['target_index']==ti and x['source_names']==src and data[f'source_indices_{idx}'].tolist()==ids and ti not in ids,'target exclusion '+t)
            verify(n['params']['S3'][j]==[x['median'],x['scale']],'frozen S3 reference '+t)
            order=ordering[j]
            verify(order['self_features']==[f'{t}@lag{l}' for l in LSELF] and order['cross_features']==[f'{s}@lag{l}' for s in src for l in LCROSS],'feature specification')
            pair=[];audit=dict(target=t,index=idx,primary_order=j,source_count=len(ids),group=x['group'])
            for kind,dim in [('self',5),('cross',len(ids)*6)]:
                coef=finite(data[f'{kind}_coef_{idx}']);inter=finite(data[f'{kind}_intercept_{idx}'])
                verify(coef.shape==(dim,1) and inter.shape==(1,) and coef.dtype==inter.dtype==np.float64,'coefficient shape')
                pair.append(helper.LinearModel(coef,inter))
                for key,arr in [('coef',coef[:,0]),('intercept',inter)]:
                    k=f'{kind}_{key}';other=e[f't{j:03d}_{k}']
                    verify(other.shape==arr.shape,'E1 shape')
                    audit[k+'_sha256']=meta(arr)['sha256']
                    if meta(arr)!=meta(other):e1_compare.append(dict(target=t,field=k,different=int((arr!=other).sum()),max_abs=float(np.max(np.abs(arr-other)))))
            coef_checks.append(audit)
            records.append(dict(target=t,target_index=ti,source_indices=ids))
            models[t]=tuple(pair)
    csvout('coefficients.csv',coef_checks)
    save('snapshots/01_coefficients.json',status='COMPLETED',chosen=A/'ridge_state.npz',sha256=sha(A/'ridge_state.npz'),
         candidate_order=all_targets,primary=target,ordered_records=records,other=E/'hai21_dual_coefficients.npz',other_differences=e1_compare,
         proof='ABL1 and v6 fit all 56 candidate columns on identical train prefixes using the same source order, lag rules and grouped solve. E1 fits the already filtered set. Equivalence must pass Normal validation gates. No original v6 coefficient byte archive claimed.',
         no_refit=True,no_target_selection=True,self_lags=LSELF,cross_lags=LCROSS)
    return n,names,pred,dict(models=models,helper=helper,all_records=records,runner=SimpleNamespace(SELF_LAGS=LSELF,CROSS_LAGS=LCROSS))
def normal_values(n,names):
    info=js(S/'scaler_provenance.json')
    verify(sha(S/'scaler.npz')==info['artifact_sha256'] and info['fit_scope']=='Normal Train only','frozen train scaler')
    with np.load(S/'scaler.npz',allow_pickle=False) as a:
        verify(a['feature_order'].tolist()==names and a['train_boundaries'].tolist()==[x['validation_start'] for x in n['segments']],'scaler order')
        sc=StandardScaler();sc.mean_=a['mean'];sc.scale_=a['scale'];sc.var_=a['var'];sc.n_features_in_=len(names);sc.n_samples_seen_=a['n_samples_seen'][0]
        verify(sc.n_samples_seen_==sum(x['validation_start'] for x in n['segments']),'prefix sample count')
    parts=[];key=[]
    for i,seg in enumerate(n['segments']):
        name=seg['file'];verify(name==f'train{i+1}.csv.gz','only Normal files')
        frame=pd.read_csv(T/name,compression='gzip',low_memory=False,usecols=names)
        start=seg['validation_start'];end=seg['end_exclusive']
        verify(list(frame.columns)==names and start==int(.8*len(frame)) and len(frame)==end,'source schema')
        parts.append(finite(sc.transform(frame.iloc[start:].to_numpy(np.float64))))
        key.append(np.column_stack([np.full(end-start-30,i,dtype=np.int64),np.arange(start+30,end)]))
    return parts,key
def target_stats(z,ps,pc,scales,targets):
    original=[r for r in rows(V/'normal_reference_hai.csv') if r['score']=='S2' and r['main_frozen_target']=='True']
    common=[r for r in rows(V/'normal_stats.csv') if r['dataset']=='hai' and r['score']=='S2' and r['main_frozen_target']=='True']
    verify([r['target'] for r in original]==[r['target'] for r in common]==targets,'v6 per-target order')
    out=[];mat=[];delta=[]
    for j,t in enumerate(targets):
        # Reconstruct exactly the contiguous float64 vectors used by stats_v5.
        reject_wrong_scale(original[j],'S2')
        rs=z[:,j].copy()-ps[:,j].copy();rc=z[:,j].copy()-pc[:,j].copy()
        raw=np.abs(rc)
        med=float(np.median(raw));mad=float(np.median(np.abs(raw-med)));sig=max(1.4826*mad,1e-6)
        zs=np.maximum(0.,(raw-med)/sig);mat.append(zs)
        q95,q99v=np.quantile(raw,[.95,.99]);cov=float(np.mean((rs-rs.mean())*(rc-rc.mean())))
        out.append(dict(target=t,n=len(raw),median=med,mad=mad,scaled_mad=1.4826*mad,scale=sig,sigma=sig,q95=float(q95),q99=float(q99v),
            q99_over_median=float(q99v)/med if med else None,individual_robust_z_q99=q99(zs),var_cross=float(np.var(rc)),var_self=float(np.var(rs)),cov_cross_self=cov,kappa=cov-.5*float(np.var(rs))))
    mat=np.column_stack(mat);d2=finite(mat.max(1));win=mat.argmax(1)
    for j,item in enumerate(out):
        item.update(normal_max_dominance_fraction=float(np.mean(win==j)),normal_max_tied_fraction=float(np.mean(mat[:,j]==d2)),aggregate_q99_threshold=q99(d2))
        for k,val in item.items():
            if k=='target':continue
            for label,ref in [('v6_normal_reference',original[j]),('v6_normal_stats',common[j])]:
                if not ((val is None and ref[k]=='') or (val is not None and Decimal(str(val))==Decimal(ref[k]))):
                    delta.append(dict(source=label,target=item['target'],field=k,expected=ref[k],actual=val))
        item['pass_exact']=not any(x['target']==item['target'] for x in delta)
    csvout('normal_stats.csv',out)
    save('snapshots/02_normal_statistics.json',status='FAILED' if delta else 'COMPLETED',different_fields=delta,reference='exact CSV Decimal, no tolerance',n_targets=len(targets))
    require(not delta,('S2 normal mismatch',delta[:3]))
    verify([[x['median'],x['scale']] for x in out]==scales,'frozen S2 medians and scales')
    return d2
def recover():
    authcheck()
    verify(js(D/'snapshots/tests_before.json')['passed']>0,'core tests first')
    log('Inputs rechecked',check_inputs())
    n,names,pred,state=archive()
    clocks=clock_data(n)
    val,keys=normal_values(n,names)
    verify(len(val)==3,'3 files')
    log('frozen ABL1 state verified structurally. HAI Normal validation, without refitting.')
    aggregate=[]
    for rep in range(2):
        authcheck()
        parts=[pred(state,v) for v in val]
        for pp,v in zip(parts,val):identical(pp['local_index'],np.arange(30,len(v),dtype=np.int64),'local index')
        arrays={k:finite(np.concatenate([pp[k] for pp in parts])) for k in ['z','ps','pc']}
        dig={k:meta(x) for k,x in arrays.items()}
        for nm,res in [('S2',np.abs(arrays['z']-arrays['pc'])),('S3',np.abs(arrays['ps']-arrays['pc']))]:
            ref=np.asarray(n['params'][nm])
            dig[nm+'_norm_global']=meta(np.maximum(0.,(res-ref[:,0])/ref[:,1]).max(axis=1))
            dig[nm+'_residual']=meta(res)
            if nm=='S2':
                centers=np.median(res,axis=0)
                dig['S2_centers']=meta(centers)
                dig['S2_mad']=meta(np.median(np.abs(res-centers),axis=0))
        del res
        aggregate.append(dig)
        if rep==0:
            require(all(x.shape==(184233,54) for x in arrays.values()),'dimensions')
        else:verify(aggregate[0]==dig,'two normal validation replays')
        del parts
        log('Normal pass',rep+1,'complete')
    z,ps,pc=[arrays[k] for k in ('z','ps','pc')]
    with np.load(A/'validation_scores.npz',allow_pickle=False) as a:
        ids=[a['candidate_names'].tolist().index(t) for t in n['targets']]
        raw3=np.abs(ps-pc);s3param=np.asarray(n['params']['S3'])
        cal3=np.maximum(0.,(raw3-s3param[:,0])/s3param[:,1])
        identical(raw3,a['raw_disagreement'][:,ids],'all 54 ABL1 raw disagreements')
        identical(cal3,a['calibrated_scores'][:,ids],'all 54 ABL1 calibrated disagreements')
    d3=cal3.max(axis=1)
    pinned(d3,n['arrays']['S3_full'],'P0 normal S3')
    det=js(V/'replay_hai.json')['determinism']['normal_validation']
    verify(det['bitwise_identical'] and det['sha256_first']==det['sha256_second']==meta(d3)['sha256'],'v6 S3 bytes')
    with np.load(O/'thesis_ablation/innovation2/d3_gate_decomposition/hai/stage_D_scores.npz',allow_pickle=False) as stage:
        identical(d3,stage['validation_global'],'stage D exact')
    original=official_stats(n,names,state,val,arrays,d3)
    d2=target_stats(z,ps,pc,n['params']['S2'],n['targets'])
    identical(d2,original['normal_scores']['S2'],'v6 S2 calculation')
    identical(d3,original['normal_scores']['S3'],'v6 S3 calculation')
    hist=n['thresholds']['HISTORICAL']
    verify(q99(d3)==hist['RAW_S3'] and q99(d2)==hist['RAW_S2'],'frozen q99')
    lengths=[x['points'] for x in n['segments']]
    def to63(arr):
        return np.concatenate([crop(x,30,k+63) for x,k in zip(np.split(arr,np.cumsum([l+33 for l in lengths])[:-1]),lengths)])
    key30=np.concatenate(keys);key63=to63(key30)
    ka,kb=split(key63,lengths)
    for role,part in [('A',ka),('B',kb)]:
        expected=np.concatenate([np.column_stack([x['file_code'][x['is_'+role]],x['raw_index'][x['is_'+role]]]) for x in clocks])
        identical(part,expected,'ordered paired keys '+role)
    with np.load(S/'validation_raw_scores.npz',allow_pickle=False) as rec:
        r=finite(rec['endpoint_mae'])
        verify(np.array_equal(rec['source_file'],np.repeat([x['file'] for x in n['segments']],lengths)),'rec source file mapping')
    ra,rb=split(r,lengths);d2a,d2b=split(to63(d2),lengths);d3a,d3b=split(to63(d3),lengths)
    with np.load(E/'hai21_tail_calibration.npz',allow_pickle=False) as cal:
        ar,ad=cal['rec_ecdf_sorted'],cal['dual_ecdf_sorted']
        identical(ar,np.sort(ra),'R A')
        verify(float(cal['threshold'][0])==hist['REC_PLUS_S3'],'3B calibration')
    a2=np.sort(d2a)
    gr,er=evidence(ar,rb);g2,e2=evidence(a2,d2b);g3,e3=evidence(ad,d3b)
    ga,ea=evidence(np.sort(d3a),d3b)
    identical(g3,ga,'B count_ge S3 P0')
    identical(e3,ea,'B evidence S3 P0')
    for v0,ge,ev in [(ar,gr,er),(ad,g3,e3),(a2,g2,e2)]:
        require(np.array_equal(np.rint((len(v0)+1)*np.power(10.,-ev)-1).astype(np.int64),ge),'upper counts')
    f2=np.maximum(er,e2);f3=np.maximum(er,e3)
    old=dict(A_keys=ka,B_keys=kb,R_normal=r,S3_full=d3,S3_common=to63(d3),R_A=ra,D3_A=d3a,ECDF_R=ar,ECDF_3=ad,R_B=rb,D3_B=d3b,E_R_B=er,E_3_B=e3,F3_B=f3)
    for k,x in old.items():pinned(x,n['arrays'][k],k)
    t3=tau_b(er,e3);t2=tau_b(er,e2)
    verify(t3==hist['REC_PLUS_S3'] and np.isfinite(t2) and len(ka)==len(kb)==92067,'joint paired thresholds')
    require(t3==2.3820453461309685,'official tau3')
    prediction_index=save_predictions(n,clocks,arrays)
    output=dict(counts_R_B=gr,counts_2_B=g2,counts_3_B=g3,alarm_R_tau3=er>t3,alarm_3_tau3=e3>t3,alarm_R_tau2=er>t2,alarm_2_tau2=e2>t2,
        alarm_F2=f2>t2,alarm_F3=f3>t3,D2_full=d2,D3_full=d3,keys_30=key30,keys_63=key63,A_keys=ka,B_keys=kb,D2_A=d2a,D2_B=d2b,
        D3_A=d3a,D3_B=d3b,R_A=ra,R_B=rb,ECDF_R=ar,ECDF_2=a2,ECDF_3=ad,E_R_B=er,E_2_B=e2,E_3_B=e3,F2_B=f2,F3_B=f3)
    verify(np.array_equal((er>t3)|(e3>t3),f3>t3) and np.array_equal((er>t2)|(e2>t2),f2>t2),'B OR')
    p0_checks={x['check']:x for x in n['checks']}
    for k,x in [('B_E1_vs_v6A_count_ge',g3),('B_E1_vs_v6A_E',e3),('B_E1_vs_v6A_alarm',e3>t3),('B_E1_vs_v6A_fusion_alarm',f3>t3)]:
        require(meta(x)['sha256']==p0_checks[k]['expected']==p0_checks[k]['actual'],'P0 B check '+k)
    with np.load(OLD/'hai_normal_only.npz',allow_pickle=False) as old:
        for k in old.files:identical(output[k],old[k],'preflight repeat '+k)
    path=D/'hai_normal_only.npz'
    with path.open('xb') as file:np.savez(file,**output)
    with np.load(path,allow_pickle=False) as b:
        for k,x in output.items():identical(x,b[k],k)
    save('normal_freeze.json',status='COMPLETED',dataset='HAI21',mode='FROZEN_ABL1_COEFFICIENTS_NO_REFIT',
        normal_sha256=sha(path),normal_stats_sha256=sha(D/'normal_stats.csv'),reference_sha256=sha(V/'normal_reference_hai.csv'),normal_hashes={k:meta(x) for k,x in output.items()},
        source_level='RECONSTRUCTED_NORMAL_V6',original_normal_s2_bytes='NOT_AVAILABLE',predictions=prediction_index,
        coefficient_source='ARCHIVED',coefficient_hash=sha(A/'ridge_state.npz'),normal_parameters=n['params'],refit=False,
        per_file_manifest_sha256=sha(D/'normal_segments.csv'),v6stats=sha(D/'snapshots/exact_v6.json'),
        repeat_predictions_hashes=aggregate,normal_s3_determinism=det,exact_normal_stats=True,all_14_existing_arrays_match=True,
        raw_and_calibrated_equal_abl1=True,raw_s2_q99=q99(d2),raw_s3_q99=q99(d3),segments=n['segments'],target_order=n['targets'],
        tau_2=t2,tau_3=t3,threshold_recipe='per-file A floor half after local 63, B kept paired. E=-log10((1+count_ge)/(1+N)); q99 linear of maxima, strict >',
        no_test_used_for_calibration=True,primary_frozen=True,old_normal_sha256=sha(P/'snapshots/03_normal_hai.json'),source=sha(D/'input_manifest.json'),p0_hash=sha(P/'snapshots/04_binding_hai.json'))
    log('normal freeze',t2,t3,sha(D/'normal_freeze.json'))
if __name__=='__main__':run('normal',recover)