"""RETROSPECTIVE_DIAGNOSTIC. Normal-only freeze. Never takes label arrays."""
from core import *

def segs(d):
    if d=='swat':return [('Normal_v1',396000,495000)]
    return [(x['file'],int(.8*int(x['rows'])),int(x['rows'])) for x in rows(O/'thesis_hai21_a0_audit/file_manifest.csv') if x['split']=='train']

def freeze(d,a):
    ds=DATA[d];inv=jread(RUN/'snapshots/01_sources.json');files=inv['files']
    def digest(p):return files[str(p)]['sha256']
    m=jread(B/'manifest.json')['datasets'][ds]
    g=jread(B/'innovation3b_summary.json')
    u=jread(unif(d)/'thresholds.json');r=stab(d)
    v=jread(V/'manifest.json');rep=jread(V/f'replay_{d}.json')
    targetp=unif(d)/'dual_targets_unified_frozen.csv';targets=[x['target'] for x in rows(targetp)]
    a.record('target_count',str(targetp),15 if d=='swat' else 54,len(targets))
    a.record('target_hash',str(targetp),m['target_sha256'],digest(targetp))
    require(digest(targetp)==g['target_sha256'][ds]==jread(O/'thesis_efficiency_final/manifest.json')['target_hashes'][ds],'target hash cross-check')
    d3m=jread(a1(d)/'stage_D_manifest.json')
    for key,order in [('ABL1 stage_D',d3m['targets']),('v6',rep['target_order']['replayed']),('v6 official',rep['target_order']['expected'])]:
        a.record('targets_in_order',key,targets,order)
    for method in ['rec','tail']:
        path=stab(d,method);s=jread(path/'manifest.json')
        require(s['seed']==1 and s['formal_seed'] and s['status']=='COMPLETED','seed provenance')
        for name,h in s['artifacts'].items():
            if method=='rec' and name=='metrics.json':
                # Unused metadata. Retain the exact mismatch, independently prove which bytes differ.
                raw=(path/name).read_bytes()
                a.record('seed1_metadata_hash_mismatch',str(path/name),h,digest(path/name),0,False,
                    reason='STALE_METADATA_ONLY. Original mismatch retained. File excluded from scoring and validation baselines.',mode='DIAGNOSTIC')
                prior=raw.replace(b'"training_runtime_seconds": null,\n',b'"training_runtime_seconds": 0,\r\n')
                require(prior!=raw and {k:v for k,v in json.loads(prior).items() if k!='training_runtime_seconds'}=={k:v for k,v in json.loads(raw).items() if k!='training_runtime_seconds'},'metadata attribution')
                a.record('old_bytes_explained_in_memory','only training_runtime_seconds null/LF to 0/CRLF, no file edit',h,hashlib.sha256(prior).hexdigest())
            else:a.record('seed1_hash',str(path/name),h,digest(path/name))
    cp=jread(r/'checkpoint_reference.json');ck=m['checkpoint']
    require(digest(ROOT/ck['path'])==ck['sha256']==cp['source_sha256']==cp['copied_sha256']==digest(r/'best.pt')==jread(r/'manifest.json')['checkpoint_sha256'],'checkpoint')
    scaler=jread(r/'scaler_provenance.json')
    require(scaler['fit_scope']=='Normal Train only' and scaler['formal_seed'],'scaler')
    parts=segs(d)
    if d=='hai':
        require(scaler['train_boundaries']=={f:b for f,b,_ in parts} and digest(r/'scaler.npz')==scaler['artifact_sha256'],'HAI scaler')
    else:require(digest(ROOT/scaler['source'])==scaler['source_sha256'],'SWaT scaler')
    protocol=jread(r/'protocol.json')
    require(protocol['window']==64 and protocol['stride']==1 and protocol['seed']==1,'REC protocol')
    a.record('REC_seed1_checkpoint_and_scaler','3B + stability protocol',ck['sha256'],cp['copied_sha256'])
    nfile=V/f'normal_reference_{d}.csv'
    a.record('v6_normal_reference',str(nfile),v['normal_reference_hashes'][d],digest(nfile))
    require(digest(V/'normal_stats.csv')==v['normal_stats_sha256']==(V/'normal_stats.sha256').read_text().splitlines()[-1].split()[0],'normal_stats')
    refs=rows(nfile);calib=jread(AB/f'innovation2/d2_no_gate/{d}/calibration_stats.json')
    legal=sum(e-b-30 for _,b,e in parts)
    params={};th={}
    for name in ('S2','S3'):
        use=[x for x in refs if x['main_frozen_target']=='True' and x['score']==name]
        require([x['target'] for x in use]==targets,'reference order')
        require(all(int(x['n'])==legal and float(x['scale'])==max(1.4826*float(x['mad']),1e-6) for x in use),'scale and support')
        params[name]=[(float(x['median']),float(x['scale'])) for x in use]
        if name=='S3':
            require(all((calib[t]['median'],calib[t]['scale'])==v0 for t,v0 in zip(targets,params[name])),'scalar references ABL1')
            require(all(x['s3_reference_source']=='FORMAL_GROUP_FORWARD' for x in use),'group reference')
        th[name]=float(next(x['threshold'] for x in rows(V/'metrics_main.csv') if x['dataset']==d and x['score']==name))
        require(all(float(x['aggregate_q99_threshold'])==th[name] for x in use),'v6 single threshold')
    require(u['dual']==th['S3']==rep['threshold']['frozen']==d3m['threshold'],'official S3 threshold')
    a.record('S3_and_S2_full_validation_scales','normal_reference / ABL1.calibration_stats',legal,legal)
    with np.load(a1(d)/'stage_D_scores.npz',allow_pickle=False) as z:full=finite(z['validation_global'])
    det=rep['determinism']['normal_validation']
    require(det['sha256_first']==det['sha256_second'] and det['bitwise_identical'],'v6 determinism record')
    a.record('S3_Validation_30_byte_binding','ABL1.Stage_D v v6.determinism',det['sha256_first'],ah(full))
    a.record('S3_full_q99','official threshold',th['S3'],q99(full))
    sizes=m['validation_split'];lengths=[e-b-63 for _,b,e in parts]
    require(sizes==[dict(points=n,calibration_a=n//2,threshold_b=n-n//2) for n in lengths],'3B split')
    with np.load(r/'validation_raw_scores.npz',allow_pickle=False) as z:
        rv=finite(z['endpoint_mae'])
        if d=='hai':same(z['source_file'],np.repeat([f for f,_,_ in parts],lengths),'HAI Normal order')
        else:
            require((z['split']=='Normal Validation').all(),'REC split')
            source=finite(np.load(O/'thesis_s6_swat_phenomenon_audit/a0_validation_scores.npy',allow_pickle=False))
            a.compare('REC_validation','S6 vs stability',source,rv);rv=source
    rec=rv.astype(np.float64)
    if d=='swat':
        require(u['rec']==jread(O/'thesis_midterm_s1/a0_rec_baseline/thresholds.json')['endpoint_mae'],'original S1 q99')
        require(jread(O/'thesis_s6_swat_phenomenon_audit/a0_validation_score_manifest.json')['checkpoint_sha256']==ck['sha256'],'S6')
        a.record('REC_native_q99','SWaT S1 frozen original',u['rec'],q99(rv))
        a.record('REC_float64_binding','run_swat2015_final_unified.py lines 221-226',u['rec'],q99(rec),1e-6,abs(u['rec']-q99(rec))<=1e-6,difference=q99(rec)-u['rec'])
    else:a.record('REC_q99','full Normal Validation',u['rec'],q99(rec))
    require(u['rec']==jread(r/'threshold.json')['value'],'REC threshold')
    segments=[];keys=[];dual=[];offset=0
    for fi,(f,b,e) in enumerate(parts):
        n=e-b-63;idx=np.arange(b+63,e);key=np.column_stack((np.full(n,fi),idx))
        k=n//2
        segments.append(dict(file=f,file_code=fi,validation_start=b,end_exclusive=e,raw_s3_first=b+30,raw_s3_last=e-1,points=n,A=[b+63,b+63+k-1],B=[b+63+k,e-1],A_length=k,B_length=n-k,A_keys=meta(key[:k]),B_keys=meta(key[k:]),order_proof='producer-defined chronological sequence per segment and verified whole-array/manifest hashes'))
        keys.append(key)
        dual.append(crop(full[offset:offset+n+33],30,e-b));offset+=n+33
    require(offset==len(full),'full S3 length')
    key=np.concatenate(keys);dual=np.concatenate(dual)
    ka,kb=split(key,lengths);ra,rb=split(rec,lengths);da,db=split(dual,lengths)
    with np.load(eff(d),allow_pickle=False) as z:
        ar=finite(z['rec_ecdf_sorted']);ad=finite(z['dual_ecdf_sorted']);tau=float(z['threshold'][0])
        require(json.loads(str(z['segment_sizes_json']))==sizes,'E1 split')
    a.compare('REC_A_ordered','3B E1 vs REC',ar,np.sort(ra))
    # ABL1 is a separately archived verified replay. E1 remains the sole ECDF.
    a.compare('D3_A_ordered_separate_paths','3B E1 vs ABL1-v6 sorted',ad,np.sort(da),diag=True)
    a.record('tau_3_official','3B/E1',g['thresholds'][ds],tau)
    ge_r,er=evidence(ar,rb);ge_d,ed=evidence(ad,db)
    ge_v,ev=evidence(np.sort(da),db)
    def bkey(i):return [parts[int(kb[i,0])][0],int(kb[i,1])]
    for name,x,y in [('count_ge',ge_d,ge_v),('E',ed,ev),('alarm',ed>tau,ev>tau),('fusion_alarm',np.maximum(er,ed)>tau,np.maximum(er,ev)>tau)]:
        a.compare('B_E1_vs_v6A_'+name,'same B, distinct archived references; diagnostic only',x,y,keys=bkey,diag=True)
    fb=np.maximum(er,ed)
    a.record('B_paired_q99','E1 A and hash-bound v6 Normal B',tau,tau_b(er,ed))
    with np.load(stab(d,'tail')/'validation_tail_scores.npz') as z:
        a.compare('B_stability_fused_only','reconstructed stability (diagnostic)',fb,z['tail_score'],keys=bkey,diag=True)
    own={k:q99(x) for k,x in dict(RAW_REC=rb,RAW_S3=db,CAL_REC=er,CAL_S3=ed,REC_PLUS_S3=fb).items()}
    historical=dict(RAW_REC=u['rec'],RAW_S3=u['dual'],REC_PLUS_S3=tau,RAW_S2=th['S2'])
    threshold_doc=dict(HISTORICAL=historical,OWN_B_Q99=own,SHARED_FUSION_TAU={k:tau for k in ['CAL_REC','CAL_S3','REC_PLUS_S3']})
    arrays={k:meta(x) for k,x in dict(A_keys=ka,B_keys=kb,R_normal=rec,S3_full=full,S3_common=dual,R_A=ra,D3_A=da,ECDF_R=ar,ECDF_3=ad,R_B=rb,D3_B=db,E_R_B=er,E_3_B=ed,F3_B=fb).items()}
    result=dict(dataset=ds,utc=now(),status='COMPLETED',protocol_sha256=digest(ROOT/'MSCAD_P0_Residual_Fusion_Codex.md'),source_snapshot_sha256=sha(RUN/'snapshots/01_sources.json'),targets=targets,target_sha256=digest(targetp),params=params,normal_stats_hash=v['normal_stats_sha256'],segments=segments,arrays=arrays,thresholds=threshold_doc,threshold_sha256=hashlib.sha256(json.dumps(threshold_doc,sort_keys=True).encode()).hexdigest(),recipe='R seed1. Frozen v6 S3 validation_global by two exact hashes. E1 fixed sorted A only. Per-segment floor(A), paired B, q99 linear, >. ABL1 validation is a replay, not the 3B original archive.',normal_s2_available=False,test_labels_used=False)
    return result