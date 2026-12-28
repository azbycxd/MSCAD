"""RETROSPECTIVE_DIAGNOSTIC. Compile lineage, integrity, check logs and status without model calls."""
from base_r import *
from collections import Counter
def validate():
    old=js(D/'git_before.json')
    g=state()
    require(all(g[k]==old[k] for k in g),'Git diff')
    idx=sha(old['index_path'])
    require(idx==old['index_sha256'].lower() and not Path(old['index_path']+'.lock').exists(),'index protection')
    initial=js(D/'input_manifest.json');supp=js(D/'supplemental_inputs.json')
    sources=js(D/'swat_details.json')['source_sha256']
    f={k:x['sha256'] for k,x in initial['files'].items()}
    for k,x in supp['files'].items():
        require(f.get(k,x['sha256'])==x['sha256'],'duplicate conflict')
        f[k]=x['sha256']
    for k,v in sources.items():
        require(f.get(k,v)==v,'new SWaT origin')
        f[k]=v
    for k,v in supp['source_copies'].items():require(sha(D/'source_copies'/k)==v,'source copy')
    for file in f:check_share(file)
    after={k:sha(k) for k in f}
    require(f==after,'input changed')
    p0=js(P/'decision.json')
    require(p0['status']=='FAILED' and js(P/'snapshots/05_reproduction_swat.json')['status']=='FAILED','prior decision')
    require(git(G,'rev-parse',PUB).decode().strip()==PUB,'archive commit')
    require(js(D/'snapshots/tests_after.json')['status']=='COMPLETED','post tests')
    require(sha(D/'normal_freeze.json')==js(D/'replay_check.json')['freeze_sha256'],'freeze sha')
    save('integrity.json',status='COMPLETED',algorithm='SHA256 file bytes',source_files=len(f),unchanged=len(f),changed=[],initial_and_verified_digests=f,
        input_manifest_sha256=sha(D/'input_manifest.json'),supplement_sha256=sha(D/'supplemental_inputs.json'),git_status_unchanged=True,
        head=g['head'],branch=g['branch'],before_status_count=len(old['status']),index_path=old['index_path'],index_before=old['index_sha256'].lower(),index_after=idx,
        index_unchanged=True,prior_P0_status=p0['status'],original_files_unchanged=True,writer_check='No project Python/Git writers reported at start. Opened read-only denying sharing for write on inputs at check time, then verified exact source hashes.',
        prior_p0_files=63,prior_preflight_preserved=True,sha_scope='initial input manifest plus supplemental file bytes and source references. Large archives read as checksums and metadata only.')
    return len(f)
def lineage():
    records=[]
    def line(ds,key,path,level,producer,role):
        records.append(dict(dataset=ds,object=key,path=str(path) if path else None,sha256=sha(path) if path else None,source_level=level,producer=producer,role=role))
    ar='ARCHIVED';rs='RECONSTRUCTED_NORMAL_V6';na='UNVERIFIED_SOURCE'
    line('all','P0 task',R/'MSCAD_P0_Residual_Fusion_Codex.md',ar,'MSCAD P0 §§3–8','Original criteria')
    line('all','P0-R task',next((D/'protocol').glob('*.md')),ar,'P0-R user attachment','HAI_NORMAL_REFIT authorized, frozen coefficient replay only')
    line('all','original P0',P/'decision.json',ar,PUB,'Preserved FAILED. No replacement.')
    for f in (P/'snapshots/01_sources.json',P/'snapshots/03_search.json',P/'missing_inputs.csv',P/'checks.csv',P/'delivery_files.json',P/'REPORT.md',P/'input_manifest.json'):
        line('all','prior_'+f.stem,f,ar,PUB,'P0 evidence and dependencies checked against publication manifest')
    for x in js(D/'normal_freeze.json')['segments']:
        line('HAI21','Normal',T/x['file'],ar,'A0 / v6 manifest / train prefixes','Validation from original row '+str(x['validation_start'])+' onwards, first legal index 30')
    items=[
      ('schema',H/'variable_schema.csv','HAI A0','79 variables'),
      ('process',H/'process_groups.csv','HAI A0','process / nonconstant feature order'),
      ('scaler',S/'scaler.npz','STAB seed 1 scaler_provenance.json','Train prefix scaler, transform only. Hash verified.'),
      ('targets',U/'dual_targets_unified_frozen.csv','Final Unified / 3B','54 ordered by name, prior S3 stability screening'),
      ('Ridge state',A/'ridge_state.npz','run_innovation2_a1.py:125–182,209–235,447–470,488–523','56 all-candidate solves, compressed per-target column order, alpha 1. Functional replay proven for selected columns. No historical v6 coefficient digest.'),
      ('state schema',A/'ridge_state.json','run_innovation2_a1.py:209–221','source features, target index and original grouped S3 scale'),
      ('Normal S3 matrix',A/'validation_scores.npz','ABL1 D2 No-Gate','archived disagreement and standardized S3 only, D2 is ablation ID here'),
      ('Normal S3 aggregate',O/'thesis_ablation/innovation2/d3_gate_decomposition/hai/stage_D_scores.npz','ABL1 stage D','validation_global identical to v6 Normal S3 and new normal replay'),
      ('Normal statistics',V/'normal_stats.csv','stats_v5.py:9–69 and run_validity_p1_v6.py','Numeric token equality, 54 targets, S1/S2/S3'),
      ('Normal parameters',V/'normal_reference_hai.csv','stats_v5.py:9–69','No S2 time series, S3 grouped references'),
      ('shared predictions',V/'shared_predictions_hai.npz','real_v6.py:126–130','Test only. Existing z, pred_self, pred_cross for 56 candidates, no new Test forward'),
      ('S2 Test',V/'scores_hai_S2.parquet','evaluation_v5.py','original Test raw score, labels, predictions, composite keys'),
      ('S3 Test',V/'scores_hai_S3.parquet','evaluation_v5.py','original Test raw score and saved mask'),
      ('E1 alternative',E/'hai21_dual_coefficients.npz','run_efficiency_e1.py:32–57 and run_innovation3b_tail_fusion_final.py:91–109','54 selected solve, two columns differ from ABL1. Excluded.'),
      ('E2 Normal reference',E2REF,'recover_e2_r1d_artifacts.py:343–377, run_stability_p1.py:262–305','Reconstructed scalar reference versus grouped v6. Not substituted.'),
      ('ECDF',E/'hai21_tail_calibration.npz','E1 and P0','fixed REC and S3 ECDF A, threshold 3B'),
      ('REC Normal',S/'validation_raw_scores.npz','STAB seed 1','endpoint_mae at 63+, segment-local temporal order'),
      ('REC Test',S/'test_raw_scores.npz','STAB seed 1','endpoint_mae at existing valid endpoints'),
      ('Test events',H/'attack_events_50.csv','HAI A0','official boundaries file + ID, inclusive end'),
      ('HIGH19',O/'thesis_hai21_b1_real/high_collaboration_events_frozen.csv','HAI B1','frozen HIGH by file and event ID'),
      ('formal metrics',B/'cross_dataset_metrics.csv','3B','prior results only'),
      ('formal events',B/'hai_event_metrics.csv','3B','prior events and counts')]
    for key,file,producer,use in items:line('HAI21',key,file,ar,producer,use)
    line('HAI21','original Normal S2',None,na,'real_helper.py:169, stats_v5.py, run_validity_p1_v6.py:111–113','In-memory validation predictions. Original time series or hash not located. No original byte-equivalence claim.')
    for name in js(D/'normal_freeze.json')['predictions']:
        line('HAI21','Normal z/a/c',D/name,rs,'recover.py + exact real_helper.predictions','Full legal rows and timestamps at 30. No test data.')
    line('HAI21','Normal S2',D/'hai_normal_only.npz',rs,'recover.py + stats_v5.normal_statistics_v5','Chronological A and paired B, q99 freeze. Locally reconstructed not historical.')
    line('HAI21','fusion comparison',D/'fusion_comparison.csv',rs,'compare.py after P0 and v6 gates','RETROSPECTIVE_DIAGNOSTIC')
    for row in rows(D/'swat_paths.csv'):
        line('SWaT',row['pathway'],Path(row['path']),ar,row['lines'],row['note'])
    for x in js(D/'swat_archive_audit.json')['known_reconstructions']:
        records.append(dict(dataset='SWaT',object=x['name'],path=x['source'],sha256=x['sha256'],source_level=ar,producer='E2-R1D',role=x['origin']+' archived reconstruction only, excluded as original'))
    line('SWaT','original D3/F4 Test',None,na,'3B','no point archive in inspected writes, directory or adjacent backup. No new computations')
    line('SWaT','Normal S2',None,na,'v6 Normal predictions were in memory','No aligned archived sequence. SWaT replay prohibited.')
    line('SWaT','formal table',B/'swat_event_metrics.csv',ar,'3B','ID21 loss is table-only evidence.')
    csvout('source_lineage.csv',records)
def finish():
    total=validate();lineage()
    before=js(D/'snapshots/tests_before.json');after=js(D/'snapshots/tests_after.json')
    fr=js(D/'normal_freeze.json');c=js(D/'hai_comparison.json');sw=js(D/'swat_details.json')
    checks=rows(D/'reproduction_checks.csv')
    def add(ds,stage,k,src,exp,actual,status='PASS',why='',tol=0,diff=None,mode='DIRECT'):
        if status=='PASS':require(exp==actual,k)
        checks.append(dict(dataset=ds,stage=stage,check=k,source=src,expected=exp,actual=actual,tolerance=tol,difference=diff,status=status,reason=why,mode=mode))
    for k,expected,actual in [
        ('explicit_authorization',AUTH,js(D/'authorization.json')['scope']),('no_refit',False,fr['refit']),
        ('selected_count',54,len(fr['target_order'])),('repeat_s2_s3',True,fr['repeat_predictions_hashes'][0]==fr['repeat_predictions_hashes'][1]),
        ('full_legal',184233,fr['normal_hashes']['D2_full']['shape'][0]),('v6_normal_S3',fr['normal_s3_determinism']['sha256_first'],fr['normal_hashes']['D3_full']['sha256']),
        ('official_group_stats',True,js(D/'snapshots/exact_v6.json')['grouped_mad_exact']),
        ('exact_reference_and_stats',0,len(js(D/'snapshots/exact_v6.json')['differences'])),
        ('official_S2_q99',55.17598696861879,fr['raw_s2_q99']),('official_S3_q99',40.21198385444111,fr['raw_s3_q99']),
        ('normal_A',92067,fr['normal_hashes']['A_keys']['shape'][0]),('normal_B',92067,fr['normal_hashes']['B_keys']['shape'][0]),
        ('paired_tau3',2.3820453461309685,fr['tau_3']),('p0_normal_pins',True,fr['all_14_existing_arrays_match']),
        ('same_ER',c['output_hashes']['REC_PLUS_S3']['shared_E_R']['sha256'],c['output_hashes']['REC_PLUS_S2']['shared_E_R']['sha256']),
        ('test_OR_two_arms',True,all(x['exact_OR'] for x in c['output_hashes'].values())),('event_pairs',50,len(rows(D/'fusion_event_pairs.csv')))]:
        add('HAI21','P0-R',k,'normal_freeze.json / hai_comparison.json / snapshots/exact_v6.json',expected,actual)
    add('HAI21','P0-R','Normal_S2_original_byte_match','P0 input search and archive index','v6 original D2 time series','not available','NOT_AVAILABLE','Independent functional reconstruction only',mode='ARCHIVED')
    add('SWaT','archive','original_pointwise_3B','swat_details.json','same-run D3/F4 Test',None,'NOT_AVAILABLE','No evidence of original write. Reconstructed arrays excluded.',mode='ARCHIVED')
    fail=sw['prior_gate']
    checks.append(dict(fail,mode='ARCHIVED',stage='P0_REPRODUCTION_ARCHIVED',reason='FAILED_FUSION_REPRODUCTION. P0 result preserved. No new SWaT metrics.'))
    add('SWaT','P0-1','Normal_S2','P0 archive review','A and paired B',None,'BLOCKED','BLOCKED_MISSING_NORMAL_S2, no SWaT prediction',mode='ARCHIVED')
    add('all','integrity','inputs','integrity.json',total,total)
    add('all','integrity','index','integrity.json',js(D/'integrity.json')['index_before'],js(D/'integrity.json')['index_after'])
    csvout('checks.csv',checks)
    require(js(P/'decision.json')['status']=='FAILED' and c['status']=='COMPLETED' and fail['status']=='FAILED','status')
    save('decision.json',status='FAILED',overall_status='FAILED',reason_code='FAILED_FUSION_REPRODUCTION',run_id=D.name,task='Thesis-Residual-Fusion-Diagnostics P0-R',authorization=AUTH,actual_action='HAI_NORMAL_REPLAY',ridge_refit=False,
     HAI21=dict(status='COMPLETED',P01='COMPLETED',source_level=fr['source_level'],coefficient_source='ARCHIVED',original_S2_normal_hash_match=None,old_normal_s2_archive='NOT_AVAILABLE',
       frozen_at=fr['utc'],test_gate='COMPLETED',paired_thresholds=[fr['tau_2'],fr['tau_3']],metrics=c['metrics'],delta_s3_minus_s2={x['metric']:float(x['delta_s3_minus_s2']) for x in rows(D/'fusion_comparison.csv')},
       events=c['events'],interpretation='S3 slightly lower AP and AUROC, higher F1 and lower FPR at separate q99 working points. Identical event identities. No evidence of additional event hits or ranking advantage.'),
     SWaT=dict(status='FAILED',source_level='UNVERIFIED_SOURCE',archive_investigation='COMPLETED',old_reproduction='FAILED_FUSION_REPRODUCTION',first_failure=fail,original_test_archive='NOT_AVAILABLE',P02='FAILED',P01='BLOCKED',reason_code='BLOCKED_MISSING_NORMAL_S2',new_metrics=None,new_predictions=False,
       skipped=['new calibration and maximum decomposition','shared threshold attribution','REC_PLUS_S2 vs REC_PLUS_S3'],root_cause='UNRESOLVED'),
     prior_P0_status='FAILED',checks=dict(Counter(x['status'] for x in checks)),preflight=OLD,tests=dict(before=before['passed'],after=after['passed'],independent_historical_pass_counts_used=False),
     integrity=dict(verified_files=total,unchanged=True,git_index_unchanged=True),limitations=['Retrospective only','Frozen target screening conditioned on S3 stability','No original Normal S2 bytes','Official 3B original points unavailable'],
     non_actions=['Neural training','Neural inference','Test prediction','Ridge refit','SWaT replay','target reselection','FIT601 removal','test tuning','PA','oracle','method or thesis changes','primary overwrite','git add/commit/push','upload'])
    log('integrity verified',total,'checks',dict(Counter(x['status'] for x in checks)))
if __name__=='__main__':run('finish',finish)
