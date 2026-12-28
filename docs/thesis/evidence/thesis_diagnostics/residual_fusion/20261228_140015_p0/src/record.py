"""RETROSPECTIVE_DIAGNOSTIC. Consolidate the frozen receipts. Never generate scores."""
from protect import *
from collections import Counter
def snap(name):return jread(RUN/'snapshots'/(name+'.json'))
def compact(name):
    return {k:v for k,v in snap(name).items() if k not in ('audit_label','checks')}
def receipt(p):return dict(sha256=sha(p),bytes=p.stat().st_size)
def make():
    log('python -B src/record.py')
    inputs=snap('01_sources')
    summary=jread(RUN/'integrity.json')
    require(summary['status']=='COMPLETED' and postcheck()['ok'],'input protection')
    tests={phase:snap('tests_'+phase) for phase in ('before','after')}
    require(all(x['exit_code']==0 for x in tests.values()),'tests')
    items=rows(RUN/'checks.csv')
    counts=dict(Counter(x['status'] for x in items))
    failures=[x for x in items if x['status']=='FAILED']
    require([(x['dataset'],x['check']) for x in failures]==[('SWaT','REC_PLUS_S3_auroc')],'this publication script applies only to the recorded outcome')
    missing=rows(RUN/'missing_inputs.csv')
    commands=['src/start.py','src/binding.py','src/gates.py','src/diagnose.py','src/comparator.py','src/collect.py','src/test_run.py after','src/protect.py','src/record.py']
    runner=dict(cwd=RUN,interpreter=sys.executable,env={k:os.environ.get(k) for k in ('PYTHONDONTWRITEBYTECODE','PYTHONIOENCODING','TEMP','TMP','PYTHONPATH')},
        git_captures=['status --short','branch --show-current','remote -v','diff --stat','diff --cached --stat','rev-parse HEAD','status --short --untracked-files=all'],
        preflight='PowerShell git_before.json and Get-FileHash -Algorithm SHA256 for snapshots/source_hashes_3b.json. Equivalent new-run setup only: src/prepare_fresh.py',
        commands=[sys.executable+' -B '+c for c in commands],initial_children=['src/inventory.py','src/events.py','src/test_run.py before','src/freeze.py'],
        postprocessing='src/report.py and src/seal.py after record.py. See run.log for execution and snapshots/tests_*.json for pytest arguments.')
    stages={};evidence={}
    for d,ds in DATA.items():
        normal=compact('03_normal_'+d);binding=compact('04_binding_'+d)
        gate=compact('05_reproduction_'+d);p2=snap('06_P02_'+d);p1=snap('07_P01_'+d)
        evidence[ds]=dict(normal=normal,test=binding,formal_reconciliation=gate,
            role={'R':'Formal seed 1 REC endpoint MAE, checkpoint and scaler hashes only',
                  'D3':'v6 saved shared Test predictions and S3. ABL1 stage D validation_global paired by segment, v6 hash verified. E1 archived sorted A used for mapping.',
                  'D2':'v6 Test and per-target reference only. No verified Normal D2 time series.',
                  'E2_R1D':'cross-path diagnostic only; A2 uses E2, not independent confirmation',
                  '3B':'historical aggregate metrics and event fractions. Original same-path Test point archive unavailable.'})
        stages[ds]=dict(status='FAILED' if gate['status']=='FAILED' else 'PARTIAL',
             event_table=snap('02_events_'+d)['status'],normal_rec_s3=normal['status'],endpoint_binding=binding['status'],
             formal_reproduction=gate['status'],P0_2=p2['status'],single_branch_calibration=p2['single_branches'],
             fusion_event_evidence='EVENT_TABLE_ONLY' if gate['failure'] else 'EVENT_TABLE_AND_VERIFIED_V6_REPLAY',
             single_S2=p1['single_S2_status'],P0_1=p1['status'],reason_code=p1['reason_code'],additional_dependency_guard=p1['dependency_guard'],
             formal_fusion_failure=gate['failure'],REC_PLUS_S2=None,delta_AP=None,fusion_pair_event_exchange=None,
             allowed_claims=['single branch replay','raw-to-calibrated comparisons','historical event identities']+([] if gate['failure'] else ['3B metrics replay','sequential score changes','shared-threshold OR and event coverage']))
    snapshots={str(p.relative_to(RUN)):receipt(p) for p in sorted((RUN/'snapshots').glob('*.json'))}
    earlier=dict(path=OLD,initial_state=jread(OLD/'git_before.json'),status='FAILED',reason='STOPPED_AT_SEED1_METADATA_DIGESTS',
        resolution='Only two unused metrics.json receipts were stale. Original digests recovered by reversing training_runtime_seconds and its line ending in memory. No input edited. No metric computed before prior stop. See checks.csv seed1_metadata_hash_mismatch and old_bytes_explained_in_memory.',
        retained={str(p.relative_to(OLD)):receipt(p) for p in sorted(OLD.rglob('*')) if p.is_file()})
    manifest=dict(run_id=RUN.name,output_dir=RUN,task=ROOT/BRIEF,execution=runner,invocation_utc=inputs['git']['utc'],compiled_utc=now(),
        local=inputs['git'],reference=dict(root=REF,commit=BASE,definition_checks=inputs['source_comparison'],publication=inputs['publication'],a2_links=inputs['a2_links']),
        environment=inputs['environment'],hash_algorithm='SHA256',hash_objects=dict(file='binary bytes',array='C contiguous bytes, dtype and shape listed separately',threshold='UTF-8 json.dumps(thresholds, sort_keys=True)',target='frozen ordered CSV bytes',keys='ordered numeric or fixed-width string arrays, see binding and normal receipts'),
        files=inputs['files'],search=compact('03_search'),seed=1,dataset_evidence=evidence,
        calibration='Per segment valid local endpoints >=63. A first floor(n/2), B rest kept paired. count_ge includes equal. E=-log10((1+count_ge)/(1+N)). q99 linear on B. Strict >. AP sklearn average_precision_score. Event hit 10*count>=n.',
        phase_receipts=snapshots,initial_event_freeze=snap('02_event_check')['utc'],prior_stop=earlier,missing=missing,
        protection=dict(path='integrity.json',**receipt(RUN/'integrity.json')),tests=tests)
    dump('input_manifest.json',manifest)
    decision=dict(status='FAILED',overall_status='FAILED',reason_code='FAILED_FUSION_REPRODUCTION',run_id=RUN.name,
        utc=now(),stage_status={'inventory':'COMPLETED','event_table':'COMPLETED','P0-2':'FAILED','P0-1':'BLOCKED','tests':'COMPLETED','protection':'COMPLETED'},
        datasets=stages,checks=counts,failures=failures,unavailable=[x for x in items if x['status']=='NOT_AVAILABLE'],
        failure_location=dict(object='scalar 3B AUROC',count=1,max_abs=float(failures[0]['difference']),first_key='SWaT/REC_PLUS_S3/auroc',largest_key='SWaT/REC_PLUS_S3/auroc',
         original_pointwise_comparison=None,reason='same-path original reference points not available. No subsequent fusion metrics computed.',cross_path_only='archive_differences.csv'),
        missing=missing,tests=tests,protection=dict(status=summary['status'],unchanged=summary['files']['unchanged'],total=summary['files']['before_count'],git_delta=summary['git']['changes_since_first'],index_changed=False,primary_overwrite=False,receipt='integrity.json'),
        prior_stop=OLD,fit601_file_availability_only=evidence['SWaT']['test']['fit601'],event_table=rows(RUN/'event_summary.csv'),
        conclusions={'HAI21':'T2-E06 gained and T2-E19 lost. T2-E14 both miss. AP improves against REC; event count unchanged.',
            'SWaT':'REC loses AP at calibration. No supported merge change or event attribution.',
            'S3_increment_vs_S2_in_fusion':'UNDETERMINED. No paired Normal S2. Target screening conditioned on S3 stability.'},
        recovery_order=['Recover external same-version Normal D2 or z and pred_cross with ordered targets, references and keys for both A and paired B.',
          'Recover original 3B SWaT per-endpoint D3 and F4, preprocessing dtype and keys, verify against frozen metrics before any dependent work.',
          'If archives cannot be restored, separate authorization is needed for prediction or refit. No substitution permitted.'],
        inputs_sha256=sha(RUN/'input_manifest.json'),non_actions=['training','inference','Ridge refit','method change','reselection','FIT601 removal','test tuning','PA','oracle','primary overwrite','git add','commit','push','external upload'])
    dump('decision.json',decision)
    log('decision',decision['status'],counts,'initial stop files',len(earlier['retained']))
if __name__=='__main__':make()
