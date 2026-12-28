from common import *
import zipfile
def inventory():
    log('inventory.py',RUN.name)
    paths={}
    def add(p,role):
        p=Path(p)
        if str(p) in paths:return
        item=paths[str(p)]={'role':role,'status':'FOUND' if p.is_file() else 'NOT_AVAILABLE'}
        if p.is_file():
            item.update(sha256=sha(p),bytes=p.stat().st_size)
            if p.suffix=='.npz':
                keys=item['arrays']={}
                with zipfile.ZipFile(p) as f:
                    for k in f.namelist():
                        with f.open(k) as z:
                            shape,order,typ=np.lib.format._read_array_header(z,np.lib.format.read_magic(z))
                            keys[k[:-4]]=dict(dtype=str(typ),shape=shape,fortran=order,zip_crc32=hex(f.getinfo(k).CRC))
            elif p.suffix=='.parquet':
                import pyarrow.parquet as pq
                m=pq.ParquetFile(p);item.update(rows=m.metadata.num_rows,schema=str(m.schema_arrow.remove_metadata()))
    sources=['02_collaboration/run_innovation3b_tail_fusion_final.py','02_collaboration/run_swat2015_final_unified.py','02_collaboration/run_hai21_final_unified.py','03_ablation/run_innovation3_a2.py','03_ablation/run_innovation2_a1.py','04_multiseed/run_stability_p1.py','05_efficiency/run_efficiency_e1.py','00_audit/recover_e2_r1d_artifacts.py']+['06_validity/'+n+'.py' for n in ['run_validity_p1_v6','real_v6','real_helper','stats_v5','evaluation_v5']]
    compare={}
    for name in sources:
        rel='scripts/thesis/'+name;p=ROOT/rel;add(p,'read-only method source')
        ref=subprocess.check_output(['git','-C',str(REF),'show',BASE+':'+rel])
        compare[rel]=dict(commit_sha256=hashlib.sha256(ref).hexdigest(),local_sha256=sha(p),identical=p.read_bytes()==ref)
    for p in [ROOT/'MSCAD_P0_Residual_Fusion_Codex.md',ROOT/'AGENTS.md']:add(p,'protocol')
    for name in ['manifest.json','innovation3b_summary.json','cross_dataset_metrics.csv','hai_event_metrics.csv','swat_event_metrics.csv','branch_dominance_test.csv']:add(B/name,'3B official')
    for name in ['thesis_hai21_a0_audit/attack_events_50.csv','thesis_hai21_a0_audit/file_manifest.csv','thesis_t25_swat2015_protocol/canonical_attack_events.csv','thesis_t25_swat2015_protocol/segment_manifest.json','thesis_midterm_s1/cache/attack_v0_timestamps.npy','thesis_midterm_s1/cache/attack_v0_labels.npy','thesis_midterm_s1/cache/cache_manifest.json','thesis_hai21_b1_real/high_collaboration_events_frozen.csv']:add(O/name,'binding')
    for name in ['thesis_midterm_s1/a0_rec_baseline/test_scores.npz','thesis_s6_swat_phenomenon_audit/a0_validation_scores.npy','thesis_midterm_s1/a0_rec_baseline/scaler.npz','thesis_midterm_s1/a0_rec_baseline/best.pt','thesis_hai21_b1_real/rec_best.pt']:add(O/name,'original REC, checkpoints hash only')
    for name in ['thesis_tables/table_1_strict_baselines.csv','thesis_ablation/innovation3/fusion_event_summary.csv','thesis_ablation/innovation3/manifest.json','thesis_efficiency_final/manifest.json','thesis_stability/manifest.json','thesis_stability/seed_manifest.json']:add(O/name,'audit / provenance')
    for name in ['manifest.json','metrics_main.csv','replay_check.json','normal_stats.csv','normal_stats.sha256','REPORT.md','sensitivity_skill_only.csv','artifact_validation.json']:add(V/name,'validated v6; skill scope only')
    for d in DATA:
        for name in ['dual_targets_unified_frozen.csv','thresholds.json','global_metrics.csv','event_metrics_'+('50' if d=='hai' else '36')+'.csv','manifest.json']:add(unif(d)/name,'official single branch')
        for name in ('shared_source_#.json','normal_reference_#.csv','scores_#_S2.parquet','scores_#_S3.parquet','events_#.csv','per_target_scores_#.parquet','shared_predictions_#.npz','replay_#.json','archive_difference_#.json'):add(V/name.replace('#',d),'v6 replay Test / Normal reference')
        for m in ('rec','tail'):
            for p in sorted(stab(d,m).iterdir()):
                if p.is_file():add(p,'formal seed 1 REC' if m=='rec' else 'seed 1 TAIL downstream reconstruction only')
        for p in [a1(d)/'stage_D_scores.npz',a1(d)/'stage_D_manifest.json',*[AB/f'innovation2/d2_no_gate/{d}'/n for n in ['validation_scores.npz','test_scores.npz','calibration_stats.json','manifest.json']]]:add(p,'A1 D3 / D2 no-gate disagreement archive, not S2')
        add(eff(d),'E1 frozen 3B calibration A and threshold')
        for p in [a2(d),*[alt(d,m) for m in ('rec','dual','tail')]]:add(p,'E2 / derived A2 cross-check only')
    evidence={}
    for rel in ['thesis_tables/table_1_strict_baselines.csv','thesis_ablation/innovation3/fusion_event_summary.csv','thesis_validity/p1_residual_controls_v6/REPORT.md','thesis_validity/p1_residual_controls_v6/metrics_main.csv','thesis_validity/p1_residual_controls_v6/manifest.json']:
        p=REF/'docs/thesis/evidence'/rel;add(p,'publication evidence')
        evidence[rel]=sha(p)==sha(O/rel)
    for ref in jread(RUN/'snapshots/source_hashes_3b.json'):require(paths[ref['Path']]['sha256']==ref['Hash'].lower(),'3B hash')
    checks={}
    for key,x in jread(AB/'innovation3/manifest.json')['source_artifacts'].items():
        p=str(ROOT/x['path'])
        if p in paths:checks[key]=paths[p].get('sha256')==x['sha256']
    dump('snapshots/01_sources.json',dict(run=RUN.name,root=ROOT,utc=now(),hash='SHA256: file bytes; array C-order bytes with separate dtype and shape',git=jread(RUN/'git_before.json'),environment=versions(),ref=BASE,source_comparison=compare,publication=evidence,a2_links=checks,files=paths))
    print('source differences',[k for k,v in compare.items() if not v['identical']],'evidence',evidence,'A2',checks,len(paths))
if __name__=='__main__':inventory()
