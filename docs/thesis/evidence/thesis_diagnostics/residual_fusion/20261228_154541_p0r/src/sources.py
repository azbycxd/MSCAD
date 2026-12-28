"""RETROSPECTIVE_DIAGNOSTIC. Pin source paths before normal recovery. No raw Test files."""
from base_r import *
def main():
    import sklearn,pandas,scipy,pyarrow,zipfile
    g0=js(D/'git_before.json');st=state()
    require(all(st[k]==g0[k] for k in st),'Git delta')
    require(st['head']=='7607b5fc44aaf72f2f5b6d4ab7ddd6e6ebb6fd2e','wrong worktree')
    src=js(P/'snapshots/01_sources.json');deliv=js(P/'delivery_files.json')
    require(deliv['diagnostic_status']=='FAILED','P0 binding')
    files={}
    def pin(q,role,expect=None):
        p=Path(q);h=sha(p)
        if expect:require(h==expect,(p,expect,h))
        if str(p) in src['files']:require(src['files'][str(p)]['sha256']==h,('P0',p))
        files[str(p)]={'sha256':h,'bytes':p.stat().st_size,'role':role}
    for k,info in deliv['files'].items():pin(P/k,'P0 original receipt',info['sha256'])
    pin(P/'delivery_files.json','P0 original inventory')
    published=js(G/'docs/thesis/evidence/thesis_diagnostics/residual_fusion/publication_manifest.json')
    require(all(sha(R/x['source'])==x['sha256'] for x in published['files'] if P.name in x['source']),'P0 publication')
    pin(R/'MSCAD_P0_Residual_Fusion_Codex.md','prior P0 only',js(P/'integrity.json')['files']['brief_sha256'])
    for code in [R/k for k in src['source_comparison']]+[CO/'run_wadi_b1_external.py',CO/'run_hai21_b1_real.py',VA/'normal_v6_gate.py',R/'data/transforms.py',R/'data/swat2015_official.py']:
        pin(code,'read-only definition',hashlib.sha256(ref(code)).hexdigest())
    v=js(V/'manifest.json')
    env=dict(python=sys.version,numpy=np.__version__,pandas=pandas.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pyarrow=pyarrow.__version__)
    require(all(x==v['environment'][k] for k,x in env.items()),'v6 environment')
    for x in v['inputs']:
        p=Path(x['path'])
        if (p.parent==T and p.name.startswith('train')) or p.parent in (U,H,VA):
            pin(p,'v6 declared input',x['sha256'])
    for f in ['train1.csv.gz','train2.csv.gz','train3.csv.gz']:
        b=next(x for x in rows(H/'file_manifest.csv') if x['file']==f)
        require(files[str(T/f)]['sha256']==b['sha256'] and int(b['attack_count'])==0,'Normal identity '+f)
    for p,v0 in src['files'].items():
        q=Path(p)
        if q.suffix in ('.pt','.pth','.ckpt'):continue
        if (q.parent in [V,S,U,B,E,H,A] and 'swat' not in q.name.lower()) or ('hai' in p.lower() and q.is_relative_to(O)) or q.name in ['table_1_strict_baselines.csv','fusion_event_summary.csv']:
            pin(q,'P0 archive or prior evidence',v0['sha256'])
    for p in (A/'ridge_state.json',A/'ridge_state.npz',A/'target_list.json',A/'manifest.json',E/'hai21_dual_coefficients.npz',V/'input_integrity.json',V/'normal_statistics_v5_comparison.json',O/'thesis_stability/hai/tail/seed_1/manifest.json'):
        pin(p,'candidate or binding evidence')
    for p in [O/'thesis_evaluation/literature_compatible/raw_scores/swat'/m/'provenance.json' for m in ('ours_dual','ours_tail')]+[O/'thesis_stability/swat/tail/seed_1/manifest.json',O/'thesis_ablation/innovation3/manifest.json',O/'thesis_swat2015_final_unified/manifest.json']:
        if p.exists():pin(p,'SWaT archive metadata only')
    for p in B.iterdir():
        if p.suffix in ('.csv','.json'):pin(p,'3B archived evidence')

    # Use the preceding archive index, not a second all-project search.
    require(sha(OLD/'input_manifest.json')==js(OLD/'normal_freeze.json')['source'],'preflight source manifest')
    pin(OLD/'input_manifest.json','preflight metadata only')
    pin(OLD/'snapshots/archive_inventory.json','prior archive search')
    for name in ['normal_freeze.json','hai_normal_only.npz','normal_stats.csv','snapshots/01_coefficients.json','git_before.json']:
        pin(OLD/name,'preflight replica, not historical evidence')
    require(sha(OLD/'hai_normal_only.npz')==js(OLD/'normal_freeze.json')['normal_sha256'],'preflight archive')
    for f in [p for p in OLD.rglob('*') if p.is_file()]:
        if str(f) not in files:pin(f,'protected preflight file, excluded as a scoring source')
    archives=js(OLD/'snapshots/archive_inventory.json')['archives']
    doc=next((D/'protocol').glob('MSCAD_P0R*.md'))
    for f in [doc,Path.home()/'Downloads'/doc.name]:pin(f,'P0-R instruction',BRIEF)
    for p in [E2REF.with_suffix('.json'),E2REF, O/'thesis_ablation/ablation_git_inventory.csv',O/'thesis_stability/swat/rec/seed_1/scaler_provenance.json']:
        if p.exists():pin(p,'reference or metadata only')
    for p in [O/'thesis_midterm_s1/cache/cache_manifest.json',O/'thesis_midterm_s1/a0_rec_baseline/scaler.npz',O/'thesis_t25_swat2015_protocol/segment_manifest.json',O/'thesis_swat2015_final_unified/dual_targets_unified_frozen.csv',O/'thesis_swat_final_unified/dual_targets_unified_frozen.csv']:
        if p.exists():pin(p,'SWaT archive metadata only')
    for m in ('ours_dual','ours_tail'):
        pin(O/'thesis_evaluation/literature_compatible/raw_scores/swat'/m/'test_raw_scores.npz','SWaT hash only')
    pub=G/'docs/thesis/evidence/thesis_diagnostics/residual_fusion/publication_manifest.json'
    obj=git(G,'show',PUB+':'+pub.relative_to(G).as_posix())
    pin(pub,'published P0 evidence',hashlib.sha256(obj).hexdigest())
    require(len([x for x in published['files'] if P.name in x['source']])==63,'P0 published count')
    require(git(G,'rev-parse',PUB+'^').decode().strip()==src['ref'],'base commit ancestry')
    require(sha(g0['index_path'])==g0['index_sha256'].lower() and not g0['writers_candidate'],'index or possible writer')
    for p in files: check_share(p)
    save('authorization.json',scope=AUTH,source='explicit user message, not the example',protocol=doc,sha256=BRIEF,original_p0_sha256=sha(R/'MSCAD_P0_Residual_Fusion_Codex.md'),
      use='frozen coefficients for HAI Normal only',refit_exercised=False,raw_test_access=False,swat='archive + code only',blocked=['Test prediction','new fitting if coefficients are usable','deep training','SWaT replay','target selection','test tuning','write official assets','Git staging, commit or push'])
    save('snapshots/archive_inventory.json',archives=archives,scope='prior ZIP directory scan. Protected preflight replica not used as a historical input')
    require(all(not(Path(k).parent==T and Path(k).name.startswith('test')) for k in files),'raw Test forbidden')
    save('input_manifest.json',status='COMPLETED',files=files,repo=st['head'],source_reference=src['ref'],prior_diagnostic=P,
        user_scope='HAI_NORMAL_REFIT only if no proven frozen coefficients. Test arrays only. SWaT archive/code only.',
        specification=doc,prior_preflight=OLD,publication_commit=PUB,run_id=D.name,git_index_sha256=g0['index_sha256'],before=st,all_paths_checked_no_writer=True,
        hash_algorithm='SHA256 on file bytes. Array hashes on C-order bytes, dtype and shape separately.',environment=env,
        first_choice='ABL1 d2_no_gate HAI. Same fit universe as v6, grouping and Normal prefixes. Must verify all source, normal and replay gates. E1 fits a different output matrix.',
        gates={'coefficient_order':'by target and lag','Normal S2 reference':'exact all target values, full validation, original q99','S3':'v6 exact array hash and grouped references','test':'P0 saved hash per score + binding, A2 1e-6 and saved exact P0 values','new_comparison':'only after HAI dependencies; no SWaT evaluation'})
    log('files',len(files),'archive inventories',len(archives))
if __name__=='__main__':run('sources',main)