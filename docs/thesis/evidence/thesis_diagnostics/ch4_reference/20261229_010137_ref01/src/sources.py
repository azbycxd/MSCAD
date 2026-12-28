from refcommon import *
def inventory():
    version=protect();prot=js(D/'protocol.json');brief=Path(prot['brief'])
    req(sha(brief)==prot['sha256'].lower() and brief.read_text(encoding='utf-8-sig').splitlines()==prot['rules'].splitlines(),'brief')
    wanted={brief,R/'AGENTS.md'};pins={}
    def add(p,h):
        p=Path(p);h=h.lower();req(pins.get(p,h)==h,('source conflict',p))
        pins[p]=h;wanted.add(p)
    req(sha(F/'delivery_files.json')=='1ebcde5ad79119aaad1631f1474a1373267cffc57656e28e0b0006860889ce0f','F delivery')
    for folder in [F,P,Q]:
        m=folder/'delivery_files.json';wanted.add(m)
        for path,v in js(m)['files'].items():add(folder/path,v['sha256'])
    for p,v in js(F/'input_manifest.json')['files'].items():add(p,v['sha256'])
    # P0-R also binds the v6 and P0 thresholds, scores and interfaces.
    for folder in [P,Q]:
        for p,v in js(folder/'input_manifest.json')['files'].items():
            if Path(p).parent==V or Path(p) in wanted:
                if v.get('sha256'):add(p,v['sha256'])
    for n,h in js(V/'manifest.json')['delivery_hashes'].items():
        if ('controlled' not in n and 'comut' not in n):add(V/n,h)
    for n in ['manifest.json','artifact_validation.json','metrics_main.csv','events_hai.csv','replay_hai.json','protocol_v6.md','normal_stats.csv','normal_reference_hai.csv',*[f'scores_hai_S{i}.parquet' for i in [1,2,3]]]:wanted.add(V/n)
    for n in ['Normal_v1','Attack_v0']:wanted.add(R/f'dataset/Swat_2015/Physical/SWaT_Dataset_{n}.xlsx')
    for n in ['data/transforms.py','data/swat2015_official.py','scripts/thesis/00_audit/cache_swat2015_official.py','scripts/thesis/00_audit/audit_hai21_a0.py','scripts/thesis/06_validity/real_v6.py','scripts/thesis/02_collaboration/run_innovation3b_tail_fusion_final.py','scripts/thesis/02_collaboration/run_hai21_b1_real.py','scripts/thesis/02_collaboration/run_hai21_final_unified.py','docs/thesis/baseline_protocol.md']:wanted.add(R/n)
    for n in ['thesis_hai21_a0_audit/file_manifest.csv','thesis_hai21_a0_audit/variable_schema.csv','thesis_midterm_s1/a0_rec_baseline/scaler.npz','thesis_baselines/baseline_manifest.json','thesis_hai21_b1_real/high_collaboration_events_frozen.csv','thesis_t25_swat2015_protocol/segment_manifest.json']:wanted.add(O/n)
    for name,count in [('train',3),('test',5)]:
        for i in range(count):wanted.add(R/f'dataset/hai/hai-21.03/{name}{i+1}.csv.gz')
    paths={};missing=[];different=[]
    for p in sorted(wanted):
        if not p.is_file():missing.append(str(p));continue
        h=sha(p)
        if p in pins and h!=pins[p]:different.append(str(p))
        paths[str(p)]=dict(sha256=h,bytes=p.stat().st_size,prior_sha256=pins.get(p))
    log('initial',len(paths),'pinned',len(pins),'missing',missing,'changed',different)
    req(not different and not missing,'source files')
    req(js(Q/'decision.json')['HAI21']['status']=='COMPLETED' and js(Q/'decision.json')['SWaT']['old_reproduction']=='FAILED_FUSION_REPRODUCTION','prior scope')
    req(js(F/'decision.json')['validity_status']=='PARTIAL','previous validity')
    env={x:importlib.metadata.version(x) for x in ['torch','numpy','pandas','scipy','scikit-learn','matplotlib','pytest','pyarrow']}
    save('input_manifest.json',files=paths,hashes_verified=len(pins),different=different,missing=missing,environment=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),**env),head=git('rev-parse','HEAD')[0],index=version,protocol=sha(D/'protocol.json'),baseline_supplement='baseline_inputs.json')
    save('receipts/inputs.json',digest=sha(D/'input_manifest.json'))
def extra():
    import baselines
    guard();paths=sorted(set(map(Path,baselines.inputs())))
    objects={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths}
    save('baseline_inputs.json',files=objects);log('baseline sources',len(objects))
if __name__=='__main__':run(extra if len(sys.argv)>1 else inventory)
