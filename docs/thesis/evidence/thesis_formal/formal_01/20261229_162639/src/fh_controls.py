from fm import *
def history():
    cfg=proto();hp=js(H/'protocol.json')
    assert sha(H/'delivery_files.json')==cfg['inputs'][proj(H/'delivery_files.json')]
    for D in [H,G]:
        for k,v in js(D/'delivery_files.json')['files'].items():
            path=D/k
            assert sha(path)==v['sha256'] and path.stat().st_size==v['bytes'],str(path)
    for k,v in hp['package'].items():assert sha(H/'src'/k)==v
    for k,v in hp['source_files'].items():assert sha(P/k)==v['sha256']
    for d,files in hp['datasets'].items():
        for k,v in files.items():assert sha(P/v['path'])==v['sha256']
    rep=js(H/'reproduction.json')
    assert rep['status']=='PASS' and all(rep['datasets'][d]['exact_reproduction'] for d in dslist)
    assert js(H/'readback.json')['status']=='PASS'
    archive=js(PK/'archive_hashes.json')
    for k,h in archive['tables'].items():assert sha(H/k)==sha(pub/archive['path']/k)==h
    assert sha(pub/archive['path']/'src/guard.py')==sha(H/'src/guard.py')==sha(G/'src/guard.py')==fc.GUARD_SHA
    au=js(R/'logs/audit_history.txt');assert au['event_records']==258 and au['paired_rows']==6 and len(au['summary'])==9
    tab(tb/'history_H.csv',[{**v,'nature':'H_ARCHIVE','verification':'ALL_SEALED_HASHES_AND_PRIOR_EXACT_REPLAY'} for v in rows(H/'metrics.csv')+rows(H/'swat_no28.csv')])
    dump(mn/'history_H.json',dict(status='PASS',scope='Historical protocol only. All GUARD and STAGE-PAIR delivery hashes verified including arrays. Prior exact replay cited; no new H inference or scoring.',records=au,GUARD=len(js(G/'delivery_files.json')['files']),STAGE_PAIR=len(js(H/'delivery_files.json')['files']),prior_replay=sha(H/'reproduction.json'),prior_readback=sha(H/'readback.json'),old_3B=cfg['old_3B']))
    print('H verified')
def controls():
    pre=js(V/'manifest.json'); donor=js(V/'donor_manifest_audit.json');v=js(V/'controlled_consistency.json');com=js(V/'comut_replay.json')
    assert pre['status']=='VALIDITY_P1_COMPLETED' and js(V/'artifact_validation.json')['status']=='PASS'
    for k in ['controlled_swat.csv','normal_stats.csv']:assert sha(V/k)==pre['delivery_hashes'][k]
    for k in ['controlled_swat.csv','comut.csv','controlled_consistency.json','donor_manifest_audit.json','comut_replay.json']:
        assert sha(V/k)==sha(pub/'docs/thesis/evidence/thesis_validity/p1_residual_controls_v6'/k),k
    donorfile=P/'outputs/thesis_innovation2b2_relation_breaking/donor_manifest.csv'
    d0=P/'outputs/thesis_innovation2d0_dual_view_comut/case_metrics.csv'
    ref={Path(q['path']):q['sha256'] for q in pre['inputs']}
    assert sha(donorfile)==ref[donorfile]==donor['donor_manifest_sha256'] and sha(d0)==ref[d0]
    assert v['s1_consistency']==donor['status']=='PASS' and donor['total_pairs']==12000 and donor['no_new_corruption'] and donor['no_cross_target_aggregation']
    assert all(x['s1_raw_clean_sha256']==x['s1_raw_corrupt_sha256'] and x['s1_pair_max_abs_difference']==0 for x in v['checks'])
    records=rows(donorfile)
    ctl=rows(V/'controlled_swat.csv');co=rows(V/'comut.csv')
    assert len(ctl)==18 and len(co)==39
    # No rounding or tolerance applied. Require identical metric reproduction from archived scores.
    sys.path.insert(0,str(V/'_deps'))
    import pyarrow.parquet as pq
    from sklearn.metrics import average_precision_score,roc_auc_score
    t=pq.read_table(V/'comut_scores.parquet').to_pandas()
    excursions=[]
    for x in co:
        z=t.loc[(t.case_name==x['case_name']) & (t.score_id==x['score'])]
        assert len(z)==9970 and z.valid_mask.all(),(x['score'],t.score_id.unique())
        for k,fn in [('aupr',average_precision_score),('auroc',roc_auc_score)]:
            actual=fn(z.raw_label.to_numpy(),z.score.to_numpy())
            assert actual==float(x[k]),(actual,x)
            if not 0<=actual<=1:excursions.append(dict(case=x['case_name'],score=x['score'],metric=k,value=actual,identical_to_archive=True,ulp=(actual-1)/np.spacing(1.)))
    for group in [ctl,co]:
        assert all(z['normal_stats_sha256']==pre['normal_stats_sha256'] and 0<=float(z['auroc'])<=1 and np.isfinite(float(z['aupr'])) for z in group)
    for x in donor['cases']:
        k=x['target'];r=[q for q in records if q['target']==k]
        assert x['target_excluded'] and x['self_and_target_from_clean'] and x['cross_only_from_donor']
        assert len(r)==2000 and sorted(int(j['sample_index']) for j in r)==list(range(2000))
        assert all(445563<=int(z[key])<495000 for z in r for key in ['clean_endpoint','donor_endpoint'])
        s=[q for q in ctl if q['target']==k]
        assert {j['score'] for j in s}=={'S1','S2','S3'} and all(j['cross_sources'].split(';')==x['cross_sources'] and int(j['sample_pairs'])==2000 for j in s)
    assert len(com['replay'])==13 and all(x['passed'] for x in com['replay'])
    for x in rows(d0):
        case=x['case_name'];rs=[r for r in co if r['case_name']==case]
        assert {q['score'] for q in rs}=={'S1','S2','S3'} and all(int(q['test_point_count'])==9970 for q in rs)
        assert len([k for k in ref if k.parent.name==case and k.name in ['train_no_anomaly.csv','test.csv']])==2
        pre3=next(q for q in rs if q['score']=='S3')
        for k in ['auroc','aupr']:assert abs(float(pre3[k])-float(x[k]))<=1e-12
    summary=[]
    for r,tag in [(ctl,'controlled_swat'),(co,'comut')]:
        tab(tb/f'H_{tag}.csv',[dict(nature='H_ARCHIVE',source='v6',**x) for x in r])
        for m in ['S1','S2','S3']:
            sub=[x for x in r if x['score']==m]
            summary.append(dict(nature='H_ARCHIVE',task=tag,criterion=m,units=len(sub),**{'median_'+k:np.median([float(x[k]) for x in sub]) for k in ['auroc','aupr']}))
    tab(tb/'H_controls.csv',summary)
    dump(mn/'H_controls.json',dict(at=time0(),mode='verified v6 archived results only, no new controlled runs or CoMuT data access',targets=donor['targets'],cases=13,samples=12000,archived_comut_score_digest=sha(V/'comut_scores.parquet'),raw_range_anomalies=excursions,all_39_AUROC_AP_exact=True,passed=True,inputs=ha([donorfile,d0,V/'comut.csv',V/'controlled_swat.csv',V/'manifest.json'])))
    print('controls verified')
def keys():
    for d in dslist:
        rec=js(mn/f'fd_{d}_binding.json')
        for role in ['A','B','T']:
            path=cache/f'{d}_{role}_raw.npz';assert sha(path)==rec['raw'][role]
            t=load(path,['seg','row','sec','names','group'])
            spans=[v for v in rec['rows'] if v['role']==role]
            q=sum(int(x['n']) for x in spans);assert q==len(t['row'])
            idx=np.concatenate([np.arange(x['n']) for x in spans])
            for key,expected in [('row',np.concatenate([np.arange(x['first'],x['stop']) for x in spans])),('sec',np.concatenate([np.arange(x['first_sec'],x['last_sec']+1) for x in spans])),('seg',np.repeat([x['seg'] for x in spans],[x['n'] for x in spans]))]:assert np.array_equal(expected,t[key])
            assert len(np.unique(t['sec']))==q
            for n,tag in [(63,'stage'),(67,'common')]:assert int((idx>=n).sum())==fc.expected_counts(d)[role+'_'+tag]
            if role=='T':
                if d=='hai':
                    assert sum(x['n'] for x in rec['removed'])==43202 and all(x['different']==0 for x in rec['removed'])
                    assert t['row'][(idx>=67)&(t['seg']==3)][0]==43268
                else:
                    assert t['row'][t['seg']==2][0]==298837 and np.max(np.diff(t['sec']))==82
            save(cache/f'{d}_{role}_keys.npz',**t,local=idx)
    cache0=P/'outputs/thesis_midterm_s1/cache'
    pins=ha([*cache.glob('*_keys.npz'),tb/'split_audit.csv',cache0/'attack_v0_labels.npy',cache0/'attack_v0_timestamps.npy',cache0/'cache_manifest.json',P/'outputs/thesis_t25_swat2015_protocol/point_label_policy.json'])
    dump(mn/'key_lock.json',dict(sha256=pins,at=time0(),program=sha(Path(__file__)),status='PASS'))
    print('keys passed')
if __name__=='__main__':execute(globals()[sys.argv[1]])
