from common import *
def scan():
    gitguard()
    pins={}
    def add(p,h,origin):
        req(p not in pins or pins[p][0]==h,('mismatch in pins',p))
        pins[p]=(h,origin)
    def apply(folder,idx,anchor):
        listing=folder/'delivery_files.json';req(sha(listing)==anchor,'delivery')
        add(listing,anchor,'previous verified delivery')
        for key,v in js(listing)['files'].items():add(idx/key,v['sha256'],str(listing.relative_to(base)))
    apply(K,K,rules['anchor_K']);apply(L,base,rules['anchor_L'])
    req(sha(K/'integrity.json')==pins[K/'integrity.json'][0],'K inputs')
    for k,v in js(K/'integrity.json')['files'].items():add(Path(k),v['sha256'],'REF-01/integrity')
    add(B,rules['source_sha256'],'task')
    files=[L/x for x in ['delivery_files.json','metrics_full.csv','events.csv','normal_freeze.json','scores.npz','thresholds.json','protocol.json','normal.npz','decision.json','changes.csv']]
    files+=[K/x for x in ['delivery_files.json','integrity.json','normal_freeze.json','cache/hai_masks.npz','hai_metrics.csv','cap_metrics.csv','cap_events.csv','src/metrics_ref.py']]
    files+=[F/x for x in ['normal_freeze.json','e1_metrics.csv','e1_events.csv','src/normal_ch4.py','src/scores.py','cache/swat_R_real_levels.npz']]
    files+=[Q/x for x in ['normal_freeze.json','hai_normal_only.npz']+[f'normal/train{i}_validation_predictions.npz' for i in (1,2,3)]]
    files += [B,base/'AGENTS.md',S/'mscad_fusion.py',Z,A/'swat_archive_check.json',NY,NG,T25]
    for d in ['hai','swat']:
        files+=[F/f'receipts/{d}_binding.json',normpath(d),testpath(d),stable(d),uni(d),V/f'shared_source_{d}.json',V/f'normal_reference_{d}.csv']
    rec={}
    for p in files:
        req(p in pins,('missing pin',p))
        v=statfile(p);req(v['sha256']==pins[p][0],p)
        rec[B.name if p==B else p.relative_to(base).as_posix()]=dict(**v,origin=pins[p][1])
    with zipfile.ZipFile(Z) as z:
        eq(z.read('mscad_fusion.py'),(S/'mscad_fusion.py').read_bytes(),'archive')
    prev=js(A/'swat_archive_check.json')
    req(prev['status']=='BLOCKED_MISSING_NORMAL_PREDICTION_TRIPLET' and prev['previous_3B']=='FAILED_FUSION_REPRODUCTION','prior SWaT')
    # Only the previously audited record and its directly linked inputs. No new search.
    normal_v=[r['archive'] for r in prev['candidates'] if ('pred_cross' in r['keys'] and 'z' in r['keys'])]
    req(all(('train' in k and '154541_p0r' in k) or k.endswith('shared_predictions_swat.npz') for k in normal_v),'review S2')
    for p in [NY,normpath('swat')]:
        req(not set(headers(p))&{'raw_S2','S2_raw','pred_cross','raw_cross_residual','predicted_cross'},'review S2 evidence')
    req(set(headers(NY))=={'candidate_names','raw_disagreement','calibrated_scores'},'D2 normal')
    save(U/'input_manifest.json',dict(nature=tag,files=rec,source_script='scripts/thesis/07_local_fusion/mscad_fusion.py',prototype_archive_match=True,optional_S2=dict(status='BLOCKED_MISSING_NORMAL_S2',reason='Previous SWaT evidence contains raw |self-cross| and S3 calibration, no normal per-target raw S2 or aligned x and pred_cross. Normal triplets in P0-R belong to HAI. No self prediction required.',prior_candidates_with_z_and_cross=normal_v),old_3B=prev['previous_3B'],git_index=gitguard()))
    save(U/'logs/inputs.json',statfile(U/'input_manifest.json'))
    log('pinned inputs',len(rec),'SWaT S2 not archived')
if __name__=='__main__':runner(scan)