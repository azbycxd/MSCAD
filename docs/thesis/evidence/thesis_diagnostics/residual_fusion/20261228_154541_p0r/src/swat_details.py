"""P0-R §6. Metadata, code and archived checks only. No feature or score values."""
from base_r import *
import zipfile, tarfile
def header(stream):
    version=np.lib.format.read_magic(stream)
    require(version in ((1,0),(2,0)),version)
    shape,fort,dtype=(np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0)(stream)
    return dict(shape=list(shape),dtype=str(dtype),fortran_order=fort)
def inspect_dirs():
    isarchive=lambda n:n.endswith(('.tar.gz','.tgz','.zip','.7z','.rar','.tar','.tar.xz','.tar.bz2','.bak'))
    roots=[B,O,R,R/'docs/thesis',R/'experiments',R/'tmp',G/'docs/thesis/evidence',R.parent]
    checked={};files=[];seen=set()
    while roots:
        folder=roots.pop(0)
        if folder in seen:continue
        seen.add(folder)
        if not folder.is_dir():checked[str(folder)]='absent';continue
        try:ls=list(folder.iterdir())
        except PermissionError:checked[str(folder)]='permission denied';continue
        names=[]
        for f in ls:
            n=f.name.lower()
            if not (folder==B or isarchive(n) or any(s in n for s in ('3b_tail','innovation3b','backup','备份','3b_fusion','3b-final','3b_archive'))):continue
            names.append(f.name)
            if f.is_symlink() or getattr(f,'is_junction',lambda:False)():continue
            if f.is_dir():
                if len(f.relative_to(R.parent).parts)<7 and folder!=R.parent:roots.append(f)
                continue
            if not isarchive(n):continue
            row={'path':str(f),'evidence':'directory names only'}
            try:
                if n.endswith('.zip'):
                    with zipfile.ZipFile(f) as z:names_in=z.namelist()
                elif n.endswith(('.tgz','.tar.gz','.tar','.tar.xz','.tar.bz2')):
                    with tarfile.open(f,mode='r:*') as z:names_in=z.getnames()
                else:
                    row['not_opened']='nonstandard or unsupported archive type'
                    files.append(row);continue
                row.update(entries=len(names_in),candidate_names=[m for m in names_in if any(t in m.lower() for t in ('innovation3b','tail_score','dual_score','fusion_score','3b_tail','_f4','swat_fusion'))])
            except (OSError,ValueError,zipfile.BadZipFile,tarfile.TarError) as ex:row['error']=str(ex)
            files.append(row)
        checked[str(folder)]=sorted(names)
    return checked,files

def main():
    check=js(P/'delivery_files.json')['files']
    for name in ('archive_differences.csv','src/reproduce.py','decision.json'):
        require(sha(P/name)==check[str(Path(name))]['sha256'],name)
    sources={}
    def remember(path):
        sources[str(path)]=sha(path)
        return path
    path3=remember(CO/'run_innovation3b_tail_fusion_final.py')
    tree=ast.parse(path3.read_text(encoding='utf8'))
    writes=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call):continue
        key=ast.unparse(node.func)
        if key.split('.')[-1] in {'to_csv','write_text','json_dump','mkdir','save','savez','savez_compressed','to_parquet','write_bytes','to_pickle','to_json'}:
            writes.append(dict(line=node.lineno,call=key,argument=ast.unparse(node.args[0])[:110] if node.args else ''))
    branches={'3B':(path3,'91–125,132–137,150–180,251–261,291–293','float32 → transform → float64 → split','Normal 分工段联合 cross 计算参考，Test 按目标单列乘法','3B 仅内部计算 D3 后取尾证据最大值。表中单支来自 Final Unified。'),
        'P1 v6':(VA/'real_v6.py','42–59,76–95','split → float64 → transform → float64','Normal 同工段候选联合 cross 生成正式参考。Test 逐目标 score_segment','Final Unified 预测路径。S3 不是原始 3B 逐点档。'),
        'E2-R1D':(R/'scripts/thesis/00_audit/recover_e2_r1d_artifacts.py','319–375,395–404','float32 → transform → float64 → split','E1 冻结系数，Normal 参考逐目标重建，Test 单目标乘法','DETERMINISTIC_RECONSTRUCTION。A2 来自相同 Test 归档。'),
        'STAB seed 1':(R/'scripts/thesis/04_multiseed/run_stability_p1.py','262–305,387–395,672–684,714–720','Test D3 直接读取 E2-R1D，无新 Test D3 transform','Normal 逐目标计算，沿用 E2 参考。Test D3 无新乘法','按种子 REC 与固定 E2 D3 再融合。')}
    for file in [VA/'real_helper.py',CO/'run_swat2015_final_unified.py',CO/'run_wadi_b1_external.py',R/'data/transforms.py',R/'data/swat2015_official.py',R/'scripts/thesis/05_efficiency/run_efficiency_e1.py',R/'scripts/thesis/03_ablation/run_innovation3_a2.py']:remember(file)
    cache=O/'thesis_midterm_s1/cache'
    with (cache/'attack_v0_features.npy').open('rb') as stream:head=header(stream)
    cols=js(remember(cache/'cache_manifest.json'))['column_order']
    segments=js(remember(O/'thesis_t25_swat2015_protocol/segment_manifest.json'))['test_segments']
    require(len(cols)==51 and len(segments)==2 and sum(x['row_count']-63 for x in segments)==449793,'historical segment metadata')
    stats={}
    for p in (O/'thesis_midterm_s1/a0_rec_baseline/scaler.npz',O/'thesis_evaluation/literature_compatible/recovery/reconstructed_artifacts/swat/ours/reconstructed_scaler.npz'):
        with zipfile.ZipFile(remember(p)) as z:
            stats[str(p)]={}
            for member in z.namelist():
                if member.endswith('.npy'):
                    with z.open(member) as stream:stats[str(p)][member]=header(stream)
    with np.load(remember(E/'swat_dual_coefficients.npz'),allow_pickle=False) as z:
        specs=json.loads(z['feature_ordering_json'].item())
    frozen=[r['target'] for r in rows(remember(O/'thesis_swat_final_unified/dual_targets_unified_frozen.csv'))]
    require(len(frozen)==15 and [r['target'] for r in specs]==frozen,'E1 feature metadata')
    info=[]
    for label,(path,lines,transform,mat,note) in branches.items():
        info.append(dict(pathway=label,path=remember(path),lines=lines,sha256=sources[str(path)],cache_dtype=head['dtype'],stats_dtype='float32 (cache native stats inferred from code and archived scaler headers)',transform_order=transform,segments='298837 | 151082, each local index >=63',features='S1 cache.column_order; process and source order, source-major lag-minor. See swat_details.json for frozen E1 feature names.',matrix_grouping=mat,note=note))
    layer=rows(remember(P/'archive_differences.csv'))
    for item in layer:
        k=item['comparison']
        lhs,rhs=('v6 query + E1 A','v6 query + v6 A') if k.startswith('v6A_') else ('v6 query + E1 A','STAB seed 1') if k.startswith('STAB_') else ('v6' if k.endswith('_raw') else 'v6 query + E1 A','E2-R1D via A2')
        item.update(expected_source=lhs,actual_source=rhs,source='P0 archive_differences.csv / src/reproduce.py map_check',source_sha256=sources[str(P/'archive_differences.csv')],source_level='ARCHIVED',new_prediction=False)
        for field in ('first','largest'):
            keys=json.loads(item[field+'_key']) if item[field+'_key'] else [None,None]
            item[field+'_segment_or_file'],item[field+'_local_index']=keys
    dirs,archives=inspect_dirs()
    listed={p.name:sha(p) for p in B.iterdir() if p.is_file()}
    original=js(remember(B/'manifest.json'))
    csvout('swat_paths.csv',info)
    csvout('archive_differences.csv',layer)
    save('swat_details.json',status='FAILED',reason_code='FAILED_FUSION_REPRODUCTION',audit_scope='ARCHIVE_AND_CODE_ONLY',lineage_audit='COMPLETED',original='NO_EVIDENCE_OF_ORIGINAL_POINT_ARCHIVE_IN_INSPECTED_WRITES',original_d3_f4=None,
        runner_writes=sorted(writes,key=lambda w:w['line']),call_chain='main → swat_dataset → fit_dual_state → dual_scores → freeze_tail → dual_scores → apply_tail → point_metrics / events / dominance → CSV and JSON. DOC written separately. json_dump calls path.write_text at line 242. No D3/F4 output argument.',
        prior_gate=js(P/'decision.json')['failures'][0],original_manifest=original['datasets']['SWaT'],original_directory_files=listed,backup_directory_matches=dirs,archive_directories=archives,
        cache_header=head,cache_source=str(cache/'attack_v0_features.npy'),cache_values_read=False,scaler_header_evidence=stats,column_order=cols,segments=segments,normal_A_inclusive=[396063,445530],normal_B_inclusive=[445531,494999],frozen_E1_feature_order=specs,
        dtype_evidence='data/swat2015_official.py:109,120–124 declares float32. data/transforms.py:16–20,42–45 computes mean/std on native Normal and directly subtracts/divides without a common upcast. S1 and E2 headers corroborate stats dtype, not the original 3B in-memory state.',
        proven='3B and v6 use different casting schedules. A2 and STAB reuse E2. Fixed v6 query with either Normal A had zero count changes per P0.',
        unresolved='No certified paired 3B intermediates. Neither precision nor grouped-reference differences can be assigned causal responsibility. Archived alarm equality does not prove ranking equality.',
        historical_event_scope='36 official events, ID21 loss from table only',P01='BLOCKED_MISSING_NORMAL_S2',P02='FAILED_FUSION_REPRODUCTION',new_score=False,source_sha256=sources)
if __name__=='__main__':run('swat_details',main)
