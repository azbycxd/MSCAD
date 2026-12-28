"""SWaT archive and code only. Never load feature or score arrays."""
from base_r import *
def main():
    prov=O/'thesis_evaluation/literature_compatible/raw_scores/swat'
    items=[]
    inv=js(P/'snapshots/01_sources.json')['files']
    for m in ['ours_dual','ours_tail']:
        root=prov/m
        f=root/'test_raw_scores.npz';j=js(root/'provenance.json')
        h=sha(f)
        require(h==inv[str(f)]['sha256']==j['archive_sha256'],m)
        require(j['artifact_origin']=='DETERMINISTIC_RECONSTRUCTION','check provenance')
        items.append(dict(name=m,source=str(f),origin=j['artifact_origin'],sha256=h,equivalent_original_3B=False))
    a2=O/'thesis_ablation/innovation3/manifest.json'
    h=items[0]['sha256']
    require(h in a2.read_text(encoding='utf-8-sig') and h==js(O/'thesis_stability/swat/tail/seed_1/manifest.json')['dual_artifact_hashes']['raw_test'],'A2 and stability source')
    old=js(P/'decision.json')
    failure=old['failures'][0]
    require(failure['dataset']=='SWaT' and failure['check']=='REC_PLUS_S3_auroc','P0 failure')
    diffs=[x for x in rows(P/'archive_differences.csv') if x['dataset']=='SWaT']
    names=sorted(p.name for p in B.iterdir() if p.is_file())
    require(all(Path(n).suffix in ['.json','.csv'] for n in names),'3B archive changed, re-audit')
    paths=[
        ('3B','02_collaboration/run_innovation3b_tail_fusion_final.py','91-109,132-137,150-180,257-261,291','3B 原始单支行来自 Final Unified。3B 内部在原精度上先做标准化，后转 float64。正常参考按组计算。目录内仅表格和摘要。'),
        ('Final Unified','02_collaboration/run_swat2015_final_unified.py','233-244','先转 float64 再做标准化。单支复现不保证 3B 内部路径等价。'),
        ('v6','06_validity/real_v6.py','59,94-95','先将分段观测转为 float64 再做标准化。'),
        ('E2-R1D','00_audit/recover_e2_r1d_artifacts.py','321-323,346-375','原精度标准化后转 float64，使用 E1 系数按目标重建参考。重建不能替代缺失的同次原档。'),
        ('A2','03_ablation/run_innovation3_a2.py','81-100,181-186','复用 E2 的 D3 / F4，非独立证据。'),
        ('STAB','04_multiseed/run_stability_p1.py','262-269,672-684,714-719','引用 E2 的 D3，非独立原始档。')]
    csvout('swat_code_paths.csv',[dict(component=a,path=b,lines=c,sha256=sha(R/'scripts/thesis'/b),finding=d) for a,b,c,d in paths])
    save('swat_archive_audit.json',status='COMPLETED',scope='ARCHIVE_AND_CODE_ONLY',old_reproduction='FAILED',dependent_analysis='BLOCKED',original_3b_test_archive='NOT_AVAILABLE_LOCALLY',path=B,table_files=names,
        known_reconstructions=items,prior_failure_only=failure,archived_differences_only=diffs,formal_gate_passed=False,root_cause='UNRESOLVED',
        additional_checks={str(R/'data'/name):sha(R/'data'/name) for name in ('transforms.py','swat2015_official.py')},
        inputs_read_as_values=False,swat_recalculated=False)
if __name__=='__main__':run('swat_archive',main)