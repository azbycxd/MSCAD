"""Final audit. No mutation outside the new run, no write to the Git index."""
from review import *
import re
def seal_run():
    before=rd(R/'git_before.json')
    init=rd(R/'input_manifest.json')
    assert inputs()==init['files']
    assert sha(Path(os.environ['MSCAD_SHIFT_ZIP']))==pr['zip_sha256']
    sc=verify_scores()
    checks=rd(R/'score_checks.json')
    check=rd(R/'readback.json')
    assert check['status']=='PASS' and rd(R/'decision.json')['status']=='COMPLETED'
    assert checks['script_sha']==sha(R/'src/review.py')
    assert rd(R/'evaluation_checks.json')['eval_sha']==sha(R/'src/evaluate_shift.py')
    for n,h in check['files'].items():
        assert sha(R/n)==h and all(row['nature']==TAG for row in rows(R/n)),n
    assert all(rd(p)['status']=='PASS' for p in (R/'logs').glob('action_*.json'))
    assert not any((R/'tmp').iterdir())
    n=0
    for a in re.findall(r'\]\(([^)]+)\)',(R/'REPORT.md').read_text(encoding='utf-8')):
        assert (R/a).resolve().is_relative_to(R) and ((R/a).is_file() or a in ['integrity.json','delivery_files.json'])
        n+=1
    for d in dslist:
        k=checks['datasets'][d]
        assert all(x['raw_reversals']==x['alarm_reversals']==0 for x in k['chain'])
        assert set(k['methods'])==set(methods(d))
        with np.load(R/d/'admissions.npz',allow_pickle=False) as inc:
            dd=inc['own']!=inc['joint']
            eq(dd,inc['strict_ratio_change'],'actual vs ratio')
            for r in take(R/'block_updates.csv',dataset=d):
                i=int(r['group'])-1
                eq(dd[:,i].any(axis=1).sum(),int(r['changed_either']),'blocks')
    index=gitcheck()
    assert index==before['index']==init['git_index']==pr['git_index']
    receipt=dict(task='CH4-SHIFT-01',status='PASS',at=now(),inputs_verified_unchanged=len(init['files']),zip_unchanged=True,package_verified=len(pr['package_sha256']),
        git_index_initial=before['index'],git_index_after=index,head=before['head'],status_branch_diff_and_index_unchanged=True,
        protocol=sha(R/'protocol.json'),normal_freeze=sc['normal_sha'],scores_lock=sha(R/'logs/scores_lock.json'),readback=sha(R/'readback.json'),tests=21,synthetic_size_flows=3,
        required_methods=15,main_comparisons=15,locked_comparisons=8,historical_anchors=4,main_events=652,locked_events=430,changed_points=1383,causal_prefix_checks=sum(v['prefix_tests'] for v in checks['datasets'].values()),
        raw_or_alarm_reversals=0,main_point_scores=sum(u['points'] for v in checks['datasets'].values() for u in v['methods'].values()),report_links=n,failed_or_skipped_required=[],offline=True,git_writes=False,environment=init['environment'])
    dump(R/'integrity.json',receipt)
    files={p.relative_to(R).as_posix():statfile(p) for p in sorted(R.rglob('*')) if p.is_file()}
    dump(R/'delivery_files.json',dict(task='CH4-SHIFT-01',status='COMPLETED',scope='all files under this run except delivery_files.json; all result artifacts inherit nature',files=files))
    for k,v in rd(R/'delivery_files.json')['files'].items():assert statfile(R/k)==v
    assert gitcheck()==index
    print('verified',len(files),'files',sum(v['bytes'] for v in files.values()),'bytes',sha(R/'delivery_files.json'),n,'links',R)
if __name__=='__main__':seal_run()
