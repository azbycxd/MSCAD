"""Seal the actual local run. Check previous inputs without opening any models."""
from gbase import *
import re
def seal():
    initial=read(R/'inputs.json')
    assert initial['files']==pin_inputs()
    scored()
    check=read(R/'attempt02/checks.json')
    assert check['verify_code']==sha(R/'attempt02/verify_guard_v2.py')
    assert check['score_lock']==sha(R/'scores_lock.json')
    evaluated=read(R/'evaluation.json')
    verify(evaluated['tables'])
    readback=read(R/'readback.json')
    assert readback['status']=='PASS' and readback['eval_sha']==sha(R/'evaluation.json')
    for d in dslist:
        z=check['datasets'][d]
        assert z['lock_reversals']==z['union_errors']==0 and z['order_inversions']==[0,0]
        assert read(R/'test_binding.json')['datasets'][d]['raw_v6_max_diff']==0
    for k in evaluated['tables']:
        assert all(rr['nature']==tag for rr in rows(R/k))
    assert len(rows(R/'metrics.csv'))==8 and len(rows(R/'events.csv'))==344 and len(rows(R/'locked_events.csv'))==430
    commands=[];failed=[]
    for p in sorted((R/'logs').glob('action_*.json')):
        v=read(p);assert sha(Path(v['argv'][2]))==v['script']
        commands.append(dict(phase=Path(v['argv'][2]).name,command=v['argv'],start=v['start'],end=v['end'],status=v['status'],receipt='logs/'+p.name))
        if v['status']!='PASS':failed.append('logs/'+p.name)
    for d in dslist:
        for act in ['freeze','score']:
            path=f'logs/{d}_{act}.json'
            v=read(R/path);assert v['code']==0
            commands.append(dict(phase='run_guard.py '+act,command=v['argv'],start=v['start'],end=v['end'],status='PASS',receipt=path))
    assert len(failed)==1 and 'ValueError: prefix' in read(R/failed[0])['error']
    assert read(R/'decision.json')['status']=='COMPLETED'
    links=re.findall(r'\]\(([^)]+)\)',(R/'REPORT.md').read_text(encoding='utf-8'))
    for k in links:assert (R/k).resolve().is_relative_to(R) and (k in ['integrity.json','delivery_files.json'] or (R/k).is_file())
    assert all(sha(S/k)==v for k,v in ann['files'].items())
    idx=gitcheck();assert idx==initial['index']
    dump('commands.json',dict(cwd=str(base),initial_unittest=dict(cwd=str(S),command=[sys.executable,'-B','-m','unittest','-v'],log='logs/unit.txt'),
        calls=sorted(commands,key=lambda x:x['start']),adapter_imports=[str(R/'attempt02'),str(S)],description='Later checks run via runpy.run_path with the two listed import directories prepended to sys.path. run_guard commands are children of adapt, not extra runs.',seal=str(Path(__file__).resolve()),diagnostic='After first failure, unlabelled comparison of one and multiple row reductions at the first 209 endpoints of each segment, see attempt02/prefix_diagnosis.json.'))
    stamp=dict(task='CH4-GUARD-01',at=now(),status='PASS',inputs_unchanged=len(initial['files']),attachment_files_identical=len(ann['files']),head=read(R/'git_before.json')['head'],index_start=initial['index'],index_end=idx,git_status_index_diffs_unchanged=True,
      normal_sha=sha(R/'normal_freeze.json'),scores_sha=sha(R/'scores_lock.json'),unittest=21,old_anchors=4,verified_point_scores=readback['point_scores'],events=readback['verified_event_rows'],
      online_per_path=sum(x['online_per_path'] for x in check['datasets'].values()),prefix_checks=sum(x['prefixes'] for x in check['datasets'].values()),
      lock_reversals=0,union_errors=0,first_attempts_retained=failed,correction='attempt02/checks.json',unchanged_scoring_and_tolerance=True,missing_required=[],report_links=len(links))
    dump('integrity.json',stamp)
    inventory={p.relative_to(R).as_posix():statfile(p) for p in sorted(R.rglob('*')) if p.is_file()}
    dump('delivery_files.json',dict(task='CH4-GUARD-01',status='COMPLETED',files=inventory,scope='All artifacts except this manifest, all outputs inherit RETROSPECTIVE_DIAGNOSTIC. Synthetic examples from the archive are not benchmark results.'))
    for k,v in read(R/'delivery_files.json')['files'].items():assert statfile(R/k)==v
    assert idx==gitcheck()
    print('PASS',len(inventory),'records',sha(R/'delivery_files.json'),stamp)
if __name__=='__main__':seal()
