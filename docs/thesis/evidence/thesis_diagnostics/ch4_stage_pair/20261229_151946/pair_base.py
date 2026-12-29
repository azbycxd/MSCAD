"""CH4-STAGE-PAIR. All outputs exclusive. Run at thesis root with -B."""
from pathlib import Path
import sys,os,json,hashlib,datetime,subprocess,traceback,csv,platform
import numpy as np
R=Path(__file__).resolve().parent
P=R.parents[3];S=R/'src'
G=P/'outputs/thesis_diagnostics/ch4_guard/20261229_144752_guard01'
H=P/'outputs/thesis_diagnostics/ch4_shift/20261229_140000_shift01'
assert __debug__ and P==Path.cwd() and R.parent.name=='ch4_stage_pair' and sys.dont_write_bytecode
TAG='RETROSPECTIVE_DIAGNOSTIC'; DS=('hai','swat')
ST='STAGE'; LIVE='STAGE_LIVE'; REC='STAGE_REC_ONLY'; METHODS=(ST,LIVE,REC)
sys.path.insert(0,str(S))
import stage_pair as p
assert Path(p.g.__file__).parent==S and Path(p.r.__file__).parent==S
def now():return datetime.datetime.now().astimezone().isoformat()
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def filemeta(path):return dict(sha256=sha(path),bytes=path.stat().st_size)
def git(*args):return subprocess.check_output(['git','--no-optional-locks',*args])
def snapshot():
    return dict(head=git('rev-parse','HEAD').decode().strip(),branch=git('branch','--show-current').decode().strip(),index=sha(Path(os.fsdecode(git('rev-parse','--git-path','index').strip()))),status=digest(git('status','--short','--untracked-files=all')),staged=digest(git('diff','--cached','--stat')),diff=digest(git('diff','--stat')))
def read(path):return path.read_text(encoding='utf-8-sig')
def js(path):return json.loads(read(path))
def save(name,record):
    with (R/name).open('x',encoding='utf8') as f:json.dump(dict(record,nature=TAG),f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())
def tab(name,rows):
    assert rows
    with (R/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(['nature']+[k for a in rows for k in a])))
        w.writeheader()
        for a in rows:w.writerow(dict(a,nature=TAG))
def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def one(rows,**where):
    a=[r for r in rows if all(r[k]==v for k,v in where.items())]
    assert len(a)==1,where
    return a[0]
def rel(q):return q.relative_to(R).as_posix()
def project(q):return q.relative_to(P).as_posix()
def check_git():
    a=snapshot()
    assert a==js(R/'intake.json')['git']
    return a
def verify(path,meta):
    assert path.is_file() and filemeta(path)==meta,str(path)
def verify_map(m):
    for k,x in m.items():verify(P/k,x)
def verify_local(m):
    for k,x in m.items():verify(R/k,x)
def local(paths):return {rel(x):filemeta(x) for x in sorted(paths)}
def protocol():
    a=js(R/'intake.json');d=G/'delivery_files.json'
    assert sha(d)=='efeda8313e6719c123be28c58ea2962b094947cf5b1a0ea3f99b83b0da70bdb1'
    old=js(d);assert old['status']=='COMPLETED'
    for k,h in a['files'].items():assert sha(S/k)==h
    for k in ['guard.py','run_guard.py']:assert sha(S/k)==sha(G/'src'/k)
    req='protocol.json inputs.json integrity.json attachment.json normal_freeze.json scores_lock.json test_binding.json metrics.csv events.csv swat_no28.csv decision.json evaluation.json attempt02/checks.json attempt02/evaluate_guard.py attempt02/verify_guard_v2.py src/gbase.py src/adapt.py'.split()
    req+=['src/'+name for name in js(G/'attachment.json')['files']]
    fixed={project(G/k):old['files'][k] for k in sorted(set(req))}
    fixed[project(d)]=filemeta(d)
    verify_map(fixed)
    orig=js(G/'protocol.json');norm=js(G/'normal_freeze.json');pred=js(G/'scores_lock.json')
    assert orig['old_3B']=='FAILED_FUSION_REPRODUCTION' and orig['primary']=='MAIN'
    assert js(G/'integrity.json')['status']=='PASS' and not norm['label_access'] and not pred['label_access']
    assert pred['normal']==sha(G/'normal_freeze.json') and orig['size']=={d:list(p.r.SIZE[d]) for d in DS}
    assert orig['block']==p.g.W==16 and a['git']==check_git()
    assert js(G/'decision.json')['recommend_formal_candidate']==False
    files={}
    for ds in DS:
        per={}
        for k in 'A.npz B.npz states/state.npz T.npz pred/keys.npz pred/STAGE.npz pred/MAIN.npz'.split():
            name=ds+'/'+k
            v=old['files'][name]
            assert v['sha256']=={**norm['files'],**pred['files']}[name]
            path=G/name
            assert path.stat().st_size==v['bytes']
            if k in ['A.npz','B.npz','states/state.npz']:verify(path,v)
            per[k]=dict(path=project(path),**v)
        files[ds]=per
    dep=js(G/'inputs.json')['files']
    # Only sources used by historical evaluation and its frozen archive guards.
    deps={k:v for k,v in dep.items() if ('ch4_shift/' in k and ('/src/' in k or '/package/' in k or k.endswith(('events.csv','metrics.csv','protocol.json','evaluation_checks.json','delivery_files.json')))) or
         ('ch4_constant/' in k and ('/src/' in k or k.endswith(('git_before.json','delivery_files.json','lock.json','inputs.json','_scores.json','_scores.npz','_normal.npz','normal_freeze.json','protocol.json','input_manifest.json')))) or
         k.endswith(('AGENTS.md','_binding.json','_verified.npz','stage_D_scores.npz','test_raw_scores.npz','shared_predictions_hai.npz','shared_predictions_swat.npz')) or ('ch4_feasibility/' in k and k.endswith('normal_freeze.json'))}
    for k,v in deps.items():assert (P/k).stat().st_size==v['bytes'],k
    assert project(H/'events.csv') in deps and project(H/'metrics.csv') in deps
    assert a['git']['index']==js(G/'integrity.json')['index_end']
    save('protocol.json',dict(task='CH4-STAGE-PAIR',time=now(),git=a['git'],intake_sha=sha(R/'intake.json'),
        Python=platform.python_version(),numpy=np.__version__,spec=read(S/'CODEX_TASK.md'),package=a['files'],
        guard_scripts_identical=True,entry=local([R/'pair_base.py',R/'run_pair.py']),original=project(G),source_files=fixed,
        evaluation_dependencies=deps,datasets=files,hash_policy='T, alarms and evaluation data pinned from sealed digests; verify T bytes only after both freezes, labels only after blind scores',
        parent_rules={k:orig[k] for k in ['primary','size','reset','score','goals','primary_metrics','old_3B']},
        retained_decision='GUARD MAIN HAI pass / SWaT fail. No candidate selection.',
        reference=ST,only_new_rows=[LIVE,REC],normal='exact original mu, ps, STAGE reference, cuts and tau. A tails left +1; own B linear q99 strict >. W=16, past full blocks only. No cross-gap propagation.',
        replay='fit once per dataset, record hashes before T, evaluate_blind once. All np.array_equal checks mandatory. No tolerance changes.',
        metrics='Original GUARD events + rates/ranking; 10*k>=n. Equal event means via Fraction, second from floor(n/2); SWaT minus28 evaluation only.',
        contrasts='STAGE minus each control at own B. STAGE cuts: stage minus live, r, j. For newly hit events report same-length preceding continuous normal suffix and alarm spanning onset.',
        upper='OR only of original MAIN and STAGE at matching endpoints for SWaT 31 historical IDs and exact 36-event mean vs S3_constant. Diagnostic upper bound, not a strategy.',
        labels='only after blind archives sealed; no model calls, no tuning'))
    save('protocol_lock.json',dict(at=now(),sha256=sha(R/'protocol.json')))
    print('protocol',sha(R/'protocol.json'),'pinned',len(fixed),len(deps),flush=True)
def confirmed():
    assert sha(R/'protocol.json')==js(R/'protocol_lock.json')['sha256']
    cfg=js(R/'protocol.json')
    assert cfg['intake_sha']==sha(R/'intake.json')
    for k,v in cfg['package'].items():assert sha(S/k)==v
    verify_local(cfg['entry']);verify_map(cfg['source_files'])
    return cfg
def src(cfg,d,k):
    rec=cfg['datasets'][d][k]
    path=P/rec['path']
    verify(path,{x:rec[x] for x in ['sha256','bytes']})
    return path
def allcheck(cfg):
    verify_map(cfg['evaluation_dependencies'])
    for d in DS:
        for k in cfg['datasets'][d]:src(cfg,d,k)
    check_git()
def execute(fn):
    import time
    run=dict(start=now(),argv=[sys.executable,'-B',*sys.argv],program=sha(Path(sys.argv[0])))
    dest='logs/run_'+str(time.time_ns())+'.json'
    try: fn()
    except Exception:
        save(dest,dict(run,status='FAILED',finish=now(),exception=traceback.format_exc()));raise
    save(dest,dict(run,status='PASS',finish=now()))
