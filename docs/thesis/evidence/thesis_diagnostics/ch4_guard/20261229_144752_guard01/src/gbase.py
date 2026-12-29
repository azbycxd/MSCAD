"""Read-only link to SHIFT and CONSTANT. Every new artifact uses exclusive creation."""
import sys, json, hashlib, datetime, time, subprocess, os, traceback, csv, platform
from pathlib import Path
import numpy as np
import sklearn
import guard as g, run_guard as run
R=Path(__file__).resolve().parents[1];S=R/'src';base=R.parents[3]
H=base/'outputs/thesis_diagnostics/ch4_shift/20261229_140000_shift01'
tag='RETROSPECTIVE_DIAGNOSTIC'
dslist=('hai','swat')
assert __debug__ and base==Path.cwd() and R.parent.name=='ch4_guard'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(4194304),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def now():return datetime.datetime.now().astimezone().isoformat()
def dump(name,x):
    with (R/name).open('x',encoding='utf8') as f:json.dump({**x,'nature':tag},f,ensure_ascii=False,allow_nan=False,indent=2,default=lambda z:z.tolist())
def tab(name,rr):
    assert rr
    with (R/name).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(['nature']+[k for row in rr for k in row])))
        out.writeheader()
        for row in rr:out.writerow({**row,'nature':tag})
def action(fn):
    rec=dict(start=now(),argv=[sys.executable,'-B',str(Path(sys.argv[0]).resolve()),*sys.argv[1:]],script=sha(Path(sys.argv[0])))
    path=f'logs/action_{time.time_ns()}.json'
    try:fn()
    except Exception:
        dump(path,dict(rec,error=traceback.format_exc(),end=now(),status='FAILED'));raise
    dump(path,dict(rec,end=now(),status='PASS'))
def invoke(ds,role):
    p=R/ds
    argv=[sys.executable,'-B',str(S/'run_guard.py'),role,ds]
    if role=='freeze':argv+=['--a',str(p/'A.npz'),'--b',str(p/'B.npz'),'--out',str(p/'states')]
    else:argv+=['--test',str(p/'T.npz'),'--states',str(p/'states'),'--out',str(p/'pred')]
    start=now()
    cp=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8')
    dump('logs/'+ds+'_'+role+'.json',dict(argv=argv,start=start,end=now(),code=cp.returncode,stdout=cp.stdout))
    print(cp.stdout,flush=True);cp.check_returncode()
def files(ps):return {p.relative_to(R).as_posix():sha(p) for p in sorted(ps)}
def verify(pins):
    for k,h0 in pins.items():assert sha(R/k)==h0,k
def npz(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
assert sha(H/'delivery_files.json')=='21a4b918e7c3e2a6c1a709663605d2e7d60a5fe704e0422e6d6b4ba4f296917f'
ann=read(R/'attachment.json')
for k,v in ann['files'].items():assert sha(S/k)==v
hm=read(H/'delivery_files.json')['files']
for k in ('src/bridge.py','src/build.py','src/evaluate_shift.py','src/review.py'):
    assert sha(H/k)==hm[k]['sha256']
sys.path.insert(1,str(H/'src'))
import bridge as h,build as hb,evaluate_shift as he
from bridge import ce,cn,eq,near,take,one,rows,arrsha,statfile,prior
assert H==h.R and Path(hb.__file__).parent==H/'src' and g.W==16 and list(g.ROWS)==['MAIN','LIVE','STAGE','REC']
def gitcheck():
    got=ce.git_before()
    assert got=={k:v for k,v in read(R/'git_before.json').items() if k!='nature'}
    return got['index']
def pin_inputs():
    assert sha(Path(os.environ['MSCAD_GUARD_ZIP']))==ann['sha256'] and sha(Path(os.environ['MSCAD_GUARD_MD']))==ann['files']['MSCAD_CH4_GUARD_01.md']
    res={};hist=read(H/'input_manifest.json')['files']
    for k,v in hm.items():
        if (k in ['src/bridge.py','src/build.py','src/evaluate_shift.py','src/review.py','integrity.json','protocol.json','normal_freeze.json','input_manifest.json','REPORT.md','decision.json','metrics.csv','events.csv','evaluation_checks.json']
            or k.startswith('package/') or k in [d+'/'+a+'.npz' for d in dslist for a in 'ABT']):
            p=H/k
            assert statfile(p)==v,k
            res[p.relative_to(base).as_posix()]=v
    res[(H/'delivery_files.json').relative_to(base).as_posix()]=statfile(H/'delivery_files.json')
    cinputs=read(h.C/'input_manifest.json')['files']
    cap=(ce.K/'cap_events.csv').relative_to(base).as_posix()
    for k,v in {**hist,cap:cinputs[cap]}.items():
        if 'residual_fusion/' in k or k.endswith('hai_metrics.csv'):continue
        f=base/k
        assert sha(f)==v['sha256'] and f.stat().st_size==v['bytes'],k
        res[k]=statfile(f)
    return res
def protocol():
    st=gitcheck()
    assert read(H/'integrity.json')['status']=='PASS' and read(h.C/'integrity.json')['status']=='PASS'
    assert read(h.C/'input_manifest.json')['old_3B']=='FAILED_FUSION_REPRODUCTION'
    unit=(R/'logs/unit.txt').read_text(encoding='utf8')
    assert 'Ran 21 tests' in unit and unit.strip().endswith('OK')
    pinned=pin_inputs()
    dump('inputs.json',dict(at=now(),files=pinned,archive=ann['sha256'],design_copy_identical=True,index=st,environment=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__)))
    rules=dict(task='CH4-GUARD-01',at=now(),primary='MAIN',rows=list(g.ROWS),diagnostic_masks=list(g.LOCKED),block=16,group_order='ascending',size=run.SIZE,
      reset='A B T independently; original segment/file, row, time gaps after PURGED64; no deletion warm-up; no label reset',
      inputs=sorted(pinned),pins=files([*S.glob('*.py'),S/'CODEX_TASK.md',R/'attachment.json',R/'inputs.json',R/'git_before.json',R/'logs/unit.txt']),
      score='A only mu, median centers, linear q99 upper and |D| edges. Per-row A tails (left insertion, +1) then strict B max q99 once. T changes state only after full blocks.',
      goals=dict(hai=['hits>45','stage_REC subset','TP>=5389','FP<=4203'],swat=['FP<40929','S3_constant subset','exact rational mean >= S3_constant']),
      locked='MAIN raw cuts. live subset main subset raw and rec_route union joint_route == main',
      pre_event='Immediately preceding continuous normal suffix in same segment. At most n endpoints. NA if empty.',
      risk='Longest contiguous normal run of main minus live at MAIN cuts. Attribute by sum of realized positive correction differences / stage size on newly exceeded routes, REC counted once per stage. No plant cause inferred.',
      controls='No new inferences or changes. Compare all events, second half from n//2, SWaT excluding 28 evaluation-only.',
      primary_metrics='AP via average_precision_score, AUROC continuous, point F1 and FPR, 10*alarms>=n for hit',
      thresholds=dict(historical_metric_atol=1e-12,formal_S3_atol=1e-9,flag_keys_counts_exact=True),old_3B='FAILED_FUSION_REPRODUCTION',unit_tests=21,
      exact_spec=(S/'CODEX_TASK.md').read_text(encoding='utf8'))
    dump('protocol.json',rules)
    dump('logs/protocol_lock.json',statfile(R/'protocol.json'))
    print('inputs',len(pinned),'protocol',sha(R/'protocol.json'),'git',st)
def ensure():
    assert sha(R/'protocol.json')==read(R/'logs/protocol_lock.json')['sha256']
    verify(read(R/'protocol.json')['pins'])
def frozen():
    ensure()
    assert sha(R/'normal_freeze.json')==read(R/'logs/normal_lock.json')['sha256']
    meta=read(R/'normal_freeze.json');verify(meta['files']);return meta
def scored():
    frozen()
    rec=read(R/'scores_lock.json')
    assert rec['normal']==sha(R/'normal_freeze.json') and rec['label_access']==False
    verify(rec['files']);return rec
if __name__=='__main__':action(protocol)
