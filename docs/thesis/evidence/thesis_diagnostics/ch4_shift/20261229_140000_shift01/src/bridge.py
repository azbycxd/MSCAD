"""Only SELECTED read-only utilities of the sealed CONSTANT run are used."""
import sys, hashlib, os, json, datetime, csv, time, traceback, platform, subprocess
from pathlib import Path
import numpy as np
import sklearn
R=Path(__file__).resolve().parents[1]
base=R.parents[3]
C=base/'outputs/thesis_diagnostics/ch4_constant/20261229_024653_constant01'
TAG='RETROSPECTIVE_DIAGNOSTIC'
assert __debug__ and base==Path.cwd() and R.parent.name=='ch4_shift'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def rd(p):return json.loads(p.read_text(encoding='utf-8-sig'))
assert sha(R/'protocol.json')=='40448bf81e1a1a7273185d5b5285582dfba9f2f5c56d9323e0b77eade76c5ed6'
pr=rd(R/'protocol.json')
assert pr['nature']==TAG and sha(C/'delivery_files.json')==pr['constant_delivery']
seal=rd(C/'delivery_files.json')['files']
for k in ['src/common.py','src/normal.py','src/kernel.py','src/score_v2.py','src/evaluate_v2.py','protocol.json','input_manifest.json','normal_freeze.json']:
    assert sha(C/k)==seal[k]['sha256'],k
for k,digest in pr['package_sha256'].items():assert sha(R/'package'/k)==digest,k
sys.path[:0]=[str(R/'package'),str(C/'src')]
import shift01 as alg,run_shift01 as app
import normal as cn, evaluate_v2 as ce
from common import eq,req,near,arrsha,statfile,rows,one,take
assert C==ce.U and ce.base==base and alg.BLOCK==64
dslist=['hai','swat']
S3=['S3_constant','S3_free','S3_own','S3_catchup','S3_joint']
static=['stage_REC','S3_constant']
def methods(d):return pr['common_rows']+(['S2_joint'] if d=='hai' else [])
assert methods('hai')==list(app.ROWS)
def now():return datetime.datetime.now().astimezone().isoformat()
def dump(p,x):
    with p.open('x',encoding='utf8') as f:
        json.dump(dict(nature=TAG,**{k:v for k,v in x.items() if k!='nature'}),f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())
def tab(n,records):
    assert records
    with (R/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(['nature']+[k for v in records for k in v])))
        w.writeheader()
        for row in records:w.writerow(dict(row,nature=TAG))
def invoke(fn):
    stamp=time.time_ns()
    lp=R/'logs'/('action_'+str(stamp)+'.json')
    v=dict(action=sys.argv[0].split(os.sep)[-1],args=sys.argv[1:],start=now())
    try:fn()
    except Exception:
        dump(lp,dict(v,end=now(),status='ERROR',trace=traceback.format_exc()))
        raise
    dump(lp,dict(v,end=now(),status='PASS'))
def gitcheck():
    before=rd(R/'git_before.json')
    assert ce.git_before()=={k:v for k,v in before.items() if k!='nature'}
    return before['index']
def prior(d):return rd(C/'normal_freeze.json')['datasets'][d]
def inputs():
    hist=rd(C/'input_manifest.json')['files']
    pins={C/'delivery_files.json':pr['constant_delivery']}
    for k,v in seal.items():
        if (k in ('git_before.json','REPORT.md','REPLAY.md','integrity.json','metrics.csv','events.csv','input_manifest.json','normal_freeze.json','protocol.json','logs/inputs.json','logs/lock.json','swat_B_ties.csv') or
            k in ['src/'+n+'.py' for n in ('common','kernel','normal','score_v2','evaluate_v2')] or
            k in [stem+'/'+d+'_'+s for d in dslist for stem,s in [('cache','scores.npz'),('cache','normal.npz'),('logs','scores.json'),('logs','eval.json')]]):
            pins[C/k]=v['sha256']
    use=[base/'AGENTS.md',ce.S/'mscad_fusion.py',ce.NY,ce.NG,ce.T25,ce.F/'normal_freeze.json',ce.K/'normal_freeze.json',ce.K/'cache/hai_masks.npz',ce.K/'cap_metrics.csv',ce.K/'hai_metrics.csv',ce.Q/'normal_freeze.json']
    use += [ce.Q/f'normal/train{i}_validation_predictions.npz' for i in (1,2,3)]
    for d in dslist:use.extend([ce.F/f'receipts/{d}_binding.json',ce.normpath(d),ce.testpath(d),ce.stable(d),ce.uni(d),ce.V/f'shared_source_{d}.json',ce.V/f'normal_reference_{d}.csv'])
    for p in use:pins[p]=hist[p.relative_to(base).as_posix()]['sha256']
    results={}
    for p,h in pins.items():
        rec=statfile(p)
        assert rec['sha256']==h,p
        results[p.relative_to(base).as_posix()]=rec
    return results
def localfiles(folders):
    return {p.relative_to(R).as_posix():sha(p) for name in folders for p in sorted((R/name).rglob('*')) if p.is_file()}
def sourcecheck():
    guard=gitcheck()
    assert rd(C/'integrity.json')['status']=='PASS'
    assert rd(C/'input_manifest.json')['old_3B']==pr['old_3B']
    assert sha(Path(os.environ['MSCAD_SHIFT_ZIP']))==pr['zip_sha256']
    for name,n in [('unittest.txt',21),('sizes.txt',3)]:
        t=(R/'logs'/name).read_text(encoding='utf-8-sig')
        assert ('Ran 21 tests' in t and t.strip().endswith('OK')) if n==21 else t.count(' OK')==3
    raw=inputs()
    data=dict(files=raw,utc=now(),git_index=guard,protocol=sha(R/'protocol.json'),environment=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),tests='21/21 + 3 size checks',prior_3B=pr['old_3B'])
    dump(R/'input_manifest.json',data)
    print('pinned',len(raw),data['environment'],guard)
def load_lock():
    lock=rd(R/'normal_freeze.json')
    assert sha(R/'normal_freeze.json')==rd(R/'logs/normal_lock.json')['sha256']
    for key,h in lock['pins'].items():assert sha(R/key)==h,key
    return lock
def runs(a):
    starts=np.flatnonzero(a['starts']);ends=np.r_[starts[1:],len(a['row'])]
    return list(zip(starts,ends))
def stats(a):
    segs=[]
    for l,r in runs(a):
        size=int(r-l)
        segs.append(dict(start=int(l),stop=int(r),segment=int(a['seg'][l]),first_row=int(a['row'][l]),last_row=int(a['row'][r-1]),t0=int(a['sec'][l]),t1=int(a['sec'][r-1]),points=size,blocks=size//64,remainder=size%64))
    return dict(n=len(a['row']),segments=segs,blocks=sum(x['blocks'] for x in segs),differences=sum(max(0,x['blocks']-1) for x in segs),keys_sha256=arrsha(np.column_stack([a[x] for x in ['seg','row','sec']])))
if __name__=='__main__':invoke(sourcecheck)
