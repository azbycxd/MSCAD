from pathlib import Path
import sys,json,hashlib,zipfile,subprocess,os,csv,io,datetime,time
U=Path(__file__).resolve().parents[1]
# Publication layout. Resolve the unchanged prototype by its locked hash below.
base=U.parents[5] if U.parents[2].name=='evidence' else U.parents[3]
S=base/'scripts/thesis/07_local_fusion'
O=base/'outputs'
D=base/'outputs/thesis_diagnostics/ch4_local_fusion'
A=D/'00_verification'
F=O/'thesis_diagnostics/ch4_feasibility/20261229_000743_phase1'
Q=O/'thesis_diagnostics/residual_fusion/20261228_154541_p0r'
K=O/'thesis_diagnostics/ch4_reference/20261229_010137_ref01'
V=O/'thesis_validity/p1_residual_controls_v6'
Z=S/'original/MSCAD_local_fusion.zip'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fi:
        for a in iter(lambda:fi.read(2**22),b''): h.update(a)
    return h.hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(path,x):
    with path.open('x',encoding='utf-8') as h:json.dump(x,h,ensure_ascii=False,indent=2,allow_nan=False)
def git(*args):return subprocess.check_output(['git','--no-optional-locks',*args]).decode('utf-8').splitlines()
def git_before():
    return dict(branch=git('branch','--show-current')[0],head=git('rev-parse','HEAD')[0],index=sha(Path(git('rev-parse','--git-path','index')[0])),status=git('status','--short','--untracked-files=all'),diff=git('diff','--stat'),staged=git('diff','--cached','--stat'))

L=D/'20261229_022936_366922'
W=O/'thesis_ablation/innovation2'
NY=W/'d2_no_gate/swat/validation_scores.npz'
NG=W/'d3_gate_decomposition/swat/stage_D_scores.npz'
T25=O/'thesis_t25_swat2015_protocol/segment_manifest.json'

B=base/'MSCAD_CH4_CONSTANT_01_Codex.md'
tag='RETROSPECTIVE_DIAGNOSTIC'

import numpy as np
import traceback,importlib.util
from contextlib import redirect_stdout
C=U/'cache'
def req(ok,what):
    if not ok:raise ValueError(str(what))
def eq(x,y,name):req(np.array_equal(x,y),name)
def near(x,y,name,tol=1e-12):
    req(np.shape(x)==np.shape(y) and np.allclose(x,y,atol=tol,rtol=0),name)
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def arraycheck(x,meta,desc):
    req(meta['shape']==list(x.shape) and meta['dtype']==str(x.dtype) and meta['sha256']==arrsha(x),desc)
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def take(path,**conditions):return [r for r in rows(path) if all(r[k]==v for k,v in conditions.items())]
def one(rowset):req(len(rowset)==1,'not unique');return rowset[0]
def table(name,records):
    req(len(records)>0,name)
    fields=list(dict.fromkeys(['nature']+[k for r in records for k in r]))
    with (U/name).open('x',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader()
        for r in records:w.writerow(dict(r,nature=tag))
def npz(name,**kw):
    with (C/name).open('xb') as h:np.savez(h,**kw)
def log(*v):
    t=datetime.datetime.now().isoformat()+' '+' '.join(map(str,v))
    print(t,flush=True)
    with (U/'logs/run.log').open('a',encoding='utf8') as h:h.write(t+'\n')
def runner(fn):
    t=time.time()
    try:
        log(sys.argv);fn()
    except Exception:
        desc=traceback.format_exc();log(desc)
        save(U/'logs'/('error_'+str(time.time_ns())+'.json'),dict(nature=tag,argv=sys.argv,trace=desc))
        raise
    log('elapsed',round(time.time()-t,3))
def gitguard():
    a=git_before()
    req(a=={k:v for k,v in js(U/'git_before.json').items() if k!='nature'},'git status, branch or index changed')
    return a['index']
def statfile(p):return {'sha256':sha(p),'bytes':p.stat().st_size}
def proof():
    req(sha(U/'protocol.json')=='249a8beec2d4868fd6e5cb4774eb169f3f45f4e033f74855078f54022b360239','protocol')
    return js(U/'protocol.json')
rules=proof()
def verify_manifest(check=False):
    inp=js(U/'input_manifest.json')
    req(sha(U/'input_manifest.json')==js(U/'logs/inputs.json')['sha256'],'input manifest')
    if check:
        for f,v in inp['files'].items():
            p=base/f if f!=B.name else B
            req(sha(p)==v['sha256'] and p.stat().st_size==v['bytes'],str(p))
    gitguard()
    return len(inp['files'])
def load_previous():
    module=S/'mscad_fusion.py'
    req(sha(module)==rules['script'],'original prototype')
    spec=importlib.util.spec_from_file_location('prototype',module)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
P=load_previous()
def stable(d):return O/f'thesis_stability/{d}/rec/seed_1/test_raw_scores.npz'
def prior(d):return js(F/'normal_freeze.json')['datasets'][d]
def uni(d):return V/f'shared_predictions_{d}.npz'
def normpath(d):return F/f'cache/{d}_normal.npz'
def testpath(d):return F/f'cache/{d}_verified.npz'
def headers(path):
    with zipfile.ZipFile(path) as z:return [Path(k).stem for k in z.namelist()]
def loadrefs(d,targets):
    rr=take(V/f'normal_reference_{d}.csv',score='S3',main_frozen_target='True')
    eq([r['target'] for r in rr],targets,'reference order')
    req(all(r['s3_reference_source']=='FORMAL_GROUP_FORWARD' and float(r['scale'])==max(1.4826*float(r['mad']),1e-6) for r in rr),'S3 scales')
    return np.array([[float(r['median']),float(r['scale'])] for r in rr])
def calibrated(x,p):return np.maximum(0.,(x-p[:,0])/p[:,1])
def dmap(d):
    f=prior(d);mp=f['map'];cols=mp['columns'];targets=mp['targets'];g=np.array(f['groups']['R_real'])
    idx=P.idx_lookup(cols,targets)
    k=js(K/'normal_freeze.json')['datasets'][d]
    eq(cols,k['normal_columns'],'K columns');eq(targets,k['targets'],'K targets')
    eq(g,mp['groups'],'F groups');eq(g[idx],mp['tgroups'],'F target groups')
    eq((len(cols),len(idx),len(np.unique(g))),((79,54,4) if d=='hai' else (51,15,6)),'sizes')
    eq(np.unique(g),np.arange(1,mp['G']+1),'stage codes')
    if d=='swat':req('FIT601' in cols and 'FIT601' in targets,'FIT601 binding')
    req(f['file_hash']==k['sha256']==sha(normpath(d)),'F/K match')
    return cols,targets,idx,g
