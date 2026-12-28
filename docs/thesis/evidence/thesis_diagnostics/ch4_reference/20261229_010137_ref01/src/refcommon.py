"""CH4-REF-01. File operations are confined to a new, isolated local run."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, time, os, sys, csv, json, subprocess, traceback, collections, platform, importlib.metadata, io
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]; R=D.parents[3]; O=R/'outputs'; C=D/'cache'
F=O/'thesis_diagnostics/ch4_feasibility/20261229_000743_phase1'
P=O/'thesis_diagnostics/residual_fusion/20261228_140015_p0'; Q=P.parent/'20261228_154541_p0r'
V=O/'thesis_validity/p1_residual_controls_v6'
TAG='RETROSPECTIVE_DIAGNOSTIC'
def req(cond,msg):
    if not cond:raise ValueError(str(msg))
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
def meta(a):return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=ah(a))
def pin(a,m,what):
    x=meta(a);req(all(v==m[k] for k,v in x.items()),(what,x,m))
def js(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def cast(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,Path):return str(v)
    if isinstance(v,datetime):return v.isoformat()
    raise TypeError(type(v))
def write(name,text,encoding='utf8'):
    p=(D/name).resolve();req(p.is_relative_to(D),'output')
    with p.open('x',encoding=encoding,newline='') as f:f.write(text)
def save(name,**obj):
    obj.update(audit_label=TAG,recorded_utc=utc())
    write(name,json.dumps(obj,ensure_ascii=False,indent=2,default=cast,allow_nan=False)+'\n')
def table(name,data):
    data=list(data);req(len(data),str(name))
    keys=list(dict.fromkeys(['audit_label']+[k for r in data for k in r]))
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=keys);w.writeheader()
    def cell(x):
        if isinstance(x,(dict,list,np.ndarray,tuple)):return json.dumps(x,ensure_ascii=False,default=cast,allow_nan=False)
        if isinstance(x,(float,np.floating)):req(np.isfinite(x),('nan',name))
        return x
    for r in data:w.writerow(dict({k:cell(v) for k,v in r.items()},audit_label=TAG))
    write(name,buf.getvalue(),encoding='utf-8-sig')
def log(*args):
    line=utc()+' '+TAG+' '+' '.join(map(str,args))
    print(line,flush=True)
    with (D/'run.log').open('a',encoding='utf8') as f:f.write(line+'\n')
def run(fn):
    t=time.perf_counter();log('python -B',' '.join(sys.argv))
    try:fn()
    except Exception:
        desc=traceback.format_exc();log(desc);save('logs/error_'+str(time.time_ns())+'.json',trace=desc,argv=sys.argv);raise
    log('seconds',round(time.perf_counter()-t,3))
def git(*args):return subprocess.check_output(['git','--no-optional-locks','-C',str(R),*args]).decode('utf8').splitlines()
def protect():
    p=js(D/'git_before.json')
    req(git('rev-parse','HEAD')==[p['head']] and git('branch','--show-current')==[p['branch']],'branch')
    req(git('status','--short','--untracked-files=all')==p['status'] and git('diff','--stat')==p['work'] and git('diff','--cached','--stat')==p['stage'],'working tree')
    req(sha(p['index_path'])==p['index_hash'].lower(),'index')
    req(sha(D/'protocol.json')==p['protocol_hash'].lower(),'protocol')
    return p['index_hash'].lower()
def predecessor(file,idx,ts,keep):
    return np.r_[False,keep[1:]&keep[:-1]&(file[1:]==file[:-1])&(np.diff(idx)==1)&(np.diff(ts)==1)]
def loadnp(p):
    with np.load(p,allow_pickle=False) as x:return {k:x[k] for k in x.files}
def freeze_np(name,**data):
    buf=io.BytesIO();np.savez(buf,**data)
    with (C/name).open('xb') as stream:stream.write(buf.getvalue())
def guard():
    req(js(D/'receipts/inputs.json')['digest']==sha(D/'input_manifest.json'),'manifest')
    protect()
def load_F(d):
    return js(F/'normal_freeze.json')['datasets'][d],js(F/f'receipts/{d}_binding.json')
def labels(d):
    frozen()
    gate=load_F(d)[1]
    with np.load(O/f'thesis_stability/{d}/rec/seed_1/test_raw_scores.npz',allow_pickle=False) as f:y=f['label'].astype('i1')
    pin(y,gate['keys']['raw_label'],d+' label')
    req(np.isin(y,[0,1]).all(),'labels')
    return y
def frozen():
    guard();f=js(D/'normal_freeze.json')
    req(sha(D/'normal_freeze.json')==js(D/'receipts/lock.json')['digest'],'normal lock')
    for k,v in f['artifacts'].items():req(sha(D/k)==v,k)
    return f
