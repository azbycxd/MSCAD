"""RETROSPECTIVE_DIAGNOSTIC. No historical runner imports."""
from pathlib import Path
from datetime import datetime,timezone
import sys, os, json, hashlib, csv, subprocess, platform
import numpy as np
RUN=Path(__file__).resolve().parents[1]
ROOT=RUN.parents[3]
O=ROOT/'outputs'
V=O/'thesis_validity/p1_residual_controls_v6'
B=O/'thesis_innovation3b_tail_fusion_final'
AB=O/'thesis_ablation'
REF=ROOT.parent/'mscad-github'
TAG='RETROSPECTIVE_DIAGNOSTIC'
BASE='a4640a3ed09b02fcd36eb791cb4adcdddce25b1b'
DATA={'hai':'HAI21','swat':'SWaT'}
S={'hai':'hai21','swat':'swat'}
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def meta(x,role=''):
    a=np.asarray(x)
    return dict(role=role,shape=list(a.shape),dtype=str(a.dtype),sha256=ah(a))
def jread(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def default(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v))
def dump(name,v):
    data=json.dumps(dict(audit_label=TAG,**v),ensure_ascii=False,indent=2,allow_nan=False,default=default)
    with (RUN/name).open('x',encoding='utf8') as f:f.write(data+'\n')
def table(name,items,fields=()):
    keys=list(dict.fromkeys(['audit_label',*fields]+[k for it in items for k in it]))
    with (RUN/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for it in items:w.writerow(dict(it,audit_label=TAG))
def log(*msg):
    t=now()+' '+TAG+' '+' '.join(map(str,msg))
    with (RUN/'run.log').open('a',encoding='utf8') as f:f.write(t+'\n')
    print(t,flush=True)
def git(*cmd,repo=ROOT):
    return subprocess.check_output(['git','--no-optional-locks','-C',str(repo),*cmd]).decode('utf8').splitlines()
def require(ok,desc):
    if not ok:raise ValueError(desc)
def index_by(items,fn):
    res={}
    for x in items:
        k=fn(x);require(k not in res,'duplicate '+str(k));res[k]=x
    return res
def hit(count,n):
    require(n>0 and 0<=count<=n,'count range');return 10*count>=n
def classify(a,b):return ('BOTH_MISS','GAIN','LOSS','BOTH_HIT')[int(a)*2+int(b)]
def event_map(d):
    if d=='hai':
        records=rows(O/'thesis_hai21_a0_audit/attack_events_50.csv')
        return index_by(records,lambda x:(x['file'],x['event_id']))
    records=[r for r in rows(O/'thesis_t25_swat2015_protocol/canonical_attack_events.csv') if r['evaluable_physical_attack_interval']=='True']
    return index_by(records,lambda x:(str(int(float(x['event_id']))),x['canonical_start'],x['canonical_end']))
def unif(d):return O/f'thesis_{S[d]}_final_unified'
def stab(d,method='rec'):return O/f'thesis_stability/{d}/{method}/seed_1'
def alt(d,m):return O/f'thesis_evaluation/literature_compatible/raw_scores/{d}/ours_{m}/test_raw_scores.npz'
def a1(d):return AB/f'innovation2/d3_gate_decomposition/{d}'
def a2(d):return AB/f'innovation3/{S[d]}_fusion_scores.npz'
def eff(d):return O/f'thesis_efficiency_final/{S[d]}_tail_calibration.npz'
def history(d):
    return {r['method']:r for r in rows(B/'cross_dataset_metrics.csv') if r['dataset']==DATA[d]}
def versions():
    import sklearn, scipy, pandas, pyarrow, pytest
    return dict(python=sys.version,executable=sys.executable,platform=platform.platform(),**{m.__name__:m.__version__ for m in (np,sklearn,scipy,pandas,pyarrow,pytest)})
