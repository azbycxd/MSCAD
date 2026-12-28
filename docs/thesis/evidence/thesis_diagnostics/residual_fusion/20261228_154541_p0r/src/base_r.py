"""P0-R isolated recovery. Only archived definitions and HAI Normal processing."""
from pathlib import Path
import sys,os,hashlib,json,csv,subprocess,traceback,time,ast
from datetime import datetime,timezone
from types import SimpleNamespace
import numpy as np
D=Path(__file__).resolve().parents[1]
P=D.parent/'20261228_140015_p0'
R=D.parents[3]; O=R/'outputs'; G=R.parent/'mscad-github'
V=O/'thesis_validity/p1_residual_controls_v6'
VA=R/'scripts/thesis/06_validity'; CO=R/'scripts/thesis/02_collaboration'
A=O/'thesis_ablation/innovation2/d2_no_gate/hai'
S=O/'thesis_stability/hai/rec/seed_1'
E=O/'thesis_efficiency_final'; H=O/'thesis_hai21_a0_audit'
U=O/'thesis_hai21_final_unified'; B=O/'thesis_innovation3b_tail_fusion_final'
T=R/'dataset/hai/hai-21.03'
TAG='RETROSPECTIVE_DIAGNOSTIC'
sys.path.insert(0,str(P/'src'))
def utc():return datetime.now(timezone.utc).isoformat()
def require(ok,msg):
    if not ok:raise ValueError(str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def meta(x):
    a=np.asarray(x)
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest())
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def cast(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x))
def save(name,**kw):
    s=json.dumps(dict(audit_label=TAG,utc=utc(),**kw),ensure_ascii=False,allow_nan=False,indent=2,default=cast)
    with (D/name).open('x',encoding='utf8') as f:f.write(s+'\n')
def csvout(name,items,fields=()):
    h=list(dict.fromkeys(['audit_label',*fields]+[k for r in items for k in r]))
    with (D/name).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=h);w.writeheader()
        for r in items:w.writerow({**r,'audit_label':TAG})
def log(*msg):
    line=utc()+' '+TAG+' '+' '.join(map(str,msg))
    print(line,flush=True)
    with (D/'run.log').open('a',encoding='utf8') as f:f.write(line+'\n')
def git(repo,*cmd):return subprocess.check_output(['git','--no-optional-locks','-C',str(repo),*cmd])
def ref(p):
    return git(G,'show','a4640a3ed09b02fcd36eb791cb4adcdddce25b1b:'+p.relative_to(R).as_posix())
def state():
    return dict(branch=git(R,'branch','--show-current').decode().strip(),head=git(R,'rev-parse','HEAD').decode().strip(),
        status=git(R,'status','--short','--untracked-files=all').decode().splitlines(),work=git(R,'diff','--stat').decode().splitlines(),index=git(R,'diff','--cached','--stat').decode().splitlines(),remote=git(R,'remote','-v').decode().splitlines())
def pinned(x,expect,what):
    got=meta(x);require(all(got[k]==expect[k] for k in got),(what,got,expect))
def finite(x):
    x=np.asarray(x);require(x.size and np.isfinite(x).all(),'empty or nonfinite');return x
def identical(x,y,what):
    x,y=np.asarray(x),np.asarray(y)
    require(meta(x)==meta(y),(what,meta(x),meta(y)))
def check_inputs():
    inputs=js(D/'input_manifest.json')
    require(inputs['status']=='COMPLETED','source precheck')
    changes=[p for p,v in inputs['files'].items() if not Path(p).is_file() or sha(p)!=v['sha256']]
    require(not changes,changes)
    return len(inputs['files'])
def formal_block(path,names,scope):
    tree=ast.parse(path.read_text(encoding='utf8'))
    nodes=[s for s in tree.body if isinstance(s,(ast.ClassDef,ast.FunctionDef)) and s.name in names]
    require(len(nodes)==len(names),'isolated official definitions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return SimpleNamespace(**{s.name:scope[s.name] for s in nodes})
def run(step,func):
    log('python -B src/'+Path(sys.argv[0]).name,step,'start')
    try:func()
    except Exception as ex:
        log(step,'FAILED',traceback.format_exc())
        save('snapshots/'+step+'_failure.json',status='FAILED',message=str(ex),traceback=traceback.format_exc())
        raise
    log(step,'complete')
OLD=D.parent/'20261228_153743_p0r'
PUB='b8be598c71d98f2032116d4500592f6b640f3eee'
BRIEF='d72f06e6705cf3b30242f3820e8f6245a236520888e04a7c587e80e2ee978429'
E2REF=O/'thesis_evaluation/literature_compatible/recovery/reconstructed_artifacts/hai/ours_dual/dual_reference_reconstructed.npz'
AUTH='HAI_NORMAL_REFIT'
def permitted(scope,dataset,split,action,coefficients_ready):
    if scope not in {'HAI_NORMAL_REPLAY','HAI_NORMAL_REFIT'} or dataset!='hai':return False
    if action=='predict':return split=='normal_validation' and coefficients_ready
    return scope=='HAI_NORMAL_REFIT' and split=='normal_train' and action=='refit' and not coefficients_ready
def check_share(path):
    import ctypes as c
    from ctypes import wintypes as w
    dll=c.WinDLL('kernel32',use_last_error=True)
    op=dll.CreateFileW
    op.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,w.LPVOID,w.DWORD,w.DWORD,w.HANDLE]
    op.restype=w.HANDLE
    h=op(str(path),0x80000000,1,None,3,0,None)
    require(h!=w.HANDLE(-1).value,('input writer or non-shareable',path,c.get_last_error()))
    close=dll.CloseHandle;close.argtypes=[w.HANDLE];require(close(h),'close input handle')
def authcheck():
    a=js(D/'authorization.json')
    require(a['scope']==AUTH and a['sha256']==BRIEF and sha(a['protocol'])==BRIEF,'auth or document')
    require(permitted(a['scope'],'hai','normal_validation','predict',True),'forbidden')
def gate_keys(actual,expected):
    for k in ('file_code','raw_index','timestamp','valid','is_A'):
        identical(actual[k],expected[k],k)
def reject_wrong_scale(item,score):
    require(item['score']==score and item['main_frozen_target']=='True' and item['scope']=='FULL_LEGAL_NORMAL_VALIDATION','wrong target reference or scale')
