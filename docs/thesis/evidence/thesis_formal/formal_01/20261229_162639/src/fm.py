"""Shared paths, exclusive writes, provenance. Run via python -B from thesis root."""
from pathlib import Path
import hashlib,json,sys,os,datetime,time,csv,traceback,subprocess,platform
import numpy as np
R=Path(__file__).resolve().parents[1];P=R.parents[3]; PK=P/'MSCAD_FORMAL_01'
assert P==Path.cwd() and R.parent.name=='formal_01' and sys.dont_write_bytecode and __debug__
sys.path.insert(0,str(PK))
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as s:
        for chunk in iter(lambda:s.read(4194304),b''):h.update(chunk)
    return h.hexdigest()
assert sha(PK/'formal_core.py')=='575ad532383b1458f7ae6af737a12d3bbefafc5ffc2578b5b82002c5309b6983'
import formal_core as fc
G=P/'outputs/thesis_diagnostics/ch4_guard/20261229_144752_guard01'
H=P/'outputs/thesis_diagnostics/ch4_stage_pair/20261229_151946'
V=P/'outputs/thesis_validity/p1_residual_controls_v6'
F=P/'outputs/thesis_diagnostics/ch4_feasibility/20261229_000743_phase1/receipts'
pub=P.parent/'mscad-github'
cache=R/'cache';sc=R/'scores';tb=R/'tables';mn=R/'manifests'
TAG='RETROSPECTIVE_FIXED_PROTOCOL'; ID=R.name
dslist=['hai','swat']
main=['LSTM-AE','USAD','GDN','REC','DUAL','STAGE']
dual=['S1','S2','DUAL','S2_SKILL','S3_SKILL','S3_ALL','S3_SHORT']
stage=[*fc.PRIMARY,fc.S2]
p0=list(dict.fromkeys(main+dual+stage))
rep=['REC','STAGE','STAGE_LIVE','STAGE_REC_ONLY','STAGE_S2']
contr=[('STAGE_LIVE','STAGE_STATIC')]+[('STAGE',v) for v in ['STAGE_STATIC','STAGE_LIVE','STAGE_REC_ONLY','STAGE_JOINT_ONLY','STAGE_S2']]
compare=[('DUAL','S1'),('DUAL','S2'),('S3_SKILL','S2_SKILL'),('DUAL','S3_SHORT'),('DUAL','S3_ALL'),('DUAL','S3_SKILL')]
def time0():return datetime.datetime.now().astimezone().isoformat()
def read(f):return Path(f).read_text(encoding='utf-8-sig')
def js(f):return json.loads(read(f))
def text(f,s):
    assert Path(f).resolve().is_relative_to(R)
    with Path(f).open('x',encoding='utf8',newline='\n') as fp:fp.write(s)
def dump(f,d):
    text(f,json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
def tab(f,rs):
    assert rs and Path(f).resolve().is_relative_to(R),str(f)
    with Path(f).open('x',encoding='utf-8-sig',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for a in rs for k in a)));w.writeheader();w.writerows(rs)
def rows(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def load(f,fields=None):
    with np.load(f,allow_pickle=False) as a:return {k:a[k] for k in (a.files if fields is None else fields)}
def save(f,**a):
    assert Path(f).resolve().is_relative_to(R)
    with Path(f).open('xb') as s:np.savez(s,**a)
def proj(f):return Path(f).relative_to(P).as_posix()
def rel(f):return Path(f).relative_to(R).as_posix()
def ha(xs):return {proj(x):sha(x) for x in sorted(set(xs))}
def git(*args):return subprocess.check_output(['git','--no-optional-locks',*args]).decode().splitlines()
def check_git():
    s=js(mn/'start.json')['git']
    now=dict(head=git('rev-parse','HEAD')[0],branch=git('branch','--show-current')[0],index=sha(Path(git('rev-parse','--git-path','index')[0])),status=git('status','--short','--untracked-files=all'),diff=git('diff','--stat'),staged=git('diff','--cached','--stat'))
    assert s==now
    return s['index']
def validate(pins):
    for k,v in pins.items():assert sha(P/k)==v,k
def execute(fn):
    t=time.time_ns()
    b=dict(start=time0(),cmd=['python','-B',proj(Path(sys.argv[0]).resolve()),*sys.argv[1:]],sha256=sha(sys.argv[0]))
    try:fn()
    except Exception:
        dump(R/'logs'/f'root_{t}.json',dict(b,status='ERROR',end=time0(),exception=traceback.format_exc()));raise
    dump(R/'logs'/f'root_{t}.json',dict(b,status='PASS',end=time0()))
def proto():
    assert sha(R/'protocol.json')==js(mn/'formal_lock.json')['sha256']
    return js(R/'protocol.json')
def init():
    start=js(mn/'start.json')
    for k,h in start['attachment'].items():assert sha(PK/k)==h
    check_git()
    assert sha(H/'delivery_files.json')=='dcfe7bc95ecfa061b2522a8a694d7604010cca009d94e20bb43e457382fab2c7'
    assert sha(G/'delivery_files.json')=='efeda8313e6719c123be28c58ea2962b094947cf5b1a0ea3f99b83b0da70bdb1'
    assert 'Ran 12 tests' in read(R/'logs/test_formal.txt') and read(R/'logs/test_formal.txt').strip().endswith('OK')
    arch=js(PK/'archive_hashes.json')
    assert git('-C',str(pub),'rev-parse','HEAD')==[arch['commit']]
    pins=[*PK.iterdir(),P/'AGENTS.md',Path(__file__),H/'delivery_files.json',G/'delivery_files.json',H/'src/guard.py',
        *(P/'dataset/hai/hai-21.03').glob('*.csv.gz'),*(P/'dataset/Swat_2015/Physical'/('SWaT_Dataset_'+k+'.xlsx') for k in ('Normal_v1','Attack_v0')),
        P/'outputs/thesis_t25_swat2015_protocol/canonical_attack_events.csv',P/'outputs/thesis_hai21_a0_audit/attack_events_50.csv']
    for d in dslist:pins.extend([F/f'{d}_binding.json',V/f'shared_predictions_{d}.npz'])
    for k in ['controlled_swat.csv','comut.csv','normal_stats.csv','donor_manifest_audit.json','comut_replay.json','controlled_consistency.json','artifact_validation.json','manifest.json','REPORT.md']:pins.append(V/k)
    s=P/'scripts/thesis'
    for glob in ['01_baseline/run_*unified.py','02_collaboration/*final_unified.py','02_collaboration/run_wadi_b1_external.py','02_collaboration/run_hai21_b1_real.py','03_ablation/run_innovation2_a1.py','00_audit/audit_hai21_a0.py','06_validity/*v6*.py']:pins.extend(s.glob(glob))
    pins.append(P/'configs/thesis/swat2015_midterm_seed1.yaml')
    raw=ha([k for k in pins if k.is_file()])
    matches=[]
    for k,h in raw.items():
        if k.startswith(('scripts/','configs/')):
            b=pub/k
            matches.append(dict(file=k,local=h,public_sha256=sha(b) if b.exists() else '',comparison='exact' if b.exists() and sha(b)==h else 'EOL' if b.exists() and read(P/k)==read(b) else 'check'))
    tab(mn/'source_compatibility.csv',matches)
    print('source differences',[r['file'] for r in matches if r['comparison']=='check'])
    rec=dict(task='FORMAL-01',run_id=ID,time=time0(),nature=TAG,history='H: retained archive verification only',independent='I: eligibility only; no new test read',old_3B='FAILED_FUSION_REPRODUCTION',
        source=arch['commit'],git_head=start['git']['head'],git_index=start['git']['index'],start_sha256=sha(mn/'start.json'),inputs=raw,
        task_text=read(PK/'MSCAD_FORMAL_01.md'),P0=p0,main=main,dual=dual,alias='DUAL=S3 full',stage=stage,E4_directions=contr,E2_E3_directions=compare,
        P1=dict(rows=rep,seeds=[1,42,43],block=[8,16,32],q=[.985,.99,.995],cartesian=False),
        key_fields=['seg','row','sec'],raw_splits={d:[fc.normal_split(n) for n in fc.N_ROWS[d]] for d in dslist},expected={d:fc.expected_counts(d) for d in dslist},
        natural=dict(DUAL=30,REC=63,STAGE=63,GDN=64),common=67,q=.99,strict=True,block=16,labels='open only after per-unit blind score sealing',program_hashes='each step records adapter hashes before scoring; initial attachment and historical dependencies anchored here')
    dump(R/'protocol.json',rec)
    dump(mn/'formal_lock.json',dict(sha256=sha(R/'protocol.json'),time=time0()))
    print(len(raw),rec['expected'])
if __name__=='__main__':execute(init)
