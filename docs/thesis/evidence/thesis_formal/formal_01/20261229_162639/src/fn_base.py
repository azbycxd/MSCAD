"""Common provenance, endpoint and freeze guards for FORMAL-01 neural scorers."""
from fn_models import *
import json,datetime,hashlib,csv,os,traceback,time
P=ROOT;C=R/'cache';L=R/'logs';M=R/'manifests';TAB=R/'tables';O=P/'outputs'
FEAS=O/'thesis_diagnostics/ch4_feasibility/20261229_000743_phase1'
GUARD=O/'thesis_diagnostics/ch4_guard/20261229_144752_guard01'
E2=O/'thesis_evaluation/literature_compatible'
TAG='RETROSPECTIVE_FIXED_PROTOCOL'
assert __debug__ and P==Path.cwd() and sys.dont_write_bytecode
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def bind(p,h):
    got=sha(p);assert got==h,(p,got,h)
    return p
def put(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(dict(v,nature=TAG),f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())
def npz(p,**a):
    tmp=R/'tmp'/('fn_'+str(time.time_ns())+'.npz')
    with tmp.open('xb') as f:np.savez(f,**a)
    with np.load(tmp,allow_pickle=False) as q:
        for k,v in a.items():assert np.array_equal(q[k],v),k
    assert not p.exists()
    tmp.rename(p)
def arrays(p,keys=None):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (keys if keys is not None else f.files)}
def table(name,rows):
    assert rows
    q=R/'tmp'/('fn_'+str(time.time_ns())+'.csv')
    with q.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(['nature']+[k for row in rows for k in row])))
        writer.writeheader()
        for row in rows:writer.writerow(dict(row,nature=TAG))
    assert name in ['fn_thresholds.csv','fn_assets.csv']
    q.replace(TAB/name)
def record(fn):
    start=now();path=L/f'fn_{time.time_ns()}.json'
    entry=dict(start=start,program=sha(Path(sys.argv[0])),argv=sys.argv)
    try:fn()
    except Exception:
        put(path,dict(entry,end=now(),traceback=traceback.format_exc(),status='FAIL'));raise
    put(path,dict(entry,end=now(),status='PASS'))
def rel(p):return p.relative_to(P).as_posix()
def hashes(paths):return {rel(p):sha(p) for p in paths}
def eq(a,b,k):assert np.array_equal(a,b),k
def checkfiles(man):
    for path,v in man.items():bind(P/path,v)
def slug(d,m,s=1):return f'fn_{d}_{m}_{s}'
def split(x):
    k=np.flatnonzero(np.r_[True,np.diff(x['seg'])!=0,True])
    assert np.array_equal(x['seg'][k[:-1]],np.arange(1,len(k)))
    for i,j in zip(k[:-1],k[1:]):
        assert (np.diff(x['row'][i:j])==1).all() and (np.diff(x['sec'][i:j])==1).all()
    return list(zip(k[:-1],k[1:]))
def raw(d,role,want_x=False):
    b=js(M/f'fd_{d}_binding.json')['raw'][role]
    fn=bind(C/f'{d}_{role}_raw.npz',b)
    keys=['row','seg','sec','names']+(['x'] if want_x else [])
    z=arrays(fn,keys);parts=split(z)
    loc=np.concatenate([np.arange(j-i) for i,j in parts])
    assert len(z['names'])=={'hai':79,'swat':51}[d]
    if want_x:assert np.isfinite(z['x']).all()
    return z,loc
def pointkeys(z,ix):return {k:z[k][ix] for k in ['seg','row','sec']}
def scalednorm(d,m,s=1):
    if m=='REC':
        return O/'thesis_midterm_s1/a0_rec_baseline/scaler.npz' if d=='swat' else weights_path(d,m,s).parent/'scaler.npz'
    return E2/'recovery/reconstructed_artifacts'/d/METHODS[m]/'reconstructed_scaler.npz'
def sourcehash(d):
    inputs=js(M/f'fd_{d}_source.json')['inputs']
    if d=='swat':return inputs['dataset/Swat_2015/Physical/SWaT_Dataset_Normal_v1.xlsx']
    h=hashlib.sha256()
    for k in range(1,4):
        v=f'dataset/hai/hai-21.03/train{k}.csv.gz'
        h.update(v.encode());h.update(bytes.fromhex(inputs[v]))
    return h.hexdigest()
def scaler(d,m,s):
    q=scalednorm(d,m,s)
    if m=='USAD':return arrays(q,['scale','min'])
    k='scale' if m=='REC' and d=='hai' else 'effective_scale'
    z=arrays(q,['mean',k]);return dict(mean=z['mean'].reshape(-1),scale=z[k].reshape(-1))
def summarize():
    done=[js(f) for f in sorted(M.glob('fn_norm_*.json'))]
    if done:table('fn_thresholds.csv',[q['threshold'] for q in done])
def freeze(d,m,s,score,keys,params,inputs,policy):
    tag=slug(d,m,s)
    assert len(score)=={'swat':49433,'hai':91962}[d] and score.ndim==1 and np.isfinite(score).all()
    tau=float(np.quantile(score,.99,method='linear'));mx=float(score.max())
    row=dict(dataset=d,method=m,seed=s,tau=tau,n_b=len(score),b_gt=int((score>tau).sum()),b_eq=int((score==tau).sum()),b_rate=float((score>tau).mean()),b_max=mx,b_max_count=int((score==mx).sum()),saturated=tau>=mx)
    b=C/(tag+'_B.npz');q=C/(tag+'.npz')
    npz(b,score=score,**keys);npz(q,tau=tau,**params)
    files=hashes([q,b])
    if m=='REC':files.update(hashes([C/f'{d}_{split0}_rec_{s}.npz' for split0 in ('A','B')]))
    receipt=dict(at=now(),threshold=row,files=files,normal_inputs=inputs,pipeline=policy,no_test=True,training=False)
    put(M/('fn_norm_'+tag[3:]+'.json'),receipt)
    summarize()
    print('FROZEN',d,m,s,row,flush=True)
def frozen(d,m,s):
    receipt=js(M/('fn_norm_'+slug(d,m,s)[3:]+'.json'))
    checkfiles(receipt['files']);checkfiles(receipt['normal_inputs'])
    return arrays(C/(slug(d,m,s)+'.npz'))
def saveT(d,m,s,score,keys,params,inputs,policy):
    tag=slug(d,m,s);dst=R/'scores'/f'{d}_{m}_{s}.npz'
    assert len(score)=={'swat':449785,'hai':358468}[d] and score.ndim==1 and np.isfinite(score).all()
    npz(dst,score=score,flag=score>params['tau'],**keys,tau=params['tau'])
    out=[dst]
    if m=='REC':out.append(C/f'{d}_T_rec_{s}.npz')
    hr=M/('fn_norm_'+tag[3:]+'.json')
    put(M/('fn_blind_'+tag[3:]+'.json'),dict(at=now(),normal_sha256=sha(hr),files=hashes(out),test_inputs=inputs,pipeline=policy,labels_read=False))
    print('SAVED',d,m,s,len(score),flush=True)
def baseinputs(d,m,s):
    assert js(R/'protocol.json')['nature']==TAG
    return [R/'protocol.json',R/'src/fn_models.py',R/'src/fn_base.py',Path(sys.argv[0]),M/f'fd_{d}_binding.json',M/f'fd_{d}_source.json',weights_path(d,m,s),scalednorm(d,m,s)]+[C/f'{d}_{role}_raw.npz' for role in ['train','A','B']]
