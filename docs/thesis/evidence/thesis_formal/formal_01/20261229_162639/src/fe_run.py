"""Run serially to minimize contention. Preserve each raw trial independently per unit."""
from fe_common import *
import subprocess
def lock(d,m,device):
    return mn/(key(d,m,device)+'_plan.json')
def run(d,m,device):
    corecheck()
    assert (d,m,device) in allpaths()
    stem=key(d,m,device)
    b=js(receipt(d,m))
    assert sha(Path(__file__).with_name('fe_pack.py'))==b['script']
    if unit(d,m,device).exists():
        stored=js(unit(d,m,device));validate_hashes(js(lock(d,m,device))['inputs'])
        assert stored['runner']==sha(S/'fe_worker.py') and stored['record_hash']==sha(R/stored['record'])
        print('verified unit, no rerun',stem,flush=True)
        return
    inp=codepins()
    inp.update(b['files']);inp.update(ha([R/'protocol.json',receipt(d,m)]))
    validate_hashes(inp)
    cmd=[sys.executable,'-B',rel(S/'fe_worker.py'),d,m,device]
    spec=dict(nature=TAG,run_id=ID,at=time0(),inputs=inp,device=device,method=m,dataset=d,raw_cmd=['python','-B',proj(S/'fe_worker.py'),d,m,device],
              idle='after imports and B feed before loading weights/runtime statistics',baseline='Windows process WorkingSetSize',peak='PeakWorkingSetSize over process, including loading and warmup',batch=1,rounds=ROUNDS,warmup=PRE,timed=N,
              sequence='B first segment reset local 0; process 0..66; warm 67..166; time 167..1166; raw to score and alarm incl update; no labels, error cache, disk or logging in timer',threads='Torch intra/inter and BLAS/OpenMP: 1',seed=1)
    if lock(d,m,device).exists():
        assert js(lock(d,m,device))['inputs']==inp
    else:dump(lock(d,m,device),spec)
    cmd[2]=str(S/'fe_worker.py')
    env=dict(os.environ,TEMP=str(R/'tmp'),TMP=str(R/'tmp'),TMPDIR=str(R/'tmp'),PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_CACHE_DISABLE='1')
    print('START',stem,time0(),flush=True)
    cp=subprocess.run(cmd,cwd=P,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log=R/'logs'/(stem+'_'+str(time.time_ns())+'.txt')
    with log.open('xb') as stream:stream.write(cp.stdout)
    print(cp.stdout.decode()[-1600:],flush=True)
    cp.check_returncode()
    validate_hashes(inp)
    a=js(unit(d,m,device))
    assert a['runner']==sha(S/'fe_worker.py') and a['record_hash']==sha(R/a['record'])
if __name__=='__main__':
    requested=sys.argv[1:]
    assert requested
    choices=[(d,m,k) for d,m,k in allpaths() if 'all' in requested or f'{d}:{m}' in requested or f'{d}:{m}:{k}' in requested or m in requested]
    assert choices
    errs=0
    import traceback
    for d,m,k in choices:
        try:run(d,m,k)
        except Exception:
            errs+=1
            t=traceback.format_exc()
            text(R/'logs'/('fe_orchestrator_'+str(time.time_ns())+'.txt'),t)
            print(t,flush=True)
    if errs:raise SystemExit(f'{errs} E6 failures (inspect logs)')
