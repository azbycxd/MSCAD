"""Local entry for read-only verification, or a separately authorized fresh run.
No arguments -> verify, never starts scoring implicitly. Use Python -B from project root.
"""
from fm import *
import shutil, re
def verify():
    for line in read(R/'SHA256SUMS.txt').splitlines():
        h,k=line.split('  ',1)
        assert (R/k).resolve().is_relative_to(R) and sha(R/k)==h,k
    print('FORMAL-01 file digests verified',R)
def commands():
    yield 'fm.py init'
    yield 'fh.py history'
    yield 'fh_controls.py controls'
    yield 'fd_data.py swat hai merge'
    yield 'fh.py keys'
    yield 'fd_fit.py swat hai merge'
    yield 'fd_score.py swat:normal hai:normal swat:test hai:test merge'
    yield 'fd_readback.py'
    for act in ['fn_rec.py {}','fn_baselines.py {} LSTM-AE','fn_baselines.py {} USAD','fn_gdn.py {} GDN','fs.py {} 1']:
        for d in ['swat','hai']:yield act.format(d)
    yield 'f_eval_v2.py P0'
    yield 'fe_test.py'
    for d in dslist:
        for k in ['REC','LSTM-AE','USAD','GDN','DUAL','STAGE','STAGE_ALARM']:yield f'fe_pack.py {d} {k}'
    yield 'fe_run.py all'
    yield 'fe_collect_v2.py'
    yield 'fe_note.py'
    yield 'fp.py unlock'
    yield 'fs.py prepare_iso'
    yield 'fp.py quant'
    yield 'fn_assets.py'
    for seed in [42,43]:
        for d in ['swat','hai']:yield f'fn_p1.py {d} {seed}'
    yield 'fn_accept.py'
    for w in [16,8,32]:
        for d in ['swat','hai']:yield f'fs.py {d} 1 {w}'
    for seed in [42,43]:
        for d in ['swat','hai']:yield f'fs.py {d} {seed}'
    yield 'f_eval_v2.py P1'
    yield 'fp.py collect'
    yield 'inventory.py'
    yield 'check_results.py'
    yield 'fig.py events'
    yield 'fig.py resource'
    yield 'fig.py pr'
    yield 'pr_steps.py'
def fresh():
    verify();validate(proto()['inputs'])
    assert re.fullmatch(r'[0-9]{8}_[0-9]{6}',sys.argv[2])
    out=R.parent/sys.argv[2]
    assert not out.exists() and out.resolve().parent==R.parent.resolve()
    out.mkdir()
    for k in ['src','manifests','cache','scores','tables','figures','logs','tests','tmp']:(out/k).mkdir()
    for f in (R/'src').glob('*.py'):
        if not f.stem.startswith('fguard_w'):shutil.copyfile(f,out/'src'/f.name)
    shutil.copyfile(R/'tests/test_delivery.py',out/'tests/test_delivery.py')
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',GIT_OPTIONAL_LOCKS='0',PYTHONPATH=str(P),MPLCONFIGDIR=str(out/'tmp/mpl'),TMP=str(out/'tmp'),TEMP=str(out/'tmp'),TMPDIR=str(out/'tmp'))
    gx=dict(head=git('rev-parse','HEAD')[0],branch=git('branch','--show-current')[0],index=sha(Path(git('rev-parse','--git-path','index')[0])),status=git('status','--short','--untracked-files=all'),diff=git('diff','--stat'),staged=git('diff','--cached','--stat'))
    st=dict(at=time0(),git=gx,prior=ID,attachment=js(mn/'start.json')['attachment'])
    with (out/'manifests/start.json').open('x',encoding='utf8') as f:json.dump(st,f,ensure_ascii=False,indent=2)
    def go(args,record=False):
        n='2' if Path(args[0]).name.startswith('fd_') else '1'
        env.update(OPENBLAS_NUM_THREADS=n,OMP_NUM_THREADS=n,MKL_NUM_THREADS=n)
        z=subprocess.run([sys.executable,'-B',*args],env=env,capture_output=record)
        if record:
            with (out/'logs'/(Path(args[0]).stem+'.txt')).open('xb') as f:f.write(z.stdout+z.stderr)
        z.check_returncode()
        assert not list((out/'logs').glob('fd_*error*'))
    for a in ['audit_history.py','test_formal.py']:go([str(PK/a),'.'],True)
    for line in commands():
        a,*tail=line.split();print(line,flush=True)
        go([str(out/'src'/a),*tail])
    go([str(out/'tests/test_delivery.py')])
    print('Numerical replay complete. Validate hashes, numerical values and timings before separate interpretation. Do not transplant old narrative.',out)
if __name__=='__main__':
    if len(sys.argv)==1:verify()
    elif len(sys.argv)==3 and sys.argv[1]=='--fresh':fresh()
    else:raise ValueError('No arguments for verification. --fresh YYYYMMDD_HHMMSS requires a new unused directory and separate authorization.')
