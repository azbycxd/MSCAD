"""FORMAL-01 E6. Dedicated child per (dataset, method, device). No outcome or test inputs."""
import os,sys
for env in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[env]='1'
from fm import P,R,PK,H,TAG,ID,mn,tb,cache,js,load,sha,save,text,dump,tab,rows,rel,proj,ha,time0,fc
import numpy as np
from pathlib import Path
import json,time,hashlib
S=R/'src'
E=cache/'fe_runtime'
NO='NA'
N=1000; PRE=100; BURN=67; ROUNDS=5; TOTAL=BURN+PRE+N
RANK=['REC','LSTM-AE','USAD','GDN','DUAL','STAGE']
METHODS=RANK+['STAGE_ALARM']
DS=('hai','swat')
def engine(m):return 'REC' if m.startswith('STAGE') else m
def stage(m):return m.startswith('STAGE')
def hasridge(m):return m=='DUAL' or stage(m)
def inputfile(d):return E/(d+'_feed.npz')
def modelpath(d,m):return E/(d+'_'+m+'_inference.npz')
def receipt(d,m):return mn/f'fe_{d}_{m}_bundle.json'
def feedreceipt(d):return mn/f'fe_{d}_feed.json'
def key(d,m,device):return f'fe_{d}_{m}_{device}'
def unit(d,m,device):return mn/(key(d,m,device)+'.json')
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def corecheck():
    assert __debug__ and sys.dont_write_bytecode
    assert sha(R/'protocol.json')==js(mn/'formal_lock.json')['sha256']
    assert sha(H/'src'/'guard.py')==fc.GUARD_SHA
def savef(q,**args):
    assert q.parent.resolve().is_relative_to(R)
    with q.open('xb') as fp:np.savez(fp,**args)
def show(x):
    times=np.asarray(x,dtype=np.float64)*1e-6
    assert np.isfinite(times).all() and (times>0).all()
    return dict(mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95,method='linear')))
def allpaths():
    return [(d,m,device) for d in DS for m in METHODS for device in (['cpu'] if m=='DUAL' else ['cpu','cuda'])]
def validate_hashes(digests):
    for k,v in digests.items():
        f=P/k
        assert f.resolve().is_relative_to(P) and sha(f)==v,k
def codepins():
    return ha([S/'fm.py',S/'fe_common.py',S/'fe_worker.py',S/'fe_pack.py',S/'fe_run.py',PK/'formal_core.py',H/'src'/'guard.py'])
