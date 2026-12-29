"""Branch isolation and provenance. All mathematical operations delegated to the supplied functions."""
from pair_base import *
def synthetic():
    confirmed()
    env=dict(os.environ,TEMP=str(R/'tmp'),TMP=str(R/'tmp'),TMPDIR=str(R/'tmp'))
    cp=subprocess.run([sys.executable,'-B','test_pair.py'],cwd=S,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    with (R/'logs/synthetic.txt').open('xb') as f:f.write(cp.stdout)
    print(cp.stdout.decode(),flush=True)
    cp.check_returncode()
    assert cp.stdout.decode().splitlines()==['PASS hai 1583 1459 3510','PASS swat 1583 1459 3510']
def freeze():
    cfg=confirmed()
    test=R/'logs/synthetic.txt'
    assert read(test).splitlines()==['PASS hai 1583 1459 3510','PASS swat 1583 1459 3510']
    norm=js(G/'normal_freeze.json')['datasets'];record={}
    for d in DS:
        try:
            base=R/d; out=base/'normal'
            assert not base.exists()
            a,b,state=[src(cfg,d,k) for k in ['A.npz','B.npz','states/state.npz']]
            start=now()
            p.fit(d,a,b,state,out)
            q=out/'freeze.npz'
            info=filemeta(q)
            frozen=p.load(q);original=p.load(state)
            assert all(np.array_equal(frozen[k],original[k]) for k in frozen if k.startswith('STAGE_') and not k.startswith((LIVE,REC)))
            assert np.array_equal(norm[d]['mu'],frozen['mu'])
            methods={m:{k:frozen[m+'_'+k].item() for k in ('tau','b_gt','b_eq','n_b','saturated')} for m in METHODS}
            record[d]=dict(status='PASS',start=start,at=now(),freeze=info,exact='mu, c, upper, edge, STAGE ref/tau/cuts and B counts, mapping',methods=methods)
            print(d,record[d],flush=True)
        except Exception:
            record[d]=dict(status='FAILED',reason=traceback.format_exc())
            print(record[d],flush=True)
    save('normal_lock.json',dict(at=now(),test_sha=sha(test),protocol=sha(R/'protocol.json'),label_access=False,test_data_access=False,datasets=record))
def blind():
    cfg=confirmed();norm=js(R/'normal_lock.json')
    assert norm['protocol']==sha(R/'protocol.json') and not norm['label_access']
    record={}
    for d in DS:
        rec=norm['datasets'][d]
        if rec['status']!='PASS':
            record[d]=dict(status='BLOCKED');continue
        try:
            out=R/d/'pred';q=R/d/'normal/freeze.npz'
            assert not out.exists()
            verify(q,rec['freeze'])
            start=now()
            t,keys,prev=[src(cfg,d,k) for k in ['T.npz','pred/keys.npz','pred/STAGE.npz']]
            assert keys.parent==prev.parent
            p.evaluate_blind(d,t,prev.parent,q,out)
            verify(q,rec['freeze'])
            preds=local(out.glob('*.npz'))
            assert len(preds)==4
            record[d]=dict(status='PASS',start=start,at=now(),freeze=rec['freeze'],exact_reproduction=['endpoint keys','starts','map','STAGE routes','STAGE score','STAGE alarm','r|j=stage','live<=stage<=raw'],files=preds)
            print(d,'blind PASS',len(preds),flush=True)
        except Exception:
            record[d]=dict(status='FAILED',reason=traceback.format_exc())
            print(record[d],flush=True)
    save('scores_lock.json',dict(at=now(),normal=sha(R/'normal_lock.json'),label_access=False,datasets=record))
if __name__=='__main__':execute(dict(protocol=protocol,synthetic=synthetic,freeze=freeze,blind=blind)[sys.argv[1]])
