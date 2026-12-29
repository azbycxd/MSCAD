"""Aggregate audited batch=1 B replay. The official point metrics are never recomputed here."""
from fe_common import *
import subprocess
def diagnostic(d,m,device,raw):
    if stage(m):
        q=cache/f'{d}_STAGE_1_B.npz';name='score'
    elif m=='DUAL':
        q=cache/f'fd_{d}_B_natural.npz';name='DUAL'
    else:
        q=cache/f'fn_{d}_{m}_1_B.npz';name='score'
    x=load(inputfile(d),['seg','row','sec'])
    inputs=load(q,['seg','row','sec',name])
    start=BURN+PRE
    i=np.searchsorted(inputs['row'][:TOTAL],x['row'][start])
    ix=slice(i,i+N)
    for k in ('seg','row','sec'):assert np.array_equal(x[k][start:],inputs[k][ix]),(d,m,k)
    ref=inputs[name][ix]
    compare=modelpath(d,'STAGE' if stage(m) else m)
    tau=float(load(compare,['tau'])['tau'])
    if 'score' in raw:
        s=raw['score'][0];ae=np.abs(s-ref)
        assert np.array_equal(raw['score']>tau,raw['alarm'])
        diff_count=int((s!=ref).sum());max_abs=float(ae.max());med_abs=float(np.median(ae))
    else:diff_count=max_abs=med_abs=NO
    info=dict(online_batch1_B_n=N,score_diff_count=diff_count,score_abs_max=max_abs,score_abs_median=med_abs,
              batch_B_alarms=int((ref>tau).sum()),online_B_alarms=int(raw['alarm'][0].sum()),B_alarm_diff_count=int(np.count_nonzero(raw['alarm'][0]!=(ref>tau))),
              B_common_keys_match=True)
    if m=='STAGE_ALARM':
        other=js(unit(d,'STAGE',device))
        full=load(R/other['record'],['alarm'])['alarm']
        assert np.array_equal(raw['alarm'],full)
        assert js(mn/f'{d}_STAGE_1_pass.json')['A_B_T_compact_exact']
        info['compact_B_online_matches_rank']=True
        info['compact_ABT_all_natural_exact_same_routes']=True
    return info
def aggregate():
    checks=[];rank=[];alarm=[];reps=[];hardware={};before={}
    assert js(mn/'fe_unit.json')['result']
    for d,m,k in allpaths():
        path=unit(d,m,k);v=js(path);res=v['measurements']
        rec=js(receipt(d,m));verify=js(mn/(key(d,m,k)+'_plan.json'))
        validate_hashes(verify['inputs'])
        for f in (path,receipt(d,m),mn/(key(d,m,k)+'_plan.json'),R/v['record']):before[proj(f)]=sha(f)
        assert v['exact_repeat'] and sha(R/v['record'])==v['record_hash']
        assert sha(modelpath(d,m))==v['payload']==rec['files'][proj(modelpath(d,m))]
        assert v['runner']==sha(S/'fe_worker.py')
        a=load(R/v['record'])
        dt=a['latency_ns']
        assert dt.shape==a['alarm'].shape==(ROUNDS,N)
        assert (m=='STAGE_ALARM')==('score' not in a)
        assert (dt>0).all() and all(np.array_equal(a['alarm'][0],b) for b in a['alarm'])
        for field,wanted in show(dt).items():assert res[field]==wanted
        if k=='cpu':assert res['gpu_allocated_bytes']==res['gpu_reserved_bytes']==NO
        else:assert res['gpu_reserved_bytes']>=res['gpu_allocated_bytes']>0
        assert res['peak_rss_bytes']>=res['idle_rss_bytes'] and res['rss_increment_bytes']==res['peak_rss_bytes']-res['idle_rss_bytes']
        assert res['inference_bytes']==modelpath(d,m).stat().st_size
        assert res['inference_bytes']>=sum(v['bytes'] for v in rec['totals'].values())
        if stage(m):
            assert (res['reference_bytes']==0)==(m=='STAGE_ALARM')
            expected=int(np.count_nonzero((np.arange(BURN+PRE,TOTAL)-63+1)%16==0))
            assert expected in {62,63}
            res['timed_block_updates']=expected
        else:res['timed_block_updates']=NO
        biases=sum(v['elements'] for k0,v in rec['contents'].items() if k0 in ('dual.self_b','dual.cross_b'))
        feed=js(feedreceipt(d));rows0=feed['timed_rows']
        res.update(ridge_intercepts=biases,ridge_slopes=res['ridge_coefficients']-biases,begin_row=rows0[0],end_row_inclusive=rows0[1],
                   threads=1,pid=v['pid'],bundle_sha256=v['payload'],precision='float64 ridge/score' if m=='DUAL' else ('float32 net + float64 ridge/score' if stage(m) else 'float32 net'),
                   clock='perf_counter_ns',start=v['start'],end=v['end'])
        diag=diagnostic(d,m,k,a)
        checks.append(dict(nature=TAG,run_id=ID,dataset=d,method=m,device=k,**diag))
        hardware[key(d,m,k)]=v['hardware']
        assert all(t['num_threads']==1 for t in v['hardware']['threadpools'])
        for j,r in enumerate(v['rounds']):
            assert r['round']==j+1
            for field,wanted in show(dt[j]).items():assert r[field]==wanted
            reps.append(dict(nature=TAG,run_id=ID,dataset=d,method=m,device=k,seed=1,pid=v['pid'],warmup=PRE,timed=N,**r))
        (alarm if m=='STAGE_ALARM' else rank).append(res)
    assert len(rank)==22 and len(alarm)==4 and len(reps)==130
    assert len({(v['pid'],v['start']) for v in rank+alarm})==26
    for d in DS:
        for m in METHODS:
            if m=='DUAL':continue
            pair=[r for r in rank+alarm if r['dataset']==d and r['method']==m]
            assert len(pair)==2 and len({r['bundle_sha256'] for r in pair})==1
    results={tb/'efficiency.csv':rank,tb/'fe_alarm.csv':alarm,tb/'fe_repetitions.csv':reps,tb/'fe_online_check.csv':checks}
    for f,items in results.items():
        if not f.is_file():tab(f,items)
        old=rows(f); cols=set(k for a in items for k in a)
        assert len(items)==len(old)
        for row,item in zip(old,items):assert row=={k:str(item.get(k,'')) for k in cols}, (f,item.get('method'))
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']).decode().strip()
    dump(mn/'fe_summary.json',dict(nature=TAG,status='COMPLETE',run_id=ID,at=time0(),inputs=before,program=sha(Path(__file__)),outputs=ha(list(results)),
        hardware=hardware,gpu=gpu,processes=26,rounds=len(reps),n_totals=ROUNDS*N*len(checks),synthetic=js(mn/'fe_unit.json'),max_batch_delta=max(q['score_abs_max'] for q in checks if q['score_abs_max']!=NO),
        B_batch1_vs_offline_alarm_differences=sum(q['B_alarm_diff_count'] for q in checks),B_differences_are_diagnostic=True,
        same_route_compact_check=ha([mn/f'{d}_STAGE_1_pass.json' for d in DS]),no_test_read=True))
    print('E6 DONE',len(checks),len(reps),gpu)
    for x in rank+alarm:print(x['dataset'],x['method'],x['device'],x['trainable_params'],x['inference_bytes'],x['mean_ms'],x['p95_ms'],x['peak_rss_bytes'])
    print('B batch1/offline mismatches',[(q['dataset'],q['method'],q['device'],q['B_alarm_diff_count']) for q in checks if q['B_alarm_diff_count']])
if __name__=='__main__':aggregate()
