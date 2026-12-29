"""Fixed seed and one-factor controls. Central settings point to P0."""
from fm import *
from fs import counter
from f_eval_v2 import needed
def unlock():
    cfg=proto()
    for d in dslist:
        validate(js(mn/f'P0_{d}_evaluated.json')['files'])
        assert js(mn/f'{d}_STAGE_1_pass.json')['A_B_T_compact_exact']
    assert len(rows(tb/'main.csv'))==12 and len(rows(tb/'P0_metrics.csv'))==34
    for k,n in [('efficiency.csv',22),('fe_alarm.csv',4),('fe_repetitions.csv',130)]:assert len(rows(tb/k))==n
    dump(mn/'P0_complete.json',dict(status='COMPLETED',at=time0(),P1=cfg['P1'],dependencies=ha([tb/f for f in ['main.csv','P0_metrics.csv','ch4_pairs.csv','ch3.csv','efficiency.csv','fe_alarm.csv','fe_repetitions.csv']]+[mn/'P0_blind.json',Path(__file__)])))
def quant():
    proto();validate(js(mn/'P0_complete.json')['dependencies'])
    for d in dslist:
        q=cache/f'{d}_STAGE_1_B.npz';keys=cache/f'{d}_B_keys.npz'
        b=load(q);a=load(keys);natural=a['local']>=63
        mask=a['local'][natural]>=67
        fc.same_keys(tuple(a[k][natural] for k in ['seg','row','sec']),tuple(b[k] for k in ['seg','row','sec']))
        y=b['score'][mask]
        assert len(y)==fc.expected_counts(d)['B_common']
        assert fc.q99(y)['tau']==float(needed(rows(tb/'P0_thresholds.csv'),dataset=d,method='STAGE')['tau'])
        th=[counter(d,'STAGE_Q'+str(int(round(level*1000))),1,y,level) for level in [.985,.995]]
        fn=mn/f'{d}_quantiles.json';lock=dict(at=time0(),files=ha([q,keys,Path(__file__),R/'protocol.json']),thresholds=th)
        if not fn.exists():dump(fn,lock)
        assert js(fn)['thresholds']==th
        validate(js(fn)['files'])
        path=sc/f'{d}_STAGE_1.npz';assert sha(path)==js(mn/'P0_blind.json')['files'][proj(path)]
        v=load(path);receipts={}
        for par in th:
            dest=sc/f"{d}_{par['method']}_1.npz"
            if not dest.exists():save(dest,**{k:v[k] for k in ['score','seg','row','sec']},tau=par['tau'],flag=v['score']>par['tau'])
            z=load(dest)
            assert all(np.array_equal(v[k],z[k]) for k in ['score','seg','row','sec']) and np.array_equal(z['flag'],z['score']>par['tau'])
            receipts[rel(dest)]=sha(dest)
        dump(mn/f'{d}_q_scores.json',dict(at=time0(),original=sha(path),thresholds=sha(fn),files=receipts))
def collect():
    for k in ['metrics','events','secondary_events','thresholds','swat_no28','seed_pairs']:
        tab(tb/(k+'.csv'),[x for phase in ('P0','P1') for x in rows(tb/(phase+'_'+k+'.csv'))])
    full=rows(tb/'metrics.csv');m28=rows(tb/'swat_no28.csv')
    seeds=[];summ=[];se=[];var=[]
    for d,mask,book in [('hai','ALL',full),('swat','ALL',full),('swat','NO28',m28)]:
        for m in rep:
            a=[needed(book,dataset=d,method=m,seed=s) for s in [1,42,43]]
            seeds.extend(a)
            for field in ['AP','F1','AUROC','TP','FP','FPR','recall','precision','hits','coverage','second_coverage']:
                vals=np.array([float(z[field]) for z in a])
                summ.append(dict(nature=TAG,run_id=ID,dataset=d,mask=mask,method=m,metric=field,mean=vals.mean(),sample_std=vals.std(ddof=1),minimum=vals.min(),maximum=vals.max(),span=np.ptp(vals)))
        for method in rep:
            if method=='STAGE':continue
            rn=[needed(rows(tb/'seed_pairs.csv'),dataset=d,mask=mask,seed=s,right=method) for s in [1,42,43]]
            for field in ['delta_AP','delta_F1','delta_TP','delta_FP','delta_hits','delta_coverage','delta_second_coverage']:
                vals=np.array([float(z[field]) for z in rn])
                se.append(dict(nature=TAG,run_id=ID,dataset=d,mask=mask,left='STAGE',right=method,metric=field,mean=vals.mean(),sample_std=vals.std(ddof=1),minimum=vals.min(),maximum=vals.max(),span=np.ptp(vals),positive=int((vals>0).sum()),negative=int((vals<0).sum()),zero=int((vals==0).sum())))
        base=needed(book,dataset=d,method='STAGE',seed=1)
        for name,w,q in [('STAGE',16,.99),('STAGE_W8',8,.99),('STAGE_W32',32,.99),('STAGE_Q985',16,.985),('STAGE_Q995',16,.995)]:
            x=needed(book,dataset=d,method=name,seed=1)
            if q!=.99:assert x['AP']==base['AP'] and x['AUROC']==base['AUROC']
            var.append(dict(x,W=w,q=q,reference=name=='STAGE',**{'delta_'+k:float(x[k])-float(base[k]) for k in ['TP','FP','AP','F1','hits','coverage','second_coverage']}))
    for k,r in [('seeds',seeds),('seed_stats',summ),('seed_delta_stats',se),('sensitivity',var)]:tab(tb/(k+'.csv'),r)
    print('seeds',len(seeds),'sensitivity',len(var))
if __name__=='__main__':execute(globals()[sys.argv[1]])
