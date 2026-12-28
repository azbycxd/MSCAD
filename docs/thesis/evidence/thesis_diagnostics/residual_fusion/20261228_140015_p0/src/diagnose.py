"""RETROSPECTIVE_DIAGNOSTIC. Independent post-gate analyses; failed nodes cannot feed descendants."""
from reproduce import *
from events import summarize_pairs
from collections import Counter

def p02(d):
    gate=jread(RUN/f'snapshots/05_reproduction_{d}.json')
    verified=gate['verified'];f_ok=gate['status']=='COMPLETED' and F in verified
    require({'RAW_REC','RAW_S3'}<=set(verified),'individual branches require successful gates')
    nrm,key,y,v,ar,ad=values(d);ev=spans(d);a=Audit(d,'P0-2')
    ds=DATA[d];tau=nrm['thresholds']['HISTORICAL'][F]
    v['CAL_REC']=evidence(ar,v['RAW_REC'])[1];v['CAL_S3']=evidence(ad,v['RAW_S3'])[1]
    choices=['RAW_REC','CAL_REC','RAW_S3','CAL_S3']
    cov=[];decs=[];points=[];pairs=[]
    if f_ok:
        v[F]=np.maximum(v['CAL_REC'],v['CAL_S3'])
        for k in choices+[F]:require(meta(v[k])==gate['hashes'][k],'post-gate score changed '+k)
        choices.append(F)
        rr,ss,ff=union(v['CAL_REC'],v['CAL_S3'],tau)
        a.record('OR_identity','pointwise',len(y),int((ff==(rr|ss)).sum()))
        for info,_,_,sl in ev:
            n=info['valid_count'];id=info['event_id']
            rc=verified['RAW_REC']['counts'][id]
            left,right=rr[sl],ss[sl]
            ro=int((left&~right).sum());so=int((right&~left).sum());both=int((left&right).sum());neither=int((~left&~right).sum())
            total=ro+so+both
            require(total+neither==n and total==verified[F]['counts'][id]==int(ff[sl].sum()),'event OR '+id)
            line=dict(**info,source='VERIFIED_REPLAY',threshold=tau,required_alarms=(n+9)//10,historical_rec=rc,historical_rec_rate=rc/n,rec_only=ro,s3_only=so,both=both,neither=neither,
                shared_rec=ro+both,shared_s3=so+both,union=total,shared_rec_rate=(ro+both)/n,shared_s3_rate=(so+both)/n,union_rate=total/n,
                hist_rec_to_shared_rec=(ro+both-rc)/n,shared_rec_to_union=so/n,
                rec_hit=hit(ro+both,n),s3_hit=hit(so+both,n),union_hit=hit(total,n),rec_to_fusion=classify(hit(rc,n),hit(total,n)))
            cov.append(line)
        a.record('all_event_conservation','OR and 3B',len(ev),len(cov))
        ties=summarize(ds,y,v['RAW_REC'],v['RAW_S3'],ar,ad,tau)
    else:
        a.record('fusion_dependants_stopped','05_reproduction',None,None,mode='NOT_AVAILABLE',reason='STOP_AFTER_FAILED_GATE. No fusion statistics or contribution claims.')
        ties=summarize_branch(ds,y,v['RAW_REC'],ar,'REC')+summarize_branch(ds,y,v['RAW_S3'],ad,'S3')
    results=[x['row'] for x in verified.values()]
    rank={x['score']:x for x in results}
    for mode,names in [('OWN_B_Q99',choices),('SHARED_FUSION_TAU',['CAL_REC','CAL_S3',F] if f_ok else [])]:
        for k in names:
            row,counts=record(d,k,v[k],y,mode,nrm,ev)
            if k in rank:require(all(rank[k][m]==row[m] for m in ['auroc','aupr']),'threshold must not change ranking')
            if k==F:require(all(row[m]==rank[k][m] for m in SIX+CM+['threshold','event_hits']),'3B q99 reconciliation')
            rank[k]=row;results.append(row)
            for info,_,_,_ in ev:
                num=counts[info['event_id']];n=info['valid_count']
                points.append(dict(**info,mode=mode,score=k,alarms=num,rate=num/n,hit=hit(num,n)))
    for branch in ['REC','S3']:
        raw='RAW_'+branch;cal='CAL_'+branch
        tr=next(x for x in ties if x['score']==cal and x['group']=='ALL')
        for m in ['aupr','auroc']:
            x=rank[raw][m];z=rank[cal][m]
            if tr['order_preserved']:require(x==z,'ranking equality')
            r=decomp(x,z,rank[F][m]) if f_ok else dict(raw=x,calibrated=z,calibration_change=z-x,fused=None,merge_change=None,total_change=None,closure_error=None)
            decs.append(dict(dataset=ds,stage='P0-2',path=branch,metric=m,status='COMPLETED' if f_ok else 'PARTIAL',**r,historical_fusion_reference=float(history(d)['TAIL_FUSION'][m]),reason='' if f_ok else 'FAILED_FUSION_REPRODUCTION'))
        a.record('monotone_'+branch,'global exact ties',True,tr['monotone'])
    for x in results:x.update(status='COMPLETED',evidence='formal REC / v6 validated S3 / E1 A per score')
    if not f_ok:
        results.append(dict(dataset=ds,score=F,scheme='P0-2',threshold_mode='HISTORICAL',status='FAILED',reason='FAILED_FUSION_REPRODUCTION',**{'historical_'+k:v for k,v in history(d)['TAIL_FUSION'].items() if k not in ['method','dataset']}))
    doc=dict(dataset=ds,utc=now(),status='COMPLETED' if f_ok else 'FAILED',single_branches='COMPLETED',failure=gate['failure'],checks=a.checks,metrics=results,decomposition=decs,ties=ties,coverage=cov,operating_points=points)
    dump(f'snapshots/06_P02_{d}.json',doc)
    log(d,'P0-2',doc['status'],[(x['score'],x.get('aupr')) for x in results if x['threshold_mode']=='OWN_B_Q99'])
    log(d,'event change',[(x['event_id'],x['historical_rec'],x['rec_only'],x['s3_only'],x['both'],x['union']) for x in cov if x['rec_to_fusion'] in ['GAIN','LOSS'] or x['event_id']=='T2-E14'])
def main():
    log('diagnose.py','P0-2 only after source/event/Normal and reproduction records')
    for d in DATA:p02(d)
if __name__=='__main__':main()
