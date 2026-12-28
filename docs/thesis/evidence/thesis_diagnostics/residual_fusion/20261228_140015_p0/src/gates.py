"""RETROSPECTIVE_DIAGNOSTIC. No new performance reporting until reproducibility gates."""
from reproduce import *
def main():
    log('gates.py','REC then S3 then 3B')
    for d in DATA:
        a=Audit(d,'REPRODUCTION')
        out=dict(dataset=DATA[d],status='FAILED',verified={},hashes={},failure=None)
        try:
            nrm,key,y,vals,ar,ad=values(d);ev=spans(d)
            for k in ['RAW_REC','RAW_S3',F]:
                if k==F:
                    out['archive_differences']=map_check(d,nrm,key,y,vals,ar,ad,a)
                    log(d,'diagnostic only',{n:v['count'] for n,v in out['archive_differences'].items()})
                x=vals[k];out['hashes'][k]=meta(x)
                row,counts=record(d,k,x,y,'HISTORICAL',nrm,ev,a)
                out['verified'][k]=dict(row=row,counts=counts)
                log(d,k,row['aupr'],row['event_hits'])
            er,ed=vals['CAL_REC'],vals['CAL_S3']
            highmask=np.zeros(len(y),bool)
            if d=='hai':
                highset={r['event_id'] for r in rows(O/'thesis_hai21_b1_real/high_collaboration_events_frozen.csv')}
                event3=index_by(rows(B/'hai_event_metrics.csv'),lambda r:(r['file'],r['event_id']))
                for info,_,_,sl in ev:
                    if info['event_id'] in highset:highmask[sl]=True
                    alarm=vals[F][sl]>nrm['thresholds']['HISTORICAL'][F]
                    row=event3[info['file'],info['event_id']]
                    for m,comp in [('rec',er[sl]>ed[sl]),('dual',er[sl]<ed[sl])]:
                        require(int(row['tail_alarm_'+m+'_dominant_count'])==int((comp&alarm).sum()),'3B HAI alarm dominance '+info['event_id'])
            for item in rows(B/'branch_dominance_test.csv'):
                if item['dataset']!=DATA[d]:continue
                mask={'NORMAL':y==0,'ATTACK':y==1,'HIGH':highmask}[item['scope']]
                counts=[int((mask&cond).sum()) for cond in (er>ed,er<ed,er==ed)]
                expected=[int(item[m]) for m in ['rec_dominant_count','dual_dominant_count','tie_count']]
                a.record('dominance_'+item['scope'],'3B.branch_dominance_test',expected,counts,difference=[c-e for c,e in zip(counts,expected)])
            out['hashes'].update({k:meta(vals[k]) for k in ['CAL_REC','CAL_S3']})
            out['status']='COMPLETED'
        except Exception as exc:
            out['failure']=str(exc);log(d,traceback.format_exc())
        dump(f'snapshots/05_reproduction_{d}.json',dict(**out,checks=a.checks,utc=now()))
        log(d,'reproduction',out['status'])
if __name__=='__main__':main()
