"""RETROSPECTIVE_DIAGNOSTIC, only the previously blocked P0-1 HAI contrast."""
from hai_gate import *
from events import pair,summarize_pairs
from core import metric,classify
def check_replay(q,f,sha_freeze):
    require(q.get('status')=='COMPLETED' and q.get('freeze_sha256')==sha_freeze and f.get('status')=='COMPLETED','HALT_REPRODUCTION')
    require(q['exact_P0_S3_point_hash'] and q['shared_3b_alarm_identity'] and not any(x['status']=='FAILED' for x in q['checks']),'missing controls')
def main():
    f,g=frozen()
    h=js(D/'replay_check.json')
    check_replay(h,f,sha(D/'normal_freeze.json'))
    log('pre-comparison inputs',check_inputs())
    n,key,y,v,ar,a3=test_inputs()
    verifykey=h['common_mask']
    for k,x in key.items():pinned(x,verifykey[k],k)
    for k in ('RAW_S2','RAW_S3','RAW_REC'):pinned(v[k],h['verified'][k]['identity'],k)
    e_r=evidence(g['ECDF_R'],v['RAW_REC'])[1];pinned(e_r,h['er'],'shared E_R')
    taus={F2:f['tau_2'],F3:f['tau_3'],'RAW_REC':n['thresholds']['HISTORICAL']['RAW_REC']}
    alarms={};hashes={};m={}
    events=b.spans('hai')
    high={(x['file'],x['event_id']) for x in rows(O/'thesis_hai21_b1_real/high_collaboration_events_frozen.csv')}
    require(len(high)==19 and high.issubset({(i['file'],i['event_id']) for i,_,_,_ in events}),'HIGH19 binding')
    work=[];joint=[]
    for s,branch,ref in [(F3,'RAW_S3','ECDF_3'),(F2,'RAW_S2','ECDF_2'),('RAW_REC',None,None)]:
        x=v['RAW_REC']
        if branch:
            ed=evidence(g[ref],v[branch])[1]
            x=np.maximum(e_r,ed)
            a,b0,alarms[s]=union(e_r,ed,taus[s])
            hashes[s]=dict(shared_E_R=meta(e_r),branch_E=meta(ed),score=meta(x),alarm=meta(alarms[s]),B_keys=f['normal_hashes']['B_keys'],A_keys=f['normal_hashes']['A_keys'])
        else:alarms[s]=x>taus[s]
        if s!=F2:
            pinned(x,h['verified'][s]['identity'],s)
            pinned(alarms[s],h['verified'][s]['alarms'],'alarms '+s)
        scores=metric(y,x,taus[s])
        nums=[int(np.count_nonzero(alarms[s][sl])) for info,_,_,sl in events]
        hits=sum(hit(count,info['valid_count']) for count,(info,_,_,_) in zip(nums,events))
        highrates=[c/i['valid_count'] for c,(i,_,_,_) in zip(nums,events) if (i['file'],i['event_id']) in high]
        highhits=sum(hit(c,i['valid_count']) for c,(i,_,_,_) in zip(nums,events) if (i['file'],i['event_id']) in high)
        if branch:
            for info,_,_,sl in events:
                x1,x2=a[sl],b0[sl]
                only_r,only_s,both,neither=[int(np.count_nonzero(x)) for x in [x1&~x2,x2&~x1,x1&x2,~(x1|x2)]]
                num=only_r+only_s+both
                require(num+neither==info['valid_count'] and num==int(alarms[s][sl].sum()),'OR conservation')
                joint.append(dict(**info,score=s,threshold=taus[s],rec_only=only_r,collaboration_only=only_s,both=both,neither=neither,union=num,rate=num/info['valid_count'],hit=hit(num,info['valid_count']),high19=(info['file'],info['event_id']) in high))
            hashes[s]['exact_OR']=True
        if s!=F2:
            require(all(h['verified'][s]['values'][k]==w for k,w in scores.items()),'exact metric reproduction')
            require(hits==h['verified'][s]['values']['event_hits'],'count')
        m[s]=dict(dataset='HAI21',score=s,threshold_mode='OWN_PAIRED_B_Q99' if branch else 'HISTORICAL',threshold=taus[s],endpoint_count=len(y),**scores,event_hits=hits,event_total=len(events),high19_hits=highhits,high19_median=float(np.median(highrates)),high19_total=len(highrates),source_level='RECONSTRUCTED_NORMAL_V6' if s==F2 else 'ARCHIVED',status='COMPLETED')
        if s!=F2:require(highhits==h['verified'][s]['values']['high19_hits'] and m[s]['high19_median']==h['verified'][s]['values']['high19_median'],'HIGH19 reference')
        if branch:
            work.append(dict(**m[s],normal_B_count=len(g['B_keys']),normal_B_alarms=int((g['F2_B' if s==F2 else 'F3_B']>taus[s]).sum()),calibration_source='own paired Normal B maxima q99 linear',rule='>',common_E_R_sha256=meta(e_r)['sha256'],A_keys_sha256=f['normal_hashes']['A_keys']['sha256'],B_keys_sha256=f['normal_hashes']['B_keys']['sha256'],test_endpoints_sha256=h['common_mask']['global_index']['sha256'],normal_reference=ref))
    require(hashes[F2]['shared_E_R']==hashes[F3]['shared_E_R']==h['er'],'REC not identical')
    pp=[];summ=[];detail=[]
    for left,right in [(F2,F3),('RAW_REC',F2),('RAW_REC',F3)]:
        pairs=[]
        for info,_,_,sl in events:
            count={s:int(alarms[s][sl].sum()) for s in [left,right]}
            valid=info['valid_count'];rate={k:x/valid for k,x in count.items()}
            p=pair(info,left,right,rate,count,'NORMAL_RESTORED_TEST_ARCHIVE_ONLY','P0-1_HAI_RECOVERY')
            p.update(required_alarms=(valid+9)//10,delta_alarms=count[right]-count[left])
            pairs.append(p)
        ss=summarize_pairs(pairs,(m[left]['event_hits'],m[right]['event_hits']))
        changes=ss.pop('changed')
        summ.append(dict(dataset='HAI21',base=left,comparison=right,**ss,gains='|'.join(x['event_id'] for x in changes if x['category']=='GAIN'),losses='|'.join(x['event_id'] for x in changes if x['category']=='LOSS')))
        pp+=pairs
    previous={(x['file'],x['event_id']):x for x in rows(P/'event_endpoint_counts.csv') if x['dataset']=='HAI21'}
    for info,_,_,sl in events:
        rec=previous[(info['file'],info['event_id'])]
        d=info.copy()
        d['high19']=(info['file'],info['event_id']) in high
        for k in ['RAW_REC',F2,F3]:
            c=int(alarms[k][sl].sum())
            if k!=F2:require(c==int(rec[k+'_alarms']),'event count mismatch '+str(info))
            d[k+'_alarms']=c;d[k+'_rate']=c/d['valid_count'];d[k+'_hit']=hit(c,d['valid_count'])
        d['delta_rate_S3_minus_S2']=d[F3+'_rate']-d[F2+'_rate']
        d['category']=classify(d[F2+'_hit'],d[F3+'_hit']);detail.append(d)
    comparison=[dict(dataset='HAI21',metric=k,rec_plus_s2=m[F2][k],rec_plus_s3=m[F3][k],delta_s3_minus_s2=m[F3][k]-m[F2][k],status='COMPLETED') for k in ['aupr','auroc','precision','recall','f1','fpr','event_hits','tp','fp','tn','fn','threshold','high19_hits','high19_median']]
    require(len(pp)==150 and len(detail)==50 and len(set((r['file'],r['event_id']) for r in detail))==50,'event coverage')
    csvout('metrics.csv',[m[k] for k in ('RAW_REC',F2,F3)])
    csvout('working_points.csv',work[::-1])
    csvout('joint_event_breakdown.csv',joint)
    csvout('fusion_comparison.csv',comparison)
    csvout('blocked_swat.csv',[dict(dataset='SWaT',analysis=a,status=b,reason=c,aupr=None,auroc=None,delta_AP=None,threshold=None) for a,b,c in [('P0-1','BLOCKED','BLOCKED_MISSING_NORMAL_S2 + FAILED_FUSION_REPRODUCTION'),('P0-2','FAILED','FAILED_FUSION_REPRODUCTION')]])
    csvout('event_pairs.csv',pp)
    csvout('fusion_event_pairs.csv',pp[:50])
    csvout('event_summary.csv',summ)
    csvout('event_coverage.csv',detail)
    csvout('event_changes.csv',[x for x in pp if x['category'] in ['GAIN','LOSS']],list(pp[0]))
    save('hai_comparison.json',status='COMPLETED',dataset='HAI21',freeze_sha256=h['freeze_sha256'],reproduction_sha256=sha(D/'replay_check.json'),test_source='existing saved P0 and v6 arrays only',output_hashes=hashes,metrics=m,events=summ,primary_delta_AP=comparison[0]['delta_s3_minus_s2'],direction='REC_PLUS_S3 minus REC_PLUS_S2',changes_in_primary_comparison=[x for x in pp[:50] if x['category'] in ('GAIN','LOSS')])
    log('HAI comparison',comparison[0],summ[0])
if __name__=='__main__':run('hai_comparison',main)