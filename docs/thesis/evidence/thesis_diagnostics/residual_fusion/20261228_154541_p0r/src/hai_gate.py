"""Read prior test arrays only, verify all original gates, no inference."""
from base_r import *
import binding as b
import reproduce as rp
from core import Audit,hit,union,evidence,q99
F3='REC_PLUS_S3'
F2='REC_PLUS_S2'
def frozen():
    f=js(D/'normal_freeze.json')
    require(f['status']=='COMPLETED' and f['normal_sha256']==sha(D/'hai_normal_only.npz') and f['source']==sha(D/'input_manifest.json') and f['normal_stats_sha256']==sha(D/'normal_stats.csv'),'freeze identity')
    authcheck()
    require(f['source_level']=='RECONSTRUCTED_NORMAL_V6' and f['v6stats']==sha(D/'snapshots/exact_v6.json') and js(D/'snapshots/exact_v6.json')['status']=='COMPLETED','v6 exact validation stats')
    for path,entry in f['predictions'].items():
        require(sha(D/path)==entry['sha256'],'snapshot changed')
    with np.load(D/'hai_normal_only.npz',allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    for k,x in data.items():pinned(x,f['normal_hashes'][k],k)
    require(f['tau_2']==q99(data['F2_B']) and f['tau_3']==q99(data['F3_B']),'threshold identity')
    return f,data
def test_inputs():
    n,key,y,values,ar,a3=rp.values('hai')
    old=js(P/'snapshots/04_binding_hai.json')
    for k,x in values.items():pinned(x,old['arrays'][k],k)
    for k,x in key.items():pinned(x,old['key_hashes'][k],k)
    pinned(y,old['key_hashes']['label'],'label')
    return n,key,y,values,ar,a3
def gate():
    audit=Audit('hai','P0-R_FORMAL_REPRODUCTION')
    try:
        f,normal=frozen()
        log('verified frozen inputs',check_inputs())
        # P0 pure array binding checks do not call runner main, read raw Test files, or write outputs.
        bound=b.check_binding('hai',audit)
        old=js(P/'snapshots/04_binding_hai.json')
        for k in ('key_hashes','segments','official_target_order','candidate_names','primary_indices','raw_and_calibrated_max_by_target','arrays','normal_snapshot_sha256'):
            audit.record('exact_binding_'+k,'P0',True,json.loads(json.dumps(bound[k],default=cast))==old[k])
        require(f['target_order']==bound['official_target_order'],'target order')
        n,key,y,v,ar,a3=test_inputs()
        identical(ar,normal['ECDF_R'],'REC reference');identical(a3,normal['ECDF_3'],'S3 reference')
        er=evidence(ar,v['RAW_REC'])[1];e3=evidence(a3,v['RAW_S3'])[1]
        v.update(CAL_REC=er,CAL_S3=e3,REC_PLUS_S3=np.maximum(er,e3))
        gate0=js(P/'snapshots/05_reproduction_hai.json')
        require(gate0['status']=='COMPLETED' and f['tau_3']==n['thresholds']['HISTORICAL'][F3],'P0 formal reference')
        for k,entry in gate0['hashes'].items():pinned(v[k],entry,k)
        ar_b,as_b,af_b=union(er,e3,f['tau_3'])
        spans=b.spans('hai')
        oldrow={x['score']:x for x in rows(P/'metrics.csv') if x['dataset']=='HAI21' and x['threshold_mode']=='HISTORICAL'}
        oldevents={(x['file'],x['event_id']):x for x in rows(P/'event_endpoint_counts.csv') if x['dataset']=='HAI21'}
        require(len(oldevents)==len(spans)==50,'event count')
        out={}
        for name in ['RAW_REC','RAW_S3',F3,'RAW_S2']:
            row,counts=rp.record('hai',name,v[name],y,'HISTORICAL',n,spans,audit)
            for metric in rp.SIX+rp.CM+['threshold','event_hits','event_total','endpoint_count']:
                audit.record(name+'_p0_'+metric,'exact P0 archived replay',float(oldrow[name][metric]),row[metric])
            for info,src,known,sl in spans:
                k=(info['file'],info['event_id']);previous=oldevents[k]
                require(int(previous['valid_count'])==info['valid_count'] and int(previous[name+'_alarms'])==counts[k[1]],str(k))
            out[name]=dict(values=row,counts=counts,identity=meta(v[name]),alarms=meta(v[name]>row['threshold']))
        oldcover={x['event_id']:x for x in rows(P/'event_coverage.csv')}
        for info,_,_,sl in spans:
            rec=ar_b[sl];s3=as_b[sl];f3=af_b[sl]
            cov=oldcover[info['event_id']]
            for k,x in [('rec_only',rec&~s3),('s3_only',s3&~rec),('both',rec&s3),('neither',~(rec|s3)),('union',f3)]:require(int(cov[k])==int(x.sum()),'OR coverage')
        masks={'shared_REC':ar_b,'shared_S3':as_b,'formal':af_b,'historical_REC':v['RAW_REC']>n['thresholds']['HISTORICAL']['RAW_REC']}
        hit_ids={k:[i['event_id'] for i,_,_,sl in spans if hit(int(mask[sl].sum()),i['valid_count'])] for k,mask in masks.items()}
        a1,a2,a3,a4=[set(ids) for ids in hit_ids.values()]
        audit.record('shared_hit_counts','P0-R section 5',[43,41,45,45],list(map(len,[a1,a2,a3,a4])))
        audit.record('historical_gain','P0-R section 5',['T2-E06'],sorted(a3-a4))
        audit.record('historical_loss','P0-R section 5',['T2-E19'],sorted(a4-a3))
        audit.record('shared_gain','P0-R section 5',['T2-E06','T2-E16'],sorted(a3-a1))
        audit.record('shared_loss','OR identity',[],sorted(a1-a3))
        audit.record('T2-E14_fusion','P0-R section 5',False,'T2-E14' in a3)
        save('replay_check.json',hit_sets=hit_ids,source_level='ARCHIVED',status='COMPLETED',dataset='HAI21',source='v6 archived predictions and scores, P0 archived helper definitions',frozen_at=f['utc'],freeze_sha256=sha(D/'normal_freeze.json'),
           verified=out,exact_P0_S3_point_hash=True,common_mask=bound['key_hashes'],target_order=bound['official_target_order'],shared_source=bound['raw_and_calibrated_max_by_target'],
           er=meta(er),event_count=len(spans),shared_3b_alarm_identity=True,test_model_forward_calls=0,checks=audit.checks)
    finally:csvout('reproduction_checks.csv',audit.checks)
if __name__=='__main__':run('formal_gate',gate)