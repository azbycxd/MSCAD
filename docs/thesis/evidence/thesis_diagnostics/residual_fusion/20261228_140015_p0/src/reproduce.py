"""RETROSPECTIVE_DIAGNOSTIC. Official metrics gates before new comparisons."""
from binding import *
from ties_diag import summarize,summarize_branch
from events import pair
import traceback
SIX=['auroc','aupr','precision','recall','f1','fpr']
CM=['tp','fp','tn','fn']
MAPPING={'RAW_REC':'REC','RAW_S3':'DUAL','REC_PLUS_S3':'TAIL_FUSION'}
F='REC_PLUS_S3'

def values(d):
    p=RUN/f'snapshots/03_normal_{d}.json';nrm=jread(p);bound=jread(RUN/f'snapshots/04_binding_{d}.json')
    require(bound['status']==nrm['status']=='COMPLETED' and sha(p)==bound['normal_snapshot_sha256'],'normal and binding gate')
    require(sha(RUN/'snapshots/01_sources.json')==nrm['source_snapshot_sha256'],'source freeze')
    for name in ['before']:
        require(jread(RUN/f'snapshots/tests_{name}.json')['exit_code']==0,'tests')
    with np.load(eff(d)) as z:ar,ad=z['rec_ecdf_sorted'],z['dual_ecdf_sorted']
    require(meta(ar)==nrm['arrays']['ECDF_R'] and meta(ad)==nrm['arrays']['ECDF_3'],'A hash')
    arrays={'RAW_REC':rec_array(d)}
    for method in ['S3','S2']:
        x=pq.read_table(V/f'scores_{d}_{method}.parquet',columns=['score','raw_label'])
        arrays['RAW_'+method]=x['score'].to_numpy()
        y=x['raw_label'].to_numpy()
        require(meta(y)==bound['key_hashes']['label'],'label hash')
    for k,x in arrays.items():require(meta(x)==bound['arrays'][k],'score hash '+k)
    key=key_arrays(d)
    for k,x in key.items():require(meta(x)==bound['key_hashes'][k],'key hash')
    return nrm,key,y,arrays,ar,ad

def reproduction(d,k,m,a):
    ds=DATA[d]
    if k=='RAW_S2':h=next(x for x in rows(V/'metrics_main.csv') if x['dataset']==d and x['score']=='S2')
    else:h=history(d)[MAPPING[k]]
    sources=[('v6.metrics_main' if k=='RAW_S2' else '3B.cross_dataset_metrics',h)]
    if k=='RAW_S3':sources.append(('v6.metrics_main',next(x for x in rows(V/'metrics_main.csv') if x['dataset']==d and x['score']=='S3')))
    if k in ['RAW_S3','RAW_REC']:sources.append(('unified',next(x for x in rows(unif(d)/'global_metrics.csv') if x['method']==MAPPING[k])))
    if k!='RAW_S2':
        meth={'RAW_REC':'Ours-REC','RAW_S3':'Ours-DUAL',F:'Ours-TAIL'}[k]
        raw=next(r for r in rows(O/'thesis_tables/table_1_strict_baselines.csv') if r['Dataset']==ds and r['Method']==meth)
        sources.append(('table_1_strict_baselines',dict(zip(SIX,[raw[t] for t in ('AUROC','AUPR','Precision','Recall','F1-q99','FPR-q99')]))))
    for src,expected in sources:
        for i in SIX:
            val=float(expected[i]);dist=m[i]-val;ok=abs(dist)<=1e-6
            if k in ('RAW_S3','RAW_S2'):ok=ok and round(val,6)==round(m[i],6)
            a.record(k+'_'+i,src,val,m[i],'1e-6 + v6 round(6)' if k in ('RAW_S3','RAW_S2') else '1e-6',ok,difference=dist)
        for i in CM:
            if i in expected:a.record(k+'_'+i,src,int(expected[i]),m[i])
    return h

def event_eval(d,k,alarm,events,a=None):
    counts={};rates=[];high=[];hits=0
    highids={x['event_id'] for x in rows(O/'thesis_hai21_b1_real/high_collaboration_events_frozen.csv')} if d=='hai' else set()
    for info,src,known,sl in events:
        ident=info['event_id'];n=info['valid_count'];num=int(np.count_nonzero(alarm[sl]));rate=num/n
        counts[ident]=num;rates.append(rate);hits+=int(hit(num,n))
        if ident in highids:high.append(rate)
        if a:
            y=float(src[k])
            if abs(rate-y)>1e-15 or (hit(num,n)!=(y>=.1)) or (k in known and num!=known[k]):
                a.record(k+'_event_'+ident,'3B/v6 source',y,rate,1e-15,False,difference=dict(id=ident,rate_error=rate-y,n=n,count=num))
    if a:
        a.record(k+'_all_closed_event_rates','3B/v6 CSV (round-trip serialization); exact hits and saved counts',len(events),len(counts),'1e-15 rate text; zero hit errors')
        if k in MAPPING:
            exp=jread(B/'innovation3b_summary.json')['event_hit_010'][DATA[d]][MAPPING[k]]
            a.record(k+'_events','3B',exp,hits)
            code={'RAW_REC':'F0','RAW_S3':'F1',F:'F4'}[k]
            row=next(r for r in rows(AB/'innovation3/fusion_event_summary.csv') if r['dataset']==DATA[d] and r['variant'].startswith(code))
            a.record(k+'_events_A2','A2',int(row['event_hit_at_least_0_10']),hits)
        if k in ('RAW_S3','RAW_S2'):
            row=next(r for r in rows(V/'metrics_main.csv') if r['dataset']==d and r['score']==k[4:])
            a.record(k+'_events_v6','v6',int(row['event_hit_count']),hits)
        if high:
            require(len(high)==19,'HIGH count')
            if k=='RAW_S3':a.record('HIGH_median_S3','v6',.841085,float(np.median(high)),'round(6)',round(float(np.median(high)),6)==.841085)
    return dict(event_hits=hits,event_total=len(events),high19_median=float(np.median(high)) if high else None,high19_hits=sum(t>=.1 for t in high) if high else None),counts

def record(d,k,x,y,mode,nrm,events,a=None):
    tau=nrm['thresholds'][mode][k];m=metric(y,x,tau)
    result=dict(dataset=DATA[d],score=k,scheme='P0-1_SINGLE' if k=='RAW_S2' else 'P0-2',threshold_mode=mode,threshold=tau,threshold_source=dict(HISTORICAL='v6 Normal Validation' if k=='RAW_S2' else '3B E1' if k==F else 'Final Unified',OWN_B_Q99='paired Normal B per score, linear',SHARED_FUSION_TAU='3B E1 fusion threshold')[mode],endpoint_count=len(y),**m)
    if a:
        h=reproduction(d,k,m,a)
        result.update({'historical_'+name:h[name] for name in SIX+CM+['threshold']})
    ev,counts=event_eval(d,k,x>tau,events,a)
    result.update(ev)
    return result,counts

def map_check(d,nrm,key,y,vals,ar,ad,a):
    r,s=vals['RAW_REC'],vals['RAW_S3'];tau=nrm['thresholds']['HISTORICAL'][F]
    kr,er=evidence(ar,r);ks,ed=evidence(ad,s);f=np.maximum(er,ed)
    keyfn=lambda i:[str(key['file_id'][i]),int(key['local_index'][i])]
    altcheck={}
    def diff(name,u,v):
        altcheck[name]=a.compare(name,'DIAGNOSTIC_ONLY / distinct archives',u,v,keys=keyfn,diag=True)
    with np.load(a1(d)/'stage_D_scores.npz') as z:
        dv=z['validation_global'];require(ah(dv)==nrm['arrays']['S3_full']['sha256'],'v6 Validation')
    lens=[i['points'] for i in nrm['segments']]
    v_a=np.sort(np.concatenate([x[33:33+n//2] for x,n in zip(np.split(dv,np.cumsum(np.array(lens)+33)[:-1]),lens)]))
    ac,ae=evidence(v_a,s)
    with np.load(a2(d)) as z:
        old=z['dual_score'];orig=z['f4_tail_score'];oc,oe=evidence(ad,old)
        a.compare('E2_A2_mapping_internal','E1 A + E2 inputs vs E2 stored F4',orig,np.maximum(evidence(ar,z['rec_score'])[1],oe),keys=keyfn)
    diff('E2_vs_v6_raw',s,old)
    for tag,cc,ee,ff in [('E2_vs_v6',oc,oe,orig),('v6A_vs_E1A',ac,ae,np.maximum(er,ae))]:
        for what,u,v in [('count_ge',ks,cc),('evidence',ed,ee),('cal_alarm',ed>tau,ee>tau),('fused',f,ff),('fusion_alarm',f>tau,ff>tau)]:
            diff(tag+'_'+what,u,v)
    with np.load(stab(d,'tail')/'test_tail_scores.npz') as z:
        same(z['label'],y,'seed 1 tail labels')
        if d=='swat':same(z['timestamp'],key['timestamp'],'seed 1 tail clock')
        else:align(z['source_file'],z['raw_index'],z['label'],key['file_id'],key['local_index'],y)
        diff('STAB_vs_v6_fused',f,z['tail_score'])
    vals.update(CAL_REC=er,CAL_S3=ed,REC_PLUS_S3=f)
    return altcheck
