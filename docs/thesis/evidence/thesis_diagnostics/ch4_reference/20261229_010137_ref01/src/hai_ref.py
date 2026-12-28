"""A3 frozen history. Labels enter after binding fixed score vectors."""
from metrics_ref import *
import pyarrow.parquet as pq
import baselines
def rec_block():
    f=frozen();n=f['datasets']['hai'];keys=keys_for('hai')
    info,gate=load_F('hai');events=gate['events'];ms=hai_masks()
    req(len(events)==50 and sum(t['high'] for t in events)==19 and ms['FULL'].sum()==401690,'official support')
    with np.load(F/'cache/hai_verified.npz') as z:
        r=z['R'];dual=z['D']
    pin(r,gate['arrays']['R'],'REC');pin(dual,gate['arrays']['D'],'S3')
    prior=js(Q/'replay_check.json');joint=js(Q/'hai_comparison.json')
    req(sha(Q/'replay_check.json')==joint['reproduction_sha256'] and joint['freeze_sha256']==sha(Q/'normal_freeze.json'),'P0-R identity')
    statn=rows(V/'normal_stats.csv');valid=ms['FULL']
    models={};details={}
    def register(name,x,t,kind,expect):
        req(np.isfinite(x).all() and x.shape==valid.shape,('score',name))
        models[name]=dict(score=x,threshold=t,origin=kind,expected=expect,valid=valid)
    register('REC',r,n['original_historical_tau'],'historical validation q99',joint['metrics']['RAW_REC'])
    gate_s=prior['verified']
    for nm in ['RAW_REC','RAW_S2','RAW_S3','REC_PLUS_S3']:
        req(nm in gate_s,'P0-R history')
    # Verify parquet identities before any test label column is requested.
    for score in ['S1','S2','S3']:
        tau=n['HAI_tau'][score];src=V/f'scores_hai_{score}.parquet'
        cols=[k for k in prior['common_mask'] if k not in ('raw_label','label')]
        frame=pq.read_table(src,columns=cols+['score','prediction','score_id','normal_stats_sha256'],use_threads=False)
        for k in cols:
            x=frame[k].to_numpy();fmt=prior['common_mask'][k]
            if x.dtype.kind=='O':x=x.astype(str)
            pin(x,fmt,k)
        for key,src_key in [('idx','local_index'),('time','timestamp')]:req(np.array_equal(keys[key],frame[src_key].to_numpy()),key)
        req(np.array_equal(frame['file_id'].to_numpy(),np.array(['']+[f'test{i}.csv.gz' for i in range(1,6)])[keys['file']]),'v6 file')
        req(np.all(frame['score_id'].to_numpy()==score) and np.all(frame['normal_stats_sha256'].to_numpy()==n['normal_stats']),'score identity')
        x=frame['score'].to_numpy()
        req(np.array_equal(x>tau,frame['prediction'].to_numpy()),'frozen alarms')
        if score=='S3':req(np.array_equal(dual,x),'S3')
        if score=='S1':
            # The v6 S1 parquet lacks a separate prior byte pin. Check each official raw residual column and the aggregate.
            target=n['targets'];raw=pq.read_table(V/'per_target_scores_hai.parquet',columns=[t+'__S1_raw' for t in target],use_threads=False)
            re=np.zeros_like(x)
            for t in target:
                item=next(h for h in statn if h['dataset']=='hai' and h['target']==t and h['score']==score)
                tmp=(raw[t+'__S1_raw'].to_numpy()-float(item['median']))/float(item['scale'])
                np.maximum(re,tmp,out=re)
            req(np.array_equal(re,x),'S1 independent aggregate from archived residuals')
            del raw
        expected=next(h for h in rows(V/'metrics_main.csv') if h['dataset']=='hai' and h['score']==score)
        expected.update(event_hits=expected['event_hit_count'],high19_hits=expected['high19_hit_count'],high19_median=expected['high19_median_hit'])
        register(score,x,tau,'v6 full normal q99',expected)
        del frame
    norm=loadnp(Q/'hai_normal_only.npz');er=tail(norm['ECDF_R'],r)[1]
    for lbl in ['REC','S2','S3']:
        u=models[lbl];origin=gate_s['RAW_'+lbl]
        pin(u['score'],origin['identity'],lbl);pin(u['score']>u['threshold'],origin['alarms'],'alarm'+lbl)
    for j in ['2','3']:
        ed=tail(norm['ECDF_'+j],models['S'+j]['score'])[1]
        name='REC+S'+j;hist='REC_PLUS_S'+j
        x=np.maximum(er,ed);t=n['HAI_tau'][name];ref=joint['output_hashes'][hist]
        for k,u in [('shared_E_R',er),('branch_E',ed),('score',x),('alarm',x>t)]:pin(u,ref[k],name+k)
        register(name,x,t,'P0-R fixed maximum, own paired B q99',joint['metrics'][hist])
    rows1=[row for row in rows(F/'e1_metrics.csv') if row['dataset']=='hai' and row['branch']=='R']
    req(len(rows1)==23,'E1 variants')
    with np.load(F/'cache/hai_normal.npz') as zz:
        e0=tail(zz['ref_R'][:,0],r)[1]
    for row in rows1:
        k=row['variant']
        if k=='R_raw':x=r
        elif k=='R_cal':x=e0
        else:
            with np.load(F/f'cache/hai_{k}_levels.npz') as levels:x=levels['e'].max(axis=1)
        req(ah(x)==row['score_hash'],'E1 '+k)
        register(k,x,n['FEAS_E1'][k]['value'],'FEAS own B q99',row)
    for name,entry in f['baselines']['methods'].items():
        source=loadnp(C/(name+'.npz'))
        for k,v in source.items():pin(v,entry['hashes'][k],(name,k))
        models[name]=dict(**source,threshold=entry['threshold'],origin='E2-R1D original normal q99',expected=entry['expected'])
    return keys,events,models,ms,prior
def full_check(name,m,row,ev,prior,y):
    compare_points(row,m['expected'],0 if name not in ('S1','S2','S3') else 1e-6)
    if name in ['S1','S2','S3']:
        z=pq.read_table(V/f'scores_hai_{name}.parquet',columns=['label','raw_label'])
        req(all(np.array_equal(y,z[k].to_numpy()) for k in ['label','raw_label']),'v6 labels')
        rate={r['event_id']:r for r in rows(V/'events_hai.csv')}
        req(all(abs(r['rate']-float(rate[r['event_id']][name+'_hit_rate']))<1e-14 for r in ev),'v6 events')
    if name in ['REC','S2','S3','REC+S3']:
        key='RAW_'+name if '+' not in name else 'REC_PLUS_S3';old=prior['verified'][key]
        compare_points(row,old['values'],0)
        req(all(r['alarms']==old['counts'][r['event_id']] for r in ev),'prior per-event '+name)
    if '+' in name:
        dat={r['event_id']:r for r in rows(Q/'event_coverage.csv')}
        req(all(r['alarms']==int(dat[r['event_id']][name.replace('+','_PLUS_')+'_alarms']) for r in ev),'event counts')
    if name.startswith('R_'):
        prev={r['event_id']:r for r in rows(F/'e1_events.csv') if r['dataset']=='hai' and r['variant']==name}
        req(all(r['alarms']==int(prev[r['event_id']]['alarms']) and r['valid_n']==int(prev[r['event_id']]['valid_n']) for r in ev),name)
    if 'clean' in m:baselines.verify_full(name,m['score'],m['threshold'],m['valid'],y)
def bound_check(keys,ms,models,y,point):
    n=js(D/'receipts/hai.json')['result'];m=models['R_cal'];t=m['threshold']
    with np.load(F/'cache/hai_normal.npz') as z:
        a,b=z['a'],z['b'];ref=z['ref_R'][:,0];scores=tail(ref,z['R'])[1]
    fa=scores[a]>t;fb=scores[b]>t;exact=~ms['EXACT64']
    req(np.array_equal(m['score'][exact],scores[:exact.sum()]),'same prefix')
    nrest=int((ms['EXACT64']&~ms['PURGED64']).sum())
    req(len(a)==len(b)==92067 and not y[~ms['PURGED64']].any(),'negative-only overlap')
    ranks=np.arange(1,len(a)+1)
    boundA=int(np.sum(-np.log10((ranks+1.)/(len(a)+1.))>t))
    req(fa.sum()<=boundA<=740 and fb.sum()<=921 and nrest==64,'cross-check assumptions')
    x=point['FULL']['R_cal']['fp']-point['FULL']['R_real']['fp']
    delta=point['PURGED64']['R_cal']['fp']-point['PURGED64']['R_real']['fp']
    req(x==2475 and delta>=x-740-921-nrest==750,'FP bound')
    return dict(threshold=t,A_N=len(a),B_N=len(b),A_alarms=int(fa.sum()),B_alarms=int(fb.sum()),A_rank_bound=boundA,
        A_loose_bound=740,B_loose_bound=921,other_affected=nrest,full_gap=x,minimum_gap=x-740-921-nrest,purged_gap=delta,
        file_parts=[dict(method=k,source=part,removed=int(z.sum()),FP_removed=int((z & (models[k]['score']>models[k]['threshold'])).sum())) for k in ['R_cal','R_real'] for part,z in [('test3_A',exact&(keys['idx']<63+n['normal_A'])),('test3_B',exact&(keys['idx']>=63+n['normal_A'])),('test3_partial',(keys['file']==3)&ms['EXACT64']&~ms['PURGED64']),('test2_tail',(keys['file']==2)&~ms['PURGED64'])]])
def main():
    keys,events,models,ms,prior=rec_block()
    y=labels('hai');req(y.sum()==8947 and not y[~ms['PURGED64']].any(),'HAI mask negatives')
    ids=list(models);ext=[k for k in ids if 'clean' in models[k]]
    special={}
    if ext:
        for spec,attr in [('COMMON68','clean'),('COMMON_STATE','state_clean')]:
            special[spec]=np.logical_and.reduce([ms['PURGED64']]+[models[k][attr] for k in ext])
    primary=['REC','S1','S2','S3','REC+S2','REC+S3','R_raw','R_cal','R_real']
    contrast=[('S2','S3'),('REC','REC+S3'),('REC+S2','REC+S3'),('R_cal','R_real'),('REC','REC+S2'),('R_raw','R_cal')]
    contrast.extend((k,'R_real') for k in ids if k.startswith('R_20'))
    results=[];ledger=[];pairs=[];diffs=[];checks=[];point={};stats={};testlog={}
    for mode,mask in {**ms,**special}.items():
        point[mode]={};stats[mode]={}
        for name in ids:
            if mode in special and name not in primary+ext:continue
            m=models[name];keep=mask&m['valid'];group,ev=evaluate_score('hai',name,mode,m,keep,y,keys,events)
            row=group[0]
            if mode=='FULL':
                full_check(name,m,row,ev,prior,y)
                testlog[name]=dict(score=meta(m['score'][keep]),alarm=meta(m['score'][keep]>m['threshold']),tau=m['threshold'],counts='EXACT',validation='historical point metrics and event counts')
            elif mode in ms:
                deletion(point['FULL'][name],row,stats['FULL'][name],ev)
            for cur in group:
                cur['require_extra_history']=name=='GDN' and mode in ms
                cur['arithmetic_prefix_excluded']=mode=='COMMON_STATE' if name=='GDN' else None
            results.extend(group);ledger.extend(ev)
            point[mode][name]=row;stats[mode][name]=ev
            checks.append(dict(mask=mode,method=name,retained=row['n'],attacks=row['positive'],gate='PASS',test='full_reproduction' if mode=='FULL' else 'negative_only' if mode in ms else 'support_identity',mask_sha256=ah(keep)))
        if mode=='FULL':
            req(point[mode]['REC+S2']['event_hits']==point[mode]['REC+S3']['event_hits']==45 and point[mode]['S2']['event_hits']==40 and point[mode]['S3']['event_hits']==44,'event anchors')
            req(point[mode]['REC+S3']['tp']-point[mode]['REC+S2']['tp']==55 and point[mode]['REC+S3']['fp']-point[mode]['REC+S2']['fp']==-56,'Q deltas')
        comparisons=contrast if mode not in special else list(combinations(primary+ext,2))
        for base,comp in comparisons:
            req(np.array_equal(mask&models[base]['valid'],mask&models[comp]['valid']),'pair mask')
            p,cs=paired(stats[mode][base],stats[mode][comp],point[mode][base],point[mode][comp])
            pairs.append(p);diffs.extend(cs)
        log(mode,int(mask.sum()),'verified',len(point[mode]))
    bound=bound_check(keys,ms,models,y,point)
    randoms=[]
    for mode in ms:
        a=np.asarray([row['aupr'] for name,row in point[mode].items() if name.startswith('R_20')])
        req(len(a)==20,'random controls');actual=point[mode]['R_real']['aupr']
        randoms.append(dict(mask=mode,n=20,median=np.median(a),q25=np.quantile(a,.25),q75=np.quantile(a,.75),real=actual,real_gt=int((actual>a).sum())))
    for name,data in [('hai_metrics',results),('hai_events',ledger),('hai_pairs',pairs),('hai_event_changes',diffs),('hai_random',randoms),('hai_fp_bound_detail',bound['file_parts']),('hai_replay_checks',checks)]:table(name+'.csv',data)
    save('receipts/hai_metrics.json',replay=testlog,masks={k:meta(a) for k,a in {**ms,**special}.items()},bound=bound,random=randoms)
if __name__=='__main__':run(main)
