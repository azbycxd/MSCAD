"""RETROSPECTIVE_DIAGNOSTIC. Independent segment/label checks, no new test metrics."""
from core import *
import pyarrow.parquet as pq
import traceback,gc
from events import event_tables

def layout(d):
    if d=='swat':
        segments=jread(O/'thesis_t25_swat2015_protocol/segment_manifest.json')['test_segments']
        return [(str(i),int(x['row_count']),iso(x['start']),iso(x['end_inclusive'])) for i,x in enumerate(segments)]
    return [(x['file'],int(x['rows']),iso(x['start_timestamp']),iso(x['end_timestamp'])) for x in rows(O/'thesis_hai21_a0_audit/file_manifest.csv') if x['split']=='test']
def key_arrays(d):
    parts=layout(d);offset=0;seq=[]
    for f,n,t0,t1 in parts:
        require(t1-t0+1==n,'clock range');idx=np.arange(63,n,dtype=np.int64)
        seq.append((np.repeat(f,len(idx)),idx,idx+offset,idx+t0))
        offset+=n
    file,loc,glob,ts=map(np.concatenate,zip(*seq))
    require(len(loc)==(401690 if d=='hai' else 449793) and len(parts)==(5 if d=='hai' else 2),'endpoint support')
    if d=='swat':require(parts[1][2]-parts[0][3]==82,'gap')
    return dict(file_id=file,segment_id=file,local_index=loc,global_index=glob,timestamp=ts,valid_endpoint=np.ones(len(loc),bool))
def source_labels(d,key):
    if d=='swat':
        cache=O/'thesis_midterm_s1/cache'
        same(np.load(cache/'attack_v0_timestamps.npy')[key['global_index']],key['timestamp'],'SWaT timestamps')
        return np.load(cache/'attack_v0_labels.npy')[key['global_index']]
    # Independent official 50 intervals; verify all point labels against saved bindings below.
    y=np.zeros(len(key['file_id']),dtype=np.int8)
    for (f,e),x in event_map(d).items():
        i,j=int(x['start_index']),int(x['end_index_inclusive'])
        mask=(key['file_id']==f)&(key['local_index']>=i)&(key['local_index']<=j)
        require(not y[mask].any() and mask.sum()==int(x['point_count']),'HAI intervals')
        y[mask]=1
    return y
def spans(d):
    offset=0;by={}
    for f,n,t0,t1 in layout(d):
        by[f]=(offset,n,t0,t1);offset+=n-63
    out=[]
    for info,rates,counts in event_tables(d):
        s,e=iso(info['start']),iso(info['end_inclusive'])
        if d=='swat':
            matches=[f for f,(_,_,t0,t1) in by.items() if t0<=s<=e<=t1]
            require(len(matches)==1,'SWaT event segment');f=matches[0]
        else:f=info['file']
        offset,n,t0,t1=by[f]
        if d=='hai':require(s-t0==int(info['start_index']) and e-t0==int(info['end_index_inclusive']),'HAI clock')
        i=max(s-t0,63);j=min(n-1,e-t0)
        require(j-i+1==info['valid_count'],'event denominator')
        out.append((info,rates,counts,slice(offset+i-63,offset+j-62)))
    return out
def rec_array(d):
    p=O/'thesis_midterm_s1/a0_rec_baseline/test_scores.npz' if d=='swat' else stab(d)/'test_raw_scores.npz'
    with np.load(p,allow_pickle=False) as z:return finite(z['endpoint_mae'].astype('float64'))
def parq(d,name):
    return pq.read_table(V/f'scores_{d}_{name}.parquet',columns=['score','prediction','raw_label']).to_pydict()
def check_binding(d,a):
    nrm=jread(RUN/f'snapshots/03_normal_{d}.json');require(nrm['status']=='COMPLETED','Normal gate')
    inv=jread(RUN/'snapshots/01_sources.json')['files'];v=jread(V/'manifest.json')
    links={x['path']:x['sha256'] for x in v['inputs']}
    for path,h in links.items():
        if path in inv and (d in path or 'attack_v0' in path):
            require(h==inv[path]['sha256'],'v6 source '+path)
    key=key_arrays(d);n=len(key['local_index']);key['label']=source_labels(d,key)
    y=key['label'];target=nrm['targets']
    origin={}
    if d=='hai':
        for row in rows(O/'thesis_hai21_a0_audit/file_manifest.csv'):
            p=ROOT/'dataset/hai/hai-21.03'/row['file']
            require(links[str(p)]==row['sha256'],'HAI file audit link')
            origin[row['file']]=row['sha256']
    else:
        p=O/'thesis_midterm_s1/cache/attack_v0_features.npy'
        h=links[str(p)];require(h==jread(RUN/'snapshots/03_search.json')['extra_inputs'][str(p)],'source hash')
        origin={'0':h,'1':h}
    keyfn=lambda i:[str(key['file_id'][i]),int(key['local_index'][i])]
    def test_keys(z,keys,source):
        for k in keys:
            x=z[k];expected=key[k]
            if not np.array_equal(x,expected):a.compare('binding_'+k,source,expected,x,keys=keyfn)
        a.record('ordered_binding',source,keys,keys)
    rec=rec_array(d)
    with np.load(stab(d)/'test_raw_scores.npz',allow_pickle=False) as st:
        if d=='hai':align(st['source_file'],st['raw_index'],st['label'],key['file_id'],key['local_index'],y)
        else:
            align(st['segment_id'].astype(str),key['local_index'],st['label'],key['file_id'],key['local_index'],y)
            with np.load(O/'thesis_midterm_s1/a0_rec_baseline/test_scores.npz') as z:
                same(z['endpoint_timestamp'],key['timestamp'],'S1 clock');same(z['label'],y,'S1 labels')
            same(st['timestamp'],key['timestamp'],'seed1 clock')
        a.compare('REC_binding_seed1','S1 or HAI STAB-P1',rec,st['endpoint_mae'],keys=keyfn)
    for m in ['rec','dual','tail']:
        with np.load(alt(d,m),allow_pickle=False) as z:
            test_keys(z,[k for k in key if k!='timestamp' or 'timestamp' in z],'E2-R1D '+m)
    with np.load(a2(d)) as z:
        same(z['labels'],y,'A2 label');same(z['timeline'],key['timestamp' if d=='swat' else 'global_index'],'A2 timeline')
        for m,name in [('rec','rec_score'),('dual','dual_score'),('tail','f4_tail_score')]:
            with np.load(alt(d,m)) as s:a.compare('A2_derived_equal_E2_'+m,'A2 source, not independent',s['score'],z[name],keys=keyfn)
        a.compare('E2_REC_vs_primary','E2-R1D diagnostic',rec,z['rec_score'],keys=keyfn,diag=True)
    extra=dict(raw_label=y,valid_mask=key['valid_endpoint'],dataset=np.repeat(d,n),source_hash=np.repeat([origin[f] for f,n0,t0,t1 in layout(d)],[n0-63 for f,n0,t0,t1 in layout(d)]))
    key.update(extra)
    report=jread(V/f'shared_source_{d}.json');rep=jread(V/f'replay_{d}.json')
    require(report['status']==rep['status']=='PASS' and report['target_order']==target,'v6 gate record')
    pred=V/f'shared_predictions_{d}.npz'
    a.record('predictions_sha256',str(pred),report['prediction_archive_sha256'],inv[str(pred)]['sha256'])
    a.record('formal_point_archive','v6 replay',None,rep['formal_archive']['status'],mode='NOT_AVAILABLE',reason=rep['formal_archive']['reason'])
    a.record('v6_replay_history','replay_check.json','PASS',jread(V/'replay_check.json')[d]['status'],mode='HISTORICAL_RECORD')
    with np.load(pred,allow_pickle=False) as z:
        test_keys(z,list(key),'v6 predictions')
        align(z['file_id'],z['local_index'],z['label'],key['file_id'],key['local_index'],y)
        same(z['primary_target_order'],target,'primary targets')
        names=z['target_order'].tolist();cols=columns(names,target)
        formal=z['S3_formal'];other=z['S3_replay2']
        det=rep['determinism']['test']
        require(formal.shape==other.shape==(n,) and formal.dtype==other.dtype==np.float64 and formal.tobytes()==other.tobytes(),'S3 bitwise')
        require(det['sha256_first']==det['sha256_second']==ah(formal),'v6 determinism hash')
        a.record('S3_formal_vs_replay2_bytes','v6',meta(formal),meta(other))
        saved=z['S3_formal_raw'];selfp=finite(z['pred_self']);cross=finite(z['pred_cross']);current=finite(z['z'])
        require(saved.shape==(n,len(cols)) and cross.shape==selfp.shape==current.shape==(n,len(names)),'prediction shape')
        values={'S2':np.zeros(n),'S3':np.zeros(n)}
        rawmax=calmax=0.;mx={}
        for j,(t,c) in enumerate(zip(target,cols)):
            raw=np.abs(selfp[:,c]-cross[:,c]);med,scale=nrm['params']['S3'][j]
            norm=np.maximum(0,(raw-med)/scale);formal_z=np.maximum(0,(saved[:,j]-med)/scale)
            dr=float(np.max(np.abs(raw-saved[:,j])));dc=float(np.max(np.abs(norm-formal_z)))
            rawmax=max(rawmax,dr);calmax=max(calmax,dc);mx[t]=[dr,dc]
            if dr>1e-9 or dc>1e-9:
                a.compare('raw '+t,'formal vs shared',saved[:,j],raw,1e-9,keyfn)
                a.compare('normalized '+t,'formal vs shared',formal_z,norm,1e-9,keyfn)
            values['S3']=np.maximum(values['S3'],norm)
            m2,s2=nrm['params']['S2'][j]
            values['S2']=np.maximum(values['S2'],np.maximum(0,(np.abs(current[:,c]-cross[:,c])-m2)/s2))
        for k,x in [('raw',rawmax),('calibrated',calmax)]:
            a.record('common_source_'+k,'v6 saved z,self,cross',0,x,1e-9,x<=1e-9,difference=x)
        a.compare('S3_aggregate','formal vs shared',formal,values['S3'],1e-9,keyfn)
        a.compare('S3_saved_shared','v6 NPZ',z['S3_shared'],values['S3'],0,keyfn)
        del selfp,cross,current,saved
    with np.load(a1(d)/'stage_D_scores.npz') as z:
        expected=key['timestamp'] if d=='swat' else np.column_stack([np.repeat(np.arange(1,6),[s-63 for _,s,_,_ in layout(d)]),key['local_index']])
        same(z['timeline'],expected,'stage D timeline');same(z['labels'],y,'stage D labels')
        a.record('ABL1_Test_sha256','stage_D_scores.test_global',ah(formal),ah(z['test_global']))
    for method in ['S3','S2','per_target']:
        p=V/(f'per_target_scores_{d}.parquet' if method=='per_target' else f'scores_{d}_{method}.parquet')
        nameset=pq.read_schema(p).names
        if method=='per_target':
            require(all(t+'__S3_raw' in nameset and t+'__S2_raw' in nameset for t in target),'per-target coverage')
        frame=pq.read_table(p,columns=list(key)+([] if method=='per_target' else ['score','prediction','normal_stats_sha256','score_id']))
        for k in key:
            x=frame[k].to_numpy()
            if not np.array_equal(x,key[k]):a.compare('parquet_binding_'+k,method,key[k],x,keys=keyfn)
        a.record('parquet_all_keys',method,n,frame.num_rows)
        if method!='per_target':
            require((frame['normal_stats_sha256'].to_numpy()==nrm['normal_stats_hash']).all() and (frame['score_id'].to_numpy()==method).all(),'Parquet source')
            a.compare('saved_score_'+method,'v6 parquet',values[method],finite(frame['score'].to_numpy()),keys=keyfn)
            a.compare('saved_alarm_'+method,'v6 parquet',values[method]>nrm['thresholds']['HISTORICAL']['RAW_'+method],frame['prediction'].to_numpy(),keys=keyfn)
        del frame
    support=spans(d);a.record('closed_event_boundaries','canonical',50 if d=='hai' else 36,len(support))
    fit={}
    if d=='swat':
        for split in ['validation','test']:
            p=AB/f'innovation2/d2_no_gate/swat/{split}_scores.npz'
            with np.load(p) as z:
                order=z['candidate_names'].tolist()
                fit[split]=dict(path=str(p),mapped=columns(order,target),targets=target,has_FIT601='FIT601' in order,keys=inv[str(p)]['arrays'],source_binding='Normal v1 [396000,495000), offsets 30..98999, single segment' if split=='validation' else 'Test timestamp + label cross-checked against official')
                if split=='test':same(z['timeline'],key['timestamp'],'FIT file clock');same(z['labels'],y,'FIT file labels')
                else:require(inv[str(p)]['arrays']['raw_disagreement']['shape']==[98970,len(order)],'normal metadata')
        fit.update(scope='file and array presence only; no removal or re-aggregation without target',S3_ready=True,S2_normal_ready=False)
    return dict(status='COMPLETED',utc=now(),dataset=DATA[d],key_hashes={k:meta(x) for k,x in key.items()},time='naive dataset wall time, second resolution; no timezone conversion',segments=layout(d),key_identity='dataset/file_or_segment/local_index, indexed from 63, timestamp/global_index/valid/labels verified',official_target_order=target,candidate_names=names,primary_indices=cols,raw_and_calibrated_max_by_target=mx,arrays={k:meta(x) for k,x in dict(RAW_REC=rec,RAW_S3=values['S3'],RAW_S2=values['S2']).items()},fit601=fit,normal_snapshot_sha256=sha(RUN/f'snapshots/03_normal_{d}.json'))
def main():
    log('binding.py')
    for d in DATA:
        a=Audit(d,'BINDING')
        try:doc=check_binding(d,a)
        except Exception as exc:
            log(d,traceback.format_exc());doc=dict(status='FAILED',reason=str(exc))
        dump(f'snapshots/04_binding_{d}.json',dict(**doc,checks=a.checks));log('endpoint freeze',d,doc['status']);gc.collect()
if __name__=='__main__':main()
