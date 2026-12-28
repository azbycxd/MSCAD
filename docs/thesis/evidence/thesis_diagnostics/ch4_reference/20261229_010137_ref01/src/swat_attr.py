"""CH4-REF-01 B1, RETROSPECTIVE_DIAGNOSTIC. Read-only direct score accounting."""
from refcommon import *
import re, hashlib, zipfile, json
from pathlib import Path

S1=O/'thesis_midterm_s1'
S=S1/'cache'
ST=O/'thesis_stability/swat/rec/seed_1'
T=O/'thesis_t25_swat2015_protocol/segment_manifest.json'
def ahash(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def _chunks(xml):
    tail=b''
    while True:
        block=xml.read(2**20)
        if not block:break
        lines=(tail+block).split(b'</row>')
        tail=lines.pop()
        yield from lines

def _assert_times(stamps,expect):
    # Naive seconds, day first, as in the frozen reader. No localization.
    values=pd.Series(stamps).str.split().str.join(' ')
    parsed=pd.to_datetime(values,format='%d/%m/%Y %I:%M:%S %p',errors='coerce')
    miss=parsed.isna()
    if miss.any():
        parsed.loc[miss]=pd.to_datetime(values[miss],format='%d/%m/%Y %H:%M:%S',errors='raise')
    req(np.array_equal(parsed.to_numpy('datetime64[s]').astype('i8'),expect),'raw clocks versus S1 or T2.5')

def rawcheck(path,cols,values,ts):
    """Pinned XLSX layout. XML parsing ends before BA, never decode point labels."""
    import html
    letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    addresses=[c.encode() for c in [*letters,*('A'+l for l in letters)]]
    regex=re.compile(rb'<c r="([A-Z]+)\d+"[^>]*><v>([^<]+)</v>')
    off=0;header=False;buf=[];stamps=[];maximum=np.zeros(51)
    def flush():
        nonlocal off
        if not buf:return
        z=np.asarray(buf,dtype='f8')
        src=values[off:off+len(z)]
        req(np.isfinite(z).all() and np.array_equal(z.astype('f4'),src),('xlsx features',path.name,off))
        np.maximum(maximum,np.max(np.abs(z-src),axis=0),out=maximum)
        _assert_times(stamps,ts[off:off+len(z)])
        off+=len(z);buf.clear();stamps.clear()
    with zipfile.ZipFile(path) as z:
        # Retain shared string indices. Only the clock and feature header are resolved.
        ss=z.read('xl/sharedStrings.xml').split(b'<si>')[1:]
        def string(v):
            tx=ss[int(v)].split(b'</si>',1)[0]
            return html.unescape(b''.join(re.findall(rb'<t(?: [^>]*)?>([^<]*)</t>',tx)).decode())
        with z.open('xl/worksheets/sheet1.xml') as xml:
            for row in _chunks(xml):
                part=row.partition(b'<c r="BA')[0]
                cells=regex.findall(part)
                if not header:
                    if not cells or string(cells[0][1]).strip()!='Timestamp':continue
                    req([a for a,v in cells]==addresses and [string(v).replace(' ','').strip() for a,v in cells[1:]]==cols,'physical order')
                    header=True;continue
                if not cells:continue
                k,v=zip(*cells)
                req(list(k)==addresses,('missing or reordered cell',path.name,off+len(buf)))
                stamps.append(string(v[0]));buf.append(v[1:])
                if len(buf)==16384:flush()
            flush()
    req(header and off==len(ts)==len(values),'physical coverage')
    return dict(source=path.name,rows=off,exact_times=off,exact_numeric_cells_after_float32=51*off,
        max_raw_to_float32_abs=maximum.max().item(),conversion_abs_by_column=dict(zip(cols,maximum.tolist())))

def native_check(errors,R0,segs):
    # CH4 cached float32 slice originally had [batch,64,51] strides. Reduce ONLY cached errors.
    import torch
    req(errors.dtype==np.float32 and np.isfinite(errors).all() and (errors>=0).all(),'error matrix')
    result=np.empty(len(R0),dtype='f4');start=0
    buf=torch.empty((256,64,51),device='cuda:0',dtype=torch.float32)
    for seg in segs:
        stop=start+seg['points']
        for i in range(start,stop,256):
            j=min(i+256,stop)
            v=buf[:j-i,-1,:]
            v.copy_(torch.from_numpy(errors[i:j]))
            result[i:j]=v.mean(dim=1).cpu().numpy()
        start=stop
    req(start==len(errors)==len(R0) and np.array_equal(result,R0),'native per-row reduction')
    return float(np.abs(R0-errors.mean(1,dtype='f8')).max())

def _read():
    fr=js(F/'normal_freeze.json')['datasets']['swat']
    bd=js(F/'receipts/swat_binding.json')
    cm=js(S/'cache_manifest.json');sg=js(T);sp=js(ST/'scaler_provenance.json')
    cols=fr['map']['columns'];g=np.asarray(fr['map']['groups'])
    req(len(set(cols))==51 and cols==cm['column_order']==js(ST/'feature_order.json')['features']
        and set(g)==set(range(1,7)) and cm['test_segment_boundaries']==sg['test_segments'],'order or segments')
    p=S1/'a0_rec_baseline/scaler.npz'
    req(R/sp['source']==p and sha(p).lower()==sp['source_sha256'].lower(),'scaler provenance')
    with np.load(p,allow_pickle=False) as sc:
        m,s,st=sc['mean'],sc['effective_scale'],sc['raw_std']
        sm=json.loads(str(sc['metadata_json'].item()))
    req(sm==sp['metadata'] and sm['fit_row_count']==396000 and sm['validation_rows_seen']==sm['attack_rows_seen']==0,'scope')
    req(m.dtype==s.dtype==st.dtype==np.float32 and m.size==s.size==st.size==51 and np.isfinite(m+s).all() and (s>0).all()
        and np.array_equal(s,np.where(st<1e-6,1.,st)),'effective units')
    bundles={}
    for name,meta in [('normal',fr['diagnostics']),('attack',bd['rec'])]:
        normal=name=='normal'
        x=np.load(S/('normal_v1_features.npy' if normal else 'attack_v0_features.npy'),mmap_mode='r',allow_pickle=False)
        req(x.shape==((495000,51) if normal else (449919,51)) and x.dtype==np.float32 and np.isfinite(x).all(),'cache shape')
        if normal:
            seg=sg['normal_source']
            ts=np.arange(len(x))+int(np.datetime64(seg['first_timestamp'],'s').astype('i8'))
            req(ts[-1]==int(np.datetime64(seg['last_timestamp'],'s').astype('i8')),'normal range')
            slices=[(396000,len(x))]
        else:
            ts=np.load(S/'attack_v0_timestamps.npy',allow_pickle=False)
            slices=[];start=0
            for seg in sg['test_segments']:
                end=start+seg['row_count']
                req(ts[start]==np.datetime64(seg['start'],'s').astype('i8') and ts[end-1]==np.datetime64(seg['end_inclusive'],'s').astype('i8')
                    and np.all(np.diff(ts[start:end])==1),'attack range')
                slices.append((start,end));start=end
            req(start==len(ts)==len(x),'raw attack support')
        rows=np.concatenate([np.arange(a+63,b) for a,b in slices])
        files=np.concatenate([np.full(b-a-63,i+1) for i,(a,b) in enumerate(slices)])
        idx=np.concatenate([np.arange(63,b-a) for a,b in slices])
        with np.load(F/'cache'/('swat_normal.npz' if normal else 'swat_verified.npz'),allow_pickle=False) as q:
            if normal:
                req(np.array_equal(q['key'],np.c_[files-1,rows]),'validation source rows')
                req(np.array_equal(q['a'],np.arange(len(rows)//2)) and np.array_equal(q['b'],np.arange(len(rows)//2,len(rows))),'A/B')
            else:req(np.array_equal(q['file'],files) and np.array_equal(q['idx'],idx),'segment-local test rows')
            r,raw,time=q['r'],q['R'],q['time']
        req(np.array_equal(ts[rows],time) and ahash(r)==meta['matrix_sha256'] and
            ahash(raw.astype(meta['score_dtype']))==meta['score_sha256'],'R0 binding')
        scaled=(x[rows]-m)/s
        req(np.isfinite(scaled).all(),'standardized values')
        offset=0
        for seg in meta['segments']:
            for q in seg['samples']:
                row=offset+q['endpoint_index']
                req(ahash(scaled[row])==q['input_sha256'] and ahash(r[row])==q['native_errors_sha256'] and
                    time[row]==q['unix_wall_seconds'],'endpoint feature digest')
            offset+=seg['points']
        bundles[name]=dict(x=x,ts=ts,scaled=scaled,rows=rows,file=files,r=r,raw=raw.astype('f8'),time=time,diag=meta)
    return fr,bd,cols,g,cm,m.reshape(-1),s.reshape(-1),st.reshape(-1),bundles

def prepare():
    fr,bd,cols,g,cm,m,s,st,parts=_read()
    status={}
    for name,b in parts.items():
        h=cm['raw_sources'][name];path=Path(h['source_path'])
        req(path.parent==R/'dataset/Swat_2015/Physical' and sha(path).lower()==cm['known_t2_source_sha256'][path.name].lower(),'xlsx digest')
        check=rawcheck(path,cols,b['x'],b['ts'])
        check.update(matrix_sha256=ahash(b['r']),native_exact=True,native_vs_f64_max_abs=native_check(b['r'],b['raw'],b['diag']['segments']),
            endpoint_scaled_input_boundary_digests=2*len(b['diag']['segments']),endpoint_count=len(b['time']))
        status[name]=check
    tau=fr['thresholds']['R_raw']['value']
    val=parts['normal']['raw']
    req(tau==float(np.quantile(val[len(val)//2:],.99,method='linear')),'R B tau')
    return dict(source=status,original_raw_B_q99=tau,historical_full_validation=fr['history']['RAW_REC'],
        raw_unit='Physical workbook numeric units at official float32 precision. No unit conversion or cross-sensor raw average.',
        scaled_unit='(x - frozen Train mean) / effective scale, float32. REC errors are absolute standardized residuals.',
        calibration=[dict(name=c,stage=int(g[i]),mean=float(m[i]),effective_scale=float(s[i]),raw_std=float(st[i])) for i,c in enumerate(cols)])

def decompose(r,score,tau,cols):
    """Strict direct score test. Double precision for subtraction; original native R is fixed."""
    flags=score>tau
    member=np.isin(np.arange(r.shape[1]),cols)
    width=r.shape[1]
    c=r[:,member].sum(1,dtype='f8')/width
    complement=np.sum(r,axis=1,dtype='f8',where=~member)/width
    left=score.astype('f8')-c
    discrepancy=np.abs(left-complement)
    # Positive summation in native float32: conservative rounding bound (width-1 adds and division).
    gamma=width*np.finfo('f4').eps/(1-width*np.finfo('f4').eps)
    bound=gamma*(c+complement)+np.finfo('f4').tiny
    req((discrepancy<=bound).all(),'complement arithmetic integrity')
    mismatch=(left>tau)!=(complement>tau)
    req((np.abs(complement[mismatch]-tau)<=discrepancy[mismatch]).all(),'threshold precision')
    remaining=left>tau
    necessary=flags&~remaining
    sufficient=c>tau
    req(np.array_equal(flags,necessary|remaining),'nonnegative contributions')
    return c,left,complement,necessary,sufficient,remaining,mismatch

def excess_buckets(r,score,tau):
    # Stop after the third largest column; 4 denotes "at least four".
    k=min(3,r.shape[1])
    top=np.sort(np.partition(r,r.shape[1]-k,axis=1)[:,-k:])[:,::-1].astype('f8')
    rem=score.astype('f8')[:,None]-np.cumsum(top,axis=1)/r.shape[1]
    return np.where(score>tau,1+(rem>tau).sum(1),0)

def count_fractions(mask,**parts):
    n=int(mask.sum())
    ans=dict(n=n)
    for k,v in parts.items():
        c=int(np.count_nonzero(mask&v))
        ans[k+'_n']=c;ans[k+'_rate']=c/n if n else None
    return ans

def attr(r,score,tau,groups,y,files,time,raw_rows):
    y=np.asarray(y);n=len(score)
    req(y.shape==(n,) and np.isin(y,[0,1]).all(),'labels')
    original=score>tau
    population=dict(FP=(y==0)&original,TP=(y==1)&original,Test_normal=y==0,Test_attack=y==1)
    cases=[(seg,name,mask if seg=='all' else (files==seg)&mask)
           for seg in ['all',1,2] for name,mask in population.items()]
    output=[];boundaries=[];counts=[];direct=None
    k=excess_buckets(r,score,tau)
    for seg,name,mask in cases:
        rec=count_fractions(mask,zero=k==0,one=k==1,two=k==2,three=k==3,ge4=k>=4)
        req(sum(v for key,v in rec.items() if key.endswith('_n'))==rec['n'],'min column partition')
        counts.append(dict(dataset='swat',segment=seg,cohort=name,tau=tau,**rec))
    for kind,item,ids in groups:
        c,left,comp,need,suff,rem,mis=decompose(r,score,tau,ids)
        if item=='AIT201':direct=rem
        for i in np.flatnonzero(mis):
            boundaries.append(dict(dataset='swat',unit=item,segment=int(files[i]),raw_row=int(raw_rows[i]),
                timestamp=str(np.datetime64(int(time[i]),'s')),R=float(score[i]),tau=tau,contribution=float(c[i]),
                R_minus_c=float(left[i]),sum_other=float(comp[i]),necessary=bool(need[i]),y=int(y[i])))
        da=np.abs(left-comp)
        for seg,name,mask in cases:
            rec=count_fractions(mask,original=original,necessary=need,sufficient=suff,remaining=rem,
                necessary_and_sufficient=need&suff,necessary_only=need&~suff,sufficient_only=suff&~need,
                neither=~need&~suff,independent_remaining=comp>tau,threshold_disagreement=mis,
                at_tau=left==tau)
            req(rec['necessary_n']+rec['remaining_n']==rec['original_n'],'remaining versus original')
            req(sum(rec[z+'_n'] for z in ('necessary_and_sufficient','necessary_only','sufficient_only','neither'))==rec['n'],'contingency')
            output.append(dict(dataset='swat',segment=seg,cohort=name,kind=kind,unit=item,ncols=len(ids),tau=tau,
                **rec,max_abs_sub_vs_complement=float(da[mask].max()) if rec['n'] else None,
                min_abs_tau_margin=float(np.abs(left[mask]-tau).min()) if rec['n'] else None))
    return output,counts,boundaries,direct

def event_direct(events,raw,direct,time):
    result=[]
    for e in events:
        a,b=e['start'],e['end']
        req(a<b and time[a]>=e['onset'] and time[b-1]<=e['offset'],'event endpoints')
        n=b-a;z=int(raw[a:b].sum());k=int(direct[a:b].sum())
        req(k<=z and (direct[a:b]<=raw[a:b]).all(),'nested fixed threshold')
        result.append(dict(dataset='swat',unit='AIT201',event_id=e['id'],n=n,R_n=z,remaining_n=k,lost_alarms=z-k,
            R_cover=z/n,remaining_cover=k/n,delta_cover=(k-z)/n,R_hit=10*z>=n,remaining_hit=10*k>=n,lost_event=10*k<n<=10*z))
    return result

def wall(sec):
    return str(np.datetime64(int(sec),'s')).replace('T',' ')

def stats(values,ids,ts,adj,prefix):
    """Jumps are absolute changes, no learned cutoff, compare against the previous valid second."""
    n=len(ids)
    if not n:return {}
    v=values[ids].astype('f8')
    result=dict(missing=int((~np.isfinite(v)).sum()),constant=bool(v.max()==v.min()),mean=float(v.mean()))
    for k,x in zip(('min','p01','p05','p25','p50','p75','p95','p99','max'),np.quantile(v,[0,.01,.05,.25,.5,.75,.95,.99,1],method='linear')):
        result[k]=float(x)
    t=ids[adj[ids]]
    result['consecutive_n']=len(t)
    if len(t):
        dx=values[t].astype('f8')-values[t-1].astype('f8')
        j=int(np.abs(dx).argmax())
        result.update(change_n=int(np.count_nonzero(dx)),max_abs_step=float(abs(dx[j])),
            first_max_step_time=wall(ts[t[j]]) if dx[j] else None,signed_step_at_max=float(dx[j]))
    return {prefix+'_'+k:v for k,v in result.items()}

def distributions(parts,y,tau,cols,g):
    output=[];hourly=[]
    for name,b in parts.items():
        normal=name=='normal';raw=b['raw'];n=len(raw)
        x=b['x'][b['rows']];z=b['scaled'];r=b['r'];ts=b['time'];files=b['file']
        adj=np.r_[False,(files[1:]==files[:-1])&(np.diff(ts)==1)]
        if normal:
            cohorts={'A':np.arange(n)<n//2,'B':np.arange(n)>=n//2}
            adj[n//2]=False
        else:
            cohorts={'Test_normal':y==0,'FP':(y==0)&(raw>tau),'TN':(y==0)&(raw<=tau),
                     'Test_attack':y==1,'TP':(y==1)&(raw>tau),'Test_all':np.ones(n,bool)}
        stage=r[:,g==2].mean(axis=1,dtype='f8')
        def collect(dest,seg,cohort,ids,hour,den):
            names=[*cols,'P2'] if hour is None else [c for i,c in enumerate(cols) if c in ('AIT201','AIT402','AIT501') or g[i]==2]+['P2']
            base=dict(dataset='swat',source=name,segment=seg,cohort=cohort,n=len(ids),segment_or_hour_n=den,
                hour=hour,first=wall(ts[ids[0]]) if len(ids) else None,last=wall(ts[ids[-1]]) if len(ids) else None,
                over_threshold_n=int(np.sum(raw[ids]>tau)))
            for unit in names:
                if unit=='P2':
                    # No average of original engineering magnitudes across dissimilar instruments.
                    rec=dict(kind='stage_mean',stage='P2',unit='P2',**stats(stage,ids,ts,adj,'abs_error'))
                else:
                    i=cols.index(unit)
                    rec=dict(kind='channel',stage='P'+str(g[i]),unit=unit,**stats(x[:,i],ids,ts,adj,'physical'),
                             **stats(z[:,i],ids,ts,adj,'standardized'),**stats(r[:,i],ids,ts,adj,'abs_error'))
                dest.append(dict(**base,**rec))
        for seg in (['Normal_v1'] if normal else ['all',1,2]):
            mask=np.ones(n,bool) if seg in ('all','Normal_v1') else files==seg
            for cohort,v in cohorts.items():
                collect(output,seg,cohort,np.flatnonzero(mask&v),None,int(mask.sum()))
            if seg=='all':continue
            idx=np.flatnonzero(mask)
            for ids in np.split(idx,np.flatnonzero(np.diff(ts[idx]//3600)!=0)+1):
                hour=wall(ts[ids[0]]//3600*3600)
                for cohort,v in cohorts.items():
                    collect(hourly,seg,cohort,ids[v[ids]],hour,len(ids))
    return output,hourly

def evaluate(y):
    fr,bd,cols,g,_,_,_,_,parts=_read()
    tau=fr['thresholds']['R_raw']['value'];b=parts['attack'];score=b['raw'];alarm=score>tau
    y=np.asarray(y)
    req((len(score),int((y==0).sum()),int(((y==0)&alarm).sum()),int(((y==1)&alarm).sum()))==(449793,395172,282586,50087),'B1 original counts')
    groups=[('channel',c,[i]) for i,c in enumerate(cols)]+[('stage','P'+str(j),np.flatnonzero(g==j)) for j in range(1,7)]
    groups.append(('union','P2/P4/P5',np.flatnonzero(np.isin(g,[2,4,5]))))
    result,k,edge,direct=attr(b['r'],score,tau,groups,y,b['file'],b['time'],b['rows'])
    ev=event_direct(bd['events'],alarm,direct,b['time'])
    data,hours=distributions(parts,y,tau,cols,g)
    req(len(ev)==36 and len(result)==58*3*4,'B1 all units')
    for group in ('FP','TP','Test_normal','Test_attack'):
        req(sum(x['n'] for x in hours if x['unit']=='AIT201' and x['cohort']==group)==
            next(x['n'] for x in k if x['cohort']==group and x['segment']=='all'),'hourly partitions')
    table('swat_attribution.csv',result)
    table('swat_min_columns.csv',k)
    table('swat_direct_events.csv',ev)
    table('swat_distributions.csv',data)
    table('swat_hourly.csv',hours)
    if edge:table('swat_rounding_boundaries.csv',edge)
    return dict(tau=tau,history=fr['history']['RAW_REC'],threshold_disagreements=len(edge),
           max_complement_discrepancy=max(x['max_abs_sub_vs_complement'] or 0 for x in result),
           lost_event_ids=[x['event_id'] for x in ev if x['lost_event']],lost_points_by_events=sum(x['lost_alarms'] for x in ev),
           key_units=[x for x in result if x['segment']=='all' and x['unit'] in ('AIT201','P2','P2/P4/P5')],
           min_columns=[x for x in k if x['segment']=='all'],
           units='Raw at S1 float32 precision. P2 mean absolute standardized error; individual physical channels listed separately.',
           hourly='Naive calendar hour by source segment. Changes compare to previous consecutive second including hour boundary, never across A/B or test gap; cohort selects current point.',
           subtraction='R native minus float64 sum(group)/51. Independent sum(other)/51 checked pointwise; no re-thresholding. Direct contributions only.')
