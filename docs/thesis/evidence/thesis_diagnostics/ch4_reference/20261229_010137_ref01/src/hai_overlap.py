"""CH4-REF-01 A1/A2. Membership is fixed before attack labels are read."""
from refcommon import *
from itertools import combinations
import csv, gzip
from pathlib import Path
import json
import numpy as np
import pandas as pd

DATA=R/'dataset/hai/hai-21.03'
AUD=O/'thesis_hai21_a0_audit'
TRA=[f'train{i}.csv.gz' for i in range(1,4)]
TST=[f'test{i}.csv.gz' for i in range(1,6)]
LABELS=['attack','attack_P1','attack_P2','attack_P3']
def stamp(x):return str(np.datetime64(int(x),'s')).replace('T',' ')
def runs(ix):
    ids=np.flatnonzero(ix)
    if not len(ids):return []
    breaks=np.where(np.diff(ids)!=1)[0]
    return list(zip(ids[np.r_[0,breaks+1]].tolist(),ids[np.r_[breaks,len(ids)-1]].tolist()))

def purge(flag,k=64):
    """Any contact in the last k rows, including the endpoint. Per clip."""
    c=np.r_[0,np.cumsum(flag,dtype='i8')]
    return c[k:]>c[:-k]

def whole(shared,dev,block,k=64):
    """All rows in the same contiguous development segment, in order."""
    if len(shared)<k:return np.zeros(0,bool)
    adjacent=shared[1:] & shared[:-1] & (np.diff(dev)==1) & (np.diff(block)==0)
    length=np.arange(len(shared))-np.maximum.accumulate(np.where(np.r_[True,~adjacent],np.arange(len(shared)),0))+1
    return (shared & (length>=k))[k-1:]

def window_masks(time,shared,contacts,pairs,k=64):
    """Split before timestamp discontinuities. Verify via a separate explicit sliding-window construction."""
    n=len(time)
    ex=np.zeros(n,bool);bad=ex.copy();clock=ex.copy();ok=ex.copy()
    cuts=np.r_[0,np.flatnonzero(np.diff(time)!=1)+1,n]
    sl=np.lib.stride_tricks.sliding_window_view
    for a,b in zip(cuts[:-1],cuts[1:]):
        if b-a<k:continue
        cand=slice(a+k-1,b)
        ok[cand]=True
        for out,arr in ((bad,shared),(clock,contacts)):
            out[cand]=purge(arr[a:b],k)
            req(np.array_equal(out[cand],sl(arr[a:b],k).any(1)),'row membership verification')
        direct=np.zeros(b-a-k+1,bool)
        for match,index,seg in pairs:
            m,i,g=match[a:b],index[a:b],seg[a:b]
            ex[cand]|=whole(m,i,g,k)
            direct|=sl(m,k).all(1)&(np.diff(sl(i,k),axis=1)==1).all(1)&(np.ptp(sl(g,k),axis=1)==0)
        req(np.array_equal(ex[cand],direct),'exact64 direct verification')
    req(np.all(~ex|bad) and np.all(~bad|clock),'nested contact')
    return dict(FULL=ok,EXACT64=ok & ~ex,PURGED64=ok & ~bad,TIME64=ok & ~clock)

def compare(lt,rt,lx,rx):
    """Compare only unique common clocks. Do not assign rows when either key is ambiguous."""
    times,u,v=np.intersect1d(lt,rt,assume_unique=False,return_indices=True)
    amb=pd.Index(lt).duplicated(keep=False)[u] | pd.Index(rt).duplicated(keep=False)[v]
    count=np.full(len(u),-1,int)
    valid=~amb
    a,b=lx[u[valid]],rx[v[valid]]
    missing=~(np.isfinite(a)&np.isfinite(b)).all(1)
    count[valid]=((a==b)&np.isfinite(a)&np.isfinite(b)).sum(1)
    kind=np.full(len(u),'AMBIGUOUS',dtype='U16')
    kind[valid]=np.where(missing,'MISSING',np.where(count[valid]==lx.shape[1],'EXACT','DIFFERENT'))
    return times,u,v,kind,count

def uses(name,n):
    """Each category is a row's endpoint role. Window inputs can also serve later endpoints."""
    if name in TST:
        return np.where(np.arange(n)<63,'Test_context','Test_endpoint'),np.zeros(n,'i1')
    b=int(.8*n);disc=int(.8*b);mid=b+(n-b)//2
    cut=b+63+(n-b-63)//2
    idx=np.arange(n)
    role=np.where(idx<b,np.where(idx<disc,'Train_DiscoveryFit','Train_DiscoverySelect'),
                  np.where(idx<b+63,'Validation_REC_context',np.where(idx<cut,'Validation_A','Validation_B')))
    # Gate halves split *raw* rows, unlike A/B after the 63-point alignment.
    part=np.where(idx<b,'',np.where(idx<mid,'_gate1','_gate2'))
    return np.char.add(role,part),(idx>=b).astype('i1')

def usage_ranges(name,t):
    n=len(t);b=int(.8*n);di=int(.8*b);h=b+(n-b)//2;c=b+63+(n-b-63)//2
    out=[]
    def add(topic,i,j,lag,ref):
        out.append(dict(file=name,usage=topic,raw_start=i,raw_end_inclusive=j-1,raw_n=j-i,
            from_time=stamp(t[i]),to_time=stamp(t[j-1]),first_endpoint=i+lag,endpoint_n=j-i-lag,source=ref))
    add('变量类型和非常量元数据（八文件共同统计，不读取攻击标签作为特征）',0,n,0,'audit_hai21_a0.py:134-235 → run_hai21_final_unified.py:156-165')
    if name in TRA:
        add('StandardScaler 全训练前缀',0,b,0,'run_hai21_final_unified.py:133-145')
        add('R0 训练',0,b,63,'run_hai21_b1_real.py:349-382')
        add('R0 选模和早停，原 REC 阈值',b,n,63,'run_hai21_b1_real.py:372-386')
        for what,i,j in [('发现期岭回归拟合',0,di),('发现期技能门控',di,b),('最终岭回归拟合',0,b),
                         ('完整验证技能门控，逐目标稳健中心和尺度，S3 原阈值',b,n),('稳定性与技能门控前半',b,h),('稳定性与技能门控后半',h,n)]:
            add(what,i,j,30,'run_hai21_final_unified.py:146-215,252-262')
        add('S2 正常参考与原阈值',b,n,30,'P0-R/src/recover.py:113-155')
        add('同端点 A 校准参考及限幅上限',b,c,63,'CH4-FEAS-01/src/scores.py:keyplan + ab')
        add('同端点 B 阈值（包括 A 末尾 63 个上下文输入）',c-63,n,63,'CH4-FEAS-01/src/scores.py:keyplan + ab')
    else:
        add('测试端点（未改原划分）',0,n,63,'run_hai21_final_unified.py:275-297')
    return out

def plot(parts,overlaps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch
    parts=sorted(parts,key=lambda p:p['start'])
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    colors={'Train':'#235983','Validation':'#419e9f','Test':'#dca247'}
    for i,item in enumerate(parts):
        start=pd.Timestamp(item['start'])
        ax.barh(i,(item['n']/86400),left=mdates.date2num(start),color=colors[item['part']],height=.64)
        for x in overlaps:
            if x['class_']!='EXACT' or x['family']!='development_test':continue
            if item['file'] not in [x['left'],x['right']]:continue
            l=max(pd.Timestamp(x['start']),start)
            r=min(pd.Timestamp(x['end']),pd.Timestamp(item['end']))
            if l<=r:ax.plot([l,r],[i,i],lw=4,c='#ae3648',marker='o',ms=3,solid_capstyle='butt')
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.set_yticks(range(len(parts)),[p['file'].split('.')[0]+' / '+p['part'] for p in parts])
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    ax.set_title('HAI 21.03    |    Raw file chronology and shared rows',loc='left',fontweight='bold')
    ax.set_xlabel('Source clock in 2020, month-day  ·  one row per second  ·  '+TAG)
    ax.legend(handles=[Patch(facecolor=v,label=k) for k,v in colors.items()]+[Patch(facecolor='#ae3648',label='shared with other split')],loc='upper right')
    fig.savefig(D/'figures/hai_chronology.png',dpi=170);plt.close(fig)

def write_npz(dest,payload):
    # Serialize the field called 'file' as a real NPY member without conflicting with np.savez(file=).
    import zipfile
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_STORED) as z:
        for k,a in payload.items():
            with z.open(k+'.npy','w') as stream:np.save(stream,a,allow_pickle=False)
    with np.load(dest,allow_pickle=False) as z:
        req(set(payload)==set(z.files) and all(np.array_equal(z[k],a) for k,a in payload.items()),'readback '+dest.name)

def prepare():
    info=js(F/'normal_freeze.json')['datasets']['hai']
    cols=info['map']['columns']
    req(len(cols)==len(set(cols))==79 and pd.read_csv(AUD/'variable_schema.csv').column_name.tolist()==cols,'79 variable order')
    known=pd.read_csv(AUD/'file_manifest.csv',usecols=['file','rows','start_timestamp','end_timestamp','nominal_sampling_interval_seconds','sha256']).set_index('file')
    req(set(known.index)==set(TRA+TST),'HAI file names')
    T={};X={};U={};S={}
    inventory=[];chron=[];usage=[]
    for name in TRA+TST:
        p=DATA/name;h=sha(p);z=known.loc[name]
        req(h==z.sha256,'A0 source hash '+name)
        with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
            req(next(csv.reader(f))==['time',*cols,*LABELS],'header '+name)
        n=int(z.rows)
        t=T[name]=np.empty(n,dtype='i8')
        x=X[name]=np.empty((n,len(cols)),dtype='f8')
        i=0
        for chunk in pd.read_csv(p,usecols=['time',*cols],chunksize=50000,float_precision='round_trip'):
            req(chunk.columns.tolist()==['time',*cols],'feature schema')
            j=i+len(chunk)
            t[i:j]=pd.to_datetime(chunk['time'],format='%Y-%m-%d %H:%M:%S',errors='raise').to_numpy(dtype='datetime64[s]').astype('i8')
            x[i:j]=chunk.iloc[:,1:].to_numpy(dtype='f8');i=j
        req(i==n and stamp(t[0])==z.start_timestamp and stamp(t[-1])==z.end_timestamp,'raw time range')
        diff=np.diff(t);freq=int(np.median(diff));req(freq==z.nominal_sampling_interval_seconds==1,'cadence')
        U[name],S[name]=uses(name,n)
        dup=pd.Index(t).duplicated(keep=False)
        inventory.append(dict(version='HAI 21.03',file=name,sha256=h,n=n,start=stamp(t[0]),end=stamp(t[-1]),interval_s=freq,
            duplicates_within_file=int(dup.sum()),duplicate_seconds=int(len(np.unique(t[dup]))),nonsecond_steps=int((diff!=1).sum()),
            nonfinite_cells=int((~np.isfinite(x)).sum()),variable_order=cols))
        usage.extend(usage_ranges(name,t))
        b=int(.8*n)
        for part,i,j in ([('Train',0,b),('Validation',b,n)] if name in TRA else [('Test',0,n)]):
            chron.append(dict(file=name,part=part,start=stamp(t[i]),end=stamp(t[j-1]),raw_start=i,raw_end=j-1,n=j-i))
    checks=[];intervals=[];details=[]
    share={f:np.zeros(len(T[f]),bool) for f in TST}
    contact={f:s.copy() for f,s in share.items()}
    pairs={f:[] for f in TST}
    uncertain=False
    for l,r in combinations(TRA+TST,2):
        family='within_test' if l in TST else ('within_train' if r in TRA else 'development_test')
        time,a,b,kind,count=compare(T[l],T[r],X[l],X[r])
        base=dict(family=family,left=l,right=r)
        tally={x.lower():int((kind==x).sum()) for x in ['EXACT','DIFFERENT','MISSING','AMBIGUOUS']}
        checks.append(dict(**base,common_times=len(time),**tally))
        if family=='development_test':
            accepted=kind=='EXACT'
            uncertain|=bool((~accepted).any())
            ii=np.full(len(T[r]),-1,dtype='i8');seg=np.full(len(ii),-1,'i1')
            ii[b[accepted]]=a[accepted];seg[b[accepted]]=S[l][a[accepted]]
            pairs[r].append((ii>=0,ii,seg))
            share[r]|=ii>=0
            contact[r]|=np.isin(T[r],time)
        if not len(time):
            intervals.append(dict(**base,class_='NONE',n=0))
            continue
        amb=kind=='AMBIGUOUS'
        # A repeated timestamp is a set on each side, never a paired row.
        for key in time[amb]:
            lr=np.flatnonzero(T[l]==key);rr=np.flatnonzero(T[r]==key)
            intervals.append(dict(**base,class_='AMBIGUOUS',n=1,start=stamp(key),end=stamp(key),
                          left_members=lr.tolist(),right_members=rr.tolist()))
        same_run=((np.diff(time)==1)&(np.diff(a)==1)&(np.diff(b)==1)&(np.diff(count)==0)
                  &(kind[:-1]==kind[1:])&(~amb[1:])&(~amb[:-1]))
        for names,ix in ((l,a),(r,b)):
            u=U[names][ix]
            same_run &= u[:-1]==u[1:]
        bounds=np.r_[0,np.flatnonzero(~same_run)+1,len(time)]
        for u,v in zip(bounds[:-1],bounds[1:]):
            if amb[u]:continue
            intervals.append(dict(**base,class_=str(kind[u]),n=int(v-u),start=stamp(time[u]),end=stamp(time[v-1]),
                left_usage=str(U[l][a[u]]),right_usage=str(U[r][b[u]]),left_start=int(a[u]),left_end=int(a[v-1]),
                right_start=int(b[u]),right_end=int(b[v-1]),equal_columns=int(count[u])))
        for j,name in enumerate(cols):
            x=X[l][a[~amb],j];y=X[r][b[~amb],j]
            finite=np.isfinite(x)&np.isfinite(y)
            details.append(dict(**base,column=name,matched_keys=len(x),equal=int(((x==y)&finite).sum()),
                        different=int(((x!=y)&finite).sum()),nonfinite=int((~finite).sum()),ambiguous=int(amb.sum())))
    X.clear()
    req(len(checks)==28 and sum(q['family']=='development_test' for q in checks)==15,'all combinations')
    forward=[]
    for tst in TST:
        a=T[tst]
        for row in chron:
            if row['part']=='Test':continue
            dev=T[row['file']][row['raw_start']:row['raw_end']+1]
            forward.append(dict(test=tst,develop=row['file'],part=row['part'],
                test_before_development_start=int(np.sum(a<dev[0])),test_before_development_end=int(np.sum(a<dev[-1])),
                starts_after_test_ends=bool(dev[0]>a[-1]),ends_after_test_ends=bool(dev[-1]>a[-1])))
    # Directly verify masks and all three Normal split keys against the stored arrays.
    with np.load(F/'cache/hai_normal.npz') as ns:
        key=ns['key'];valid_a=ns['a'];valid_b=ns['b']
        isA=np.zeros(len(key),bool);isB=isA.copy()
        isA[valid_a]=True;isB[valid_b]=True
        req(np.all(isA ^ isB),'A/B partition')
        for i,f in enumerate(TRA):
            loc=np.flatnonzero(key[:,0]==i)
            idx=np.arange(int(.8*len(T[f]))+63,len(T[f]))
            req(np.array_equal(key[loc,1],idx) and np.array_equal(ns['time'][loc],T[f][idx]),'Normal endpoint alignment '+f)
            req(np.array_equal(isA[loc],np.arange(len(idx))<len(idx)//2),'Normal A partition')
    with np.load(F/'cache/hai_verified.npz') as old: keys={k:old[k] for k in ('file','idx','time')}
    masks={k:[] for k in ['FULL','EXACT64','PURGED64']+(['TIME64'] if uncertain else [])}
    raw={k:[] for k in ['file','idx','time','shared','time_contact']}
    ledger=[];rows={};checkA=checkB=0
    for i,f in enumerate(TST,1):
        t=T[f];mm=window_masks(t,share[f],contact[f],pairs[f])
        vals=[np.full(len(t),i,'i8'),np.arange(len(t)),t,share[f],contact[f]]
        for k,v in zip(raw,vals):raw[k].append(v)
        loc=np.flatnonzero(keys['file']==i)
        ix=np.flatnonzero(mm['FULL'])
        req(np.array_equal(ix,keys['idx'][loc]) and np.array_equal(t[ix],keys['time'][loc]),'test endpoint alignment '+f)
        for k in masks:masks[k].append(mm[k][ix])
        for k in ('EXACT64','PURGED64'):
            for u,v in runs(mm['FULL'] & ~mm[k]):
                ledger.append(dict(file=f,mask=k,raw_first=u,raw_last=v,start=stamp(t[u]),end=stamp(t[v]),n=v-u+1))
        exact=mm['FULL'] & ~mm['EXACT64']
        coveredA=exact.copy()&False;coveredB=coveredA.copy()
        for nm,(match,index,segment) in zip(TRA,pairs[f]):
            if not np.any(match):continue
            hit=exact&match
            coveredA[hit]|=np.char.startswith(U[nm][index[hit]],'Validation_A')
            coveredB[hit]|=np.char.startswith(U[nm][index[hit]],'Validation_B')
        checkA+=int(coveredA.sum());checkB+=int(coveredB.sum())
        first=np.flatnonzero(mm['PURGED64'])
        rows[f]=dict(shared_raw=int(share[f].sum()),timestamp_common=int(contact[f].sum()),
            exact=int(exact.sum()),partial=int((mm['EXACT64']&~mm['PURGED64']).sum()),
            purged=int((mm['FULL']&~mm['PURGED64']).sum()),exact_A=int(coveredA.sum()),exact_B=int(coveredB.sum()),
            first_retained_start=stamp(t[first[0]-63]) if len(first) else None,
            first_retained_endpoint=stamp(t[first[0]]) if len(first) else None)
    masks={k:np.concatenate(v) for k,v in masks.items()}
    raw={k:np.concatenate(v) for k,v in raw.items()}
    req(np.all(np.diff(keys['file'])>=0) and len(keys['file'])==401690 and masks['FULL'].all(),'verified file order')
    req(np.all(np.isin(keys['file'],np.arange(1,6))),'file identity')
    table('hai_sources.csv',inventory)
    table('hai_partitions.csv',sorted(chron,key=lambda x:x['start']))
    table('hai_development.csv',usage)
    table('hai_chronology.csv',forward)
    table('hai_pair_scan.csv',checks)
    table('hai_matching_columns.csv',details)
    table('hai_removed_intervals.csv',ledger)
    save('cache/hai_intervals.json',intervals=intervals)
    write_npz(C/'hai_masks.npz',{**keys,**masks})
    write_npz(C/'hai_shared_rows.npz',raw)
    plot(chron,intervals)
    earlier={f:[r['develop']+'/'+r['part'] for r in forward if r['test']==f and r['ends_after_test_ends']] for f in TST}
    return dict(files=rows,mask_sha256=sha(C/'hai_masks.npz'),raw_contact_sha256=sha(C/'hai_shared_rows.npz'),
         overlap_sha256=sha(C/'hai_intervals.json'),masks={k:int(v.sum()) for k,v in masks.items()},normal_A=checkA,normal_B=checkB,
         common=[x for x in checks if x['common_times']],later_development=earlier,time_sensitivity=uncertain,
         ambiguity_within_files=sum(r['duplicates_within_file'] for r in inventory),all_pairs=len(checks),exact64_checked_by_windows=True,
         schema_limitation='A0 type/nonconstant metadata use unique values from all eight files; no claim of globally test-independent schema.')

def evaluate(y):
    labels={}
    for f in TRA+TST:
        v=pd.read_csv(DATA/f,usecols=['attack'])['attack'].to_numpy()
        req(np.isin(v,[0,1]).all(),'raw attack domain')
        labels[f]=v.astype('i1')
    lst=js(C/'hai_intervals.json')['intervals']
    for row in lst:
        for side in ['left','right']:
            if row['n']==0:ids=[]
            elif row['class_']=='AMBIGUOUS':ids=row[side+'_members']
            else:ids=slice(row[side+'_start'],row[side+'_end']+1)
            v=labels[row[side]][ids]
            row[side+'_attack']=int(v.sum());row[side+'_normal']=int(len(v)-v.sum())
    with np.load(C/'hai_masks.npz') as z:
        file,idx,time=z['file'],z['idx'],z['time']
        masks={k:z[k] for k in z.files if k not in ('file','idx','time')}
    for i,n in enumerate(TST,1):
        m=file==i
        req(np.array_equal(y[m],labels[n][idx[m]]),'frozen labels '+n)
    counts=[]
    for k,keep in masks.items():
        for i,name in enumerate(['all']+TST):
            m=(file==i) if i else np.ones(len(y),bool)
            inside=m&keep;outside=m&~keep
            pred=np.r_[False,inside[1:]&inside[:-1]&(np.diff(file)==0)&(np.diff(time)==1)&(np.diff(idx)==1)]
            counts.append(dict(dataset='HAI21',file=name,mask=k,full=int(m.sum()),retained=int(inside.sum()),dropped=int(outside.sum()),
                positives=int(y[inside].sum()),negatives=int((y[inside]==0).sum()),dropped_positive=int(y[outside].sum()),
                dropped_negative=int((y[outside]==0).sum()),with_previous=int(pred.sum()),without_previous=int((inside&~pred).sum())))
    table('overlap.csv',lst);table('mask_counts.csv',counts)
    return dict(summary=[x for x in counts if x['file']=='all'],shared_intervals=[x for x in lst if x['n']])
