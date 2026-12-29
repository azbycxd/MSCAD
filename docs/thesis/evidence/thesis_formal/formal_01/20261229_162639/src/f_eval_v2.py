"""Read-only evaluation. No model, calibration or score generation in this module."""
from fm import *
from sklearn.metrics import average_precision_score,roc_auc_score
from fractions import Fraction
import pandas as pd
from collections import defaultdict
def strids(items):return ' '.join(sorted(items,key=lambda x:int(x) if x.isdigit() else x))
def arrhash(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def needed(t,**kw):
    hits=[v for v in t if all(str(v[k])==str(x) for k,x in kw.items())]
    assert len(hits)==1,(kw,len(hits))
    return hits[0]
def num(x,y):return x/y if y else 'NA'
def raw_time(stamp):return int(np.datetime64(stamp,'s').astype('i8'))
def truth(d):
    # Isolated official label reader, only called when blind files are verified.
    cfg=proto()
    info=js(mn/f'fd_{d}_binding.json')
    key=load(cache/f'{d}_T_keys.npz')
    expected=js(F/f'{d}_binding.json')
    index=np.flatnonzero(key['local']>=67)
    if d=='hai':
        vals=[];secs=[]
        for k in range(1,6):
            path=P/f'dataset/hai/hai-21.03/test{k}.csv.gz'
            assert sha(path)==cfg['inputs'][proj(path)]
            x=pd.read_csv(path,usecols=['time','attack'])
            assert x.attack.isin([0,1]).all() and len(x)==fc.T_ROWS[d][k-1]
            ii=key['row'][key['seg']==k]
            vals.append(x.attack.to_numpy()[ii]);secs.append(pd.to_datetime(x.time,format='%Y-%m-%d %H:%M:%S').to_numpy(dtype='datetime64[s]').astype(np.int64)[ii])
        raw=np.concatenate(vals);assert np.array_equal(np.concatenate(secs),key['sec'])
        src=rows(P/'outputs/thesis_hai21_a0_audit/attack_events_50.csv')
        official=[(q['event_id'],raw_time(q['start']),raw_time(q['end'])) for q in src]
    else:
        base=P/'outputs/thesis_midterm_s1/cache'
        meta=js(base/'cache_manifest.json')
        assert meta['label_mapping']=={'Normal':0,'Attack':1,'A ttack':1}
        assert js(P/'outputs/thesis_t25_swat2015_protocol/point_label_policy.json')['mapping_mode']=='exact_only_no_strip_no_casefold_no_fallback'
        raw=np.load(base/'attack_v0_labels.npy',allow_pickle=False)
        assert raw.shape==(449919,) and np.isin(raw,[0,1]).all() and raw.sum()==54621
        assert np.array_equal(np.load(base/'attack_v0_timestamps.npy',allow_pickle=False),key['sec'])
        src=rows(P/'outputs/thesis_t25_swat2015_protocol/canonical_attack_events.csv')
        official=[(q['event_id'],raw_time(q['canonical_start']),raw_time(q['canonical_end'])) for q in src if q['evaluable_physical_attack_interval']=='True']
    assert len(official)==len(expected['events'])==(50 if d=='hai' else 36)
    assert len(raw)==len(key['sec']) and np.all(np.diff(key['sec'])>0)
    # Verify previous labels through their timestamps, never use prior masks as the evaluation timeline.
    with np.load(V/f'shared_predictions_{d}.npz',allow_pickle=False) as z:
        s=z['timestamp'];q=z['label']
        assert arrhash(q)==expected['keys']['label']['sha256'] and np.array_equal(z['raw_label'],q)
        assert arrhash(s)==expected['keys']['timestamp']['sha256']
        old=key['local']>=63
        ix=np.searchsorted(s,key['sec'][old])
        assert np.array_equal(s[ix],key['sec'][old]) and np.array_equal(q[ix],raw[old])
    interval=[]
    for i,a,b in official:
        chk=needed(expected['events'],id=i)
        assert (a,b)==(chk['onset'],chk['offset']),(d,i)
        interval.append(('official',i,a,b,bool(chk['high'])))
    if d=='swat':
        assert official[7][0] in ('10','11')
        m={i:(a,b) for i,a,b in official}
        assert m['10'][1]==m['11'][0] and m['27'][1]+1==m['28'][0]
        physical=fc.spans(raw.astype(bool))
        assert len(physical)==35
        for j,(a,b) in enumerate(physical,1):
            assert key['seg'][a]==key['seg'][b-1]
            interval.append(('physical',f'P{j:02}',int(key['sec'][a]),int(key['sec'][b-1]),False))
    else:assert sum(e[-1] for e in interval)==19
    y=raw[index].astype(bool);kk={k:key[k][index] for k in ('seg','row','sec')}
    assert y.sum()==raw.sum()==(8947 if d=='hai' else 54621)
    sec=kk['sec'];idx=np.arange(len(sec))
    reset=np.r_[True,(np.diff(sec)!=1)|(np.diff(kk['seg'])!=0)|(np.diff(kk['row'])!=1)]
    assert reset.sum()==len(fc.test_spans(d))
    blocked=np.maximum.accumulate(np.where(reset|np.r_[False,y[:-1]],idx,0))
    catalog=[]
    for group,i,a,b,high in interval:
        lo,hi=map(int,np.searchsorted(sec,[a,b+1]));n=hi-lo;pre=max(lo-n,int(blocked[lo])) if n else lo
        if n:
            assert kk['seg'][lo]==kk['seg'][hi-1] and not y[pre:lo].any() and int(sec[hi-1])-int(sec[lo])+1==n
        catalog.append(dict(event_type=group,event_id=i,onset=a,offset=b,high19=high,start=lo,stop=hi,n=n,pre_start=pre,pre_n=lo-pre))
    return y,kk,catalog
def events(catalog,kk,flag,meta):
    out=[]
    for v in catalog:
        a,b,n,p=[v[x] for x in ['start','stop','n','pre_start']]
        part=flag[a:b];k=int(part.sum());u=int(part[n//2:].sum());j=int(flag[p:a].sum())
        info=fc.event_counts(part)
        assert not n or (info['hit']==(10*k>=n) and info['coverage']==k/n)
        out.append(dict(**meta,**v,alarms=k,hit=info['hit'] if n else 'NA',coverage=num(k,n),second_n=n-n//2,second_alarms=u,second_coverage=num(u,n-n//2),
           first_delay_s=int(kk['sec'][a+np.argmax(part)])-v['onset'] if k else 'NA',
           pre_alarms=j if p<a else 'NA',pre_rate=num(j,a-p),pre_last=bool(flag[a-1]) if p<a else 'NA',cross_boundary=bool(flag[a-1]&flag[a]) if p<a else 'NA',pre_all=bool(j==a-p) if p<a else 'NA'))
    return out
def hits(e):return {v['event_id'] for v in e if v['n'] and v['hit']}
def evmean(e,second=False):
    u='second_alarms' if second else 'alarms';v='second_n' if second else 'n'
    arr=[Fraction(x[u],x[v]) for x in e if x[v]]
    return float(sum(arr)/len(arr)) if arr else 'NA'
def efields(e):
    real=[r for r in e if r['n']]
    hh=hits(real);miss={r['event_id'] for r in real}-hh
    assert len(hh)+len(miss)==len(real)
    return dict(hits=len(hh),valid_events=len(real),total_events=len(e),hit_ids=strids(hh),missed_ids=strids(miss),empty_ids=strids([v['event_id'] for v in e if not v['n']]),
                coverage=evmean(e),second_coverage=evmean(e,True),median_coverage=float(np.median([v['coverage'] for v in real])) if real else 'NA')
def rates(y,f,score=None):
    tp=int((y&f).sum());fp=int((~y&f).sum());tn=int((~f&~y).sum());fn=int((~f&y).sum())
    assert tp+fp+tn+fn==len(y) and tp+fn==int(y.sum()) and tp+fp==int(f.sum())
    m=dict(n=len(y),positive=int(y.sum()),negative=int((~y).sum()),TP=tp,FP=fp,TN=tn,FN=fn,precision=num(tp,tp+fp),recall=num(tp,tp+fn),F1=num(2*tp,2*tp+fp+fn),FPR=num(fp,fp+tn))
    if score is not None:
        m.update(AP=average_precision_score(y,score),AUROC=roc_auc_score(y,score))
    return m
def compare_rows(meta,l,r,mets,book,flags,y):
    lm,rm=mets[l],mets[r]
    pv=dict(**meta,left=l,right=r,left_score_sha=lm.get('score_sha256'),right_score_sha=rm.get('score_sha256'))
    added=flags[l]&~flags[r];lost=flags[r]&~flags[l]
    for k,z in [('added',added),('removed',lost)]:
        pv[k+'_TP']=int((z&y).sum());pv[k+'_FP']=int((z&~y).sum())
    for k in ('AP','AUROC','precision','recall','F1','FPR','TP','FP','TN','FN','hits','coverage','second_coverage'):
        if k in lm and k in rm:pv['delta_'+k]=lm[k]-rm[k] if 'NA' not in (lm[k],rm[k]) else 'NA'
    h1,h2=hits(book[l]),hits(book[r])
    pv.update(retained=len(h1&h2),new_ids=strids(h1-h2),lost_ids=strids(h2-h1))
    assert pv['delta_TP']==pv['added_TP']-pv['removed_TP'] and pv['delta_FP']==pv['added_FP']-pv['removed_FP']
    return pv
def threshold_rows(d,phase):
    rr=[]
    for k in ('fn_thresholds.csv','fd_thresholds.csv'):
        rr.extend([r for r in rows(tb/k) if r['dataset']==d and (phase=='P1' or str(r['seed'])=='1')])
    for f in sorted(mn.glob(d+'_stage_s*_lock.json')):
        if '_w16_' in f.name or (phase=='P0' and f.name!=d+'_stage_s1_lock.json'):continue
        rr.extend(js(f)['thresholds'])
    if phase=='P1':rr.extend(js(mn/f'{d}_quantiles.json')['thresholds'])
    return rr
def cells(phase):
    if phase=='P0':return [(m,1) for m in p0]
    return [(m,seed) for seed in [42,43] for m in rep]+[(k,1) for k in ['STAGE_W8','STAGE_W32','STAGE_Q985','STAGE_Q995']]
def seal_scores(phase):
    cfg=proto()
    pins=[R/'protocol.json',Path(__file__),mn/'key_lock.json']
    for d in dslist:
        if phase=='P0':pins.extend([cache/f'{d}_fixed.npz',mn/f'{d}_STAGE_1_pass.json',mn/f'fd_{d}_score_lock.json'])
        for m,s in cells(phase):
            pin=sc/f'{d}_{m}_{s}.npz';pins.append(pin)
            assert pin.exists(),pin
        assert len([r for r in threshold_rows(d,phase) if (r['method'],int(r['seed'])) in cells(phase)])==len(cells(phase))
    names=ha(pins)
    f=mn/(phase+'_blind.json')
    if not f.exists():dump(f,dict(at=time0(),run_id=ID,files=names,label_access=False))
    else:validate(js(f)['files'])
    print('sealed',phase,len(pins),flush=True)
def run_dataset(d,phase):
    flagset=js(mn/(phase+'_blind.json'))
    paths=[sc/f'{d}_{m}_{s}.npz' for m,s in cells(phase)]
    for path in paths:assert sha(path)==flagset['files'][proj(path)]
    ts=threshold_rows(d,phase)
    y,kk,ev=truth(d);dd=defaultdict(list)
    onset=next((e for e in ev if e['event_type']=='official' and e['event_id']=='28'),None)
    masks={'ALL':np.ones(len(y),bool)}
    if onset:
        keep=masks['ALL'].copy();keep[onset['start']:onset['stop']]=False
        assert int((~keep).sum())==34209 and y[~keep].all()
        masks['NO28']=keep
    records={}
    def summarize(name,s,v,raw_score,sha0,thr,locked=False):
        info=dict(nature=TAG,run_id=ID,dataset=d,method=name,seed=s,score_sha256=sha0)
        ledger=events(ev,kk,v,info)
        off=[r for r in ledger if r['event_type']=='official']
        dd['fixed_events' if locked else 'events'].extend(ledger)
        if not locked:
            other=[r for r in ledger if (r['high19'] if d=='hai' else r['event_type']=='physical')]
            assert len(other)==(19 if d=='hai' else 35)
            dd['secondary_events'].append(dict(info,subset='HIGH19' if d=='hai' else 'PHYSICAL35',**efields(other)))
        for mask,idx in masks.items():
            el=[r for r in off if mask=='ALL' or r['event_id']!='28']
            assert all(np.all(idx[e['start']:e['stop']]) for e in el)
            measure=rates(y[idx],v[idx],None if locked else raw_score[idx])
            rec=dict(info,mask=mask,**measure,**efields(el))
            if not locked:
                rec.update(tau=thr['tau'],b_rate=thr['b_rate'],b_gt=thr['b_gt'],b_eq=thr['b_eq'],n_b=thr['n_b'])
                dd['metrics' if mask=='ALL' else 'swat_no28'].append(rec)
            else:dd['locked'].append(rec)
            records[(s,mask,name)]=(rec,el,v[idx])
    for m,s in cells(phase):
        file=sc/f'{d}_{m}_{s}.npz'
        x=load(file);f=x['flag'];z=x['score'];th=needed(ts,method=m,seed=s)
        assert {'seg','row','sec','flag','score','tau'}==set(x),file
        fc.same_keys(tuple(x[k] for k in kk),tuple(kk.values()))
        assert np.isfinite(z).all() and z.shape==f.shape==y.shape and f.dtype==bool and np.array_equal(z>float(th['tau']),f),file
        assert float(x['tau'])==float(th['tau']) and int(th['n_b'])==fc.expected_counts(d)['B_common']
        th.update(score_sha256=sha(file),run_id=ID)
        dd['thresholds'].append(th)
        summarize(m,s,f,z,sha(file),th)
    if phase=='P0':
        path=cache/f'{d}_fixed.npz';locked=load(path)
        fc.same_keys(tuple(locked[k] for k in kk),tuple(kk.values()))
        assert np.array_equal(locked['stage'],records[(1,'ALL','STAGE')][2])
        # Original locked_effects checks jf but returns j (per-group matrix).
        # Apply the identical OR to its group columns. All other stored masks independently witness it.
        assert locked['j'].shape==(len(y),4 if d=='hai' else 6) and locked['j'].dtype==bool
        locked['j']=locked['j'].any(axis=1)
        assert np.array_equal(locked['j'],locked['j_only']|locked['both'])
        assert np.array_equal(locked['r'],locked['r_only']|locked['both'])
        assert np.array_equal(locked['r']&locked['j'],locked['both'])
        assert np.array_equal(locked['stage']&~locked['live'],locked['protection'])
        assert np.array_equal(locked['r']|locked['j'],locked['stage'])
        assert (locked['live']<=locked['stage']).all() and (locked['stage']<=locked['static']).all()
        for k in ('stage','r','j','live','static','r_only','j_only','both','protection'):
            summarize(k,1,locked[k],None,sha(path),None,True)
    for mask,idx in masks.items():
        def delta(s,l,r,kind):
            parts=[l,r]
            a,b,c=({k:records[s,mask,k][j] for k in parts} for j in range(3))
            return compare_rows(dict(nature=TAG,run_id=ID,seed=s,dataset=d,mask=mask,contrast=kind),l,r,a,b,c,y[idx])
        if phase=='P0':
            for left,right in contr:dd['ch4_pairs'].append(delta(1,left,right,'own_B'))
            for left,right in compare:dd['ch3_pairs'].append(delta(1,left,right,'own_B'))
            for right in main[:-1]:dd['baseline_pairs'].append(delta(1,'STAGE',right,'own_B'))
            for l,r,role in [('stage','live','protection'),('stage','j','r_only'),('stage','r','j_only'),('stage','static','correction')]:
                row=delta(1,l,r,role)
                if role!='correction':
                    area=records[1,mask,role][0]
                    assert row['removed_TP']==row['removed_FP']==0 and row['added_TP']==area['TP'] and row['added_FP']==area['FP'] and not row['lost_ids']
                dd['locked_pairs'].append(row)
            ms=records[1,mask,'stage'][1];hr=hits(records[1,mask,'r'][1]);hj=hits(records[1,mask,'j'][1])
            dd['locked_identity'].append(dict(nature=TAG,dataset=d,mask=mask,live_stage_raw_nested=True,route_union_exact=True,only_R_enables=strids(hits(ms)-hj),only_J_enables=strids(hits(ms)-hr),both_needed_to_hit=strids(hits(ms)-hr-hj),both_individually_hit=strids(hr&hj)))
        for seed in ([1] if phase=='P0' else [42,43]):
            for r in rep:
                if r!='STAGE':dd['seed_pairs'].append(delta(seed,'STAGE',r,'seed_pair'))
    for k,rs in dd.items():
        path=tb/f'{phase}_{d}_{k}.csv'
        if not path.exists():tab(path,rs)
        else:
            prev=rows(path)
            assert len(rs)==len(prev)
            for aa,bb in zip(rs,prev):
                for k0,v0 in aa.items():assert str(v0)==bb[k0],(k0,v0,bb[k0])
    print(phase,d,[(x['method'],round(x['AP'],5),round(x['F1'],5),x['FP'],x['hits']) for x in dd['metrics']],flush=True)
    sav=mn/f'{phase}_{d}_evaluated.json'
    if not sav.exists():dump(sav,dict(at=time0(),label_sha256=arrhash(y),support=arrhash(np.column_stack(list(kk.values()))),n=len(y),positive=int(y.sum()),program=sha(Path(__file__)),files=ha(tb.glob(f'{phase}_{d}_*.csv'))))
def merged(phase,k):
    return [row for d in dslist for row in rows(tb/f'{phase}_{d}_{k}.csv')]
def aggregate(phase):
    for d in dslist:validate(js(mn/f'{phase}_{d}_evaluated.json')['files'])
    for k in ('metrics','events','thresholds','secondary_events','seed_pairs','swat_no28'):
        whole=merged(phase,k) if k!='swat_no28' else rows(tb/f'{phase}_swat_swat_no28.csv')
        tab(tb/(phase+'_'+k+'.csv'),whole)
    if phase=='P0':
        full=merged('P0','metrics')
        for k,names in [('main',main),('ch3',dual),('ch4',stage)]:
            tab(tb/(k+'.csv'),[needed(full,dataset=d,method=m) for d in dslist for m in names])
        for k in ('baseline_pairs','ch4_pairs','ch3_pairs','locked','locked_pairs','locked_identity','fixed_events'):
            tab(tb/(k+'.csv'),merged('P0',k))
        tab(tb/'swat_no28_pairs.csv',[v for k in ('baseline_pairs','ch4_pairs','ch3_pairs','locked_pairs') for v in merged('P0',k) if v['mask']=='NO28'])
def run():
    phase=sys.argv[1]
    assert phase in ('P0','P1')
    fix=mn/f'{phase}_eval_adapter.json'
    if not fix.exists():dump(fix,dict(at=time0(),sha=sha(Path(__file__)),cause='fc.locked_effects uses jf internally but returns j matrix; restore jf via any(axis=1), no rescore or test adjustment',original=sha(R/'src/f_eval.py')))
    assert sha(Path(__file__))==js(fix)['sha']
    seal_scores(phase)
    validate(js(mn/'key_lock.json')['sha256'])
    for d in dslist:run_dataset(d,phase)
    aggregate(phase)
if __name__=='__main__':execute(run)
