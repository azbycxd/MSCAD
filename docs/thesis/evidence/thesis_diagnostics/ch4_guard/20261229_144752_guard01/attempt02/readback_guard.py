"""Verify exported CSV values against immutable labels, keys, masks, and events."""
from gbase import *
from fractions import Fraction
from sklearn.metrics import average_precision_score,roc_auc_score
def readback():
    check=read(R/'evaluation.json')
    scored();verify(check['tables']);gitcheck()
    assert check['script']==sha(R/'attempt02/evaluate_guard.py')
    times=[read(R/k)['at'] for k in ['protocol.json','normal_freeze.json','test_binding.json','scores_lock.json','attempt02/checks.json','evaluation.json']]
    assert times==sorted(times)
    ncheck=0;tot=0;extras={};pre_total=[]
    for d in dslist:
        pred=R/d/'pred';z=npz(pred/'keys.npz')
        with np.load(ce.C/f'{d}_scores.npz') as f,np.load(ce.uni(d)) as v:
            ids=f['endpoint'];y=v['label'][ids].astype(bool)
            eq(z['row'],v['local_index'][ids],'rows');eq(z['sec'],v['timestamp'][ids],'time')
        eq(arrsha(y),check['data'][d]['label_sha'],'frozen labels')
        intervals=read(ce.F/f'receipts/{d}_binding.json')['events']
        lk=npz(pred/'locked.npz');masks={};sets={};cov={}
        for name in (*g.ROWS,*g.LOCKED):
            ismain=name in g.ROWS
            met=one(take(R/('metrics.csv' if ismain else 'locked.csv'),dataset=d,method=name))
            events=take(R/('events.csv' if ismain else 'locked_events.csv'),dataset=d,method=name)
            if ismain:
                p=npz(pred/(name+'.npz'));flag=p['score']>float(met['tau'])
                eq(flag,p['flag'],'threshold')
                eq([float(met[k]) for k in ('AP','AUROC')],[float(average_precision_score(y,p['score'])),float(roc_auc_score(y,p['score']))],'scores')
                tot+=len(flag)
            else:flag=lk[name]
            cm=np.bincount(y.astype(int)*2+flag,minlength=4)
            eq(cm,[int(met[k]) for k in ['TN','FP','FN','TP']],'confusion')
            fp=np.flatnonzero(flag&~y)
            if len(fp):
                br=np.flatnonzero(np.r_[True,(np.diff(fp)!=1)|z['starts'][fp[1:]]])
                eq([len(br),np.diff(np.r_[br,len(fp)]).max()],[int(met['false_runs']),int(met['longest_false_s'])],'fp')
            assert len(events)==len(intervals)
            hs=set();f0=[];f1=[]
            for item in intervals:
                eid=str(item['id'])
                rec=one([v for v in events if v['event_id']==eid])
                grid=np.arange(item['start'],item['end']);ix=np.searchsorted(ids,grid)
                eq(ids[ix],grid,'event')
                a=ix[0];b=ix[-1]+1;n=len(grid);k=int(flag[ix].sum());k2=int(flag[a+n//2:b].sum())
                assert str(int(np.argmax(flag[ix])) if k else '')==rec['delay_s']
                eq([n,k,n-n//2,k2],[int(rec[j]) for j in ['endpoints','alarms','second_n','second_alarms']],'event support')
                prev=np.arange(max(0,a-n),a)
                block=np.flatnonzero(y[prev]|z['starts'][prev+1])
                if block.size:prev=prev[block[-1]+1:]
                assert len(prev)==int(rec['pre_normal_n'])
                if len(prev):
                    assert int(rec['pre_alarms'])==int(flag[prev].sum()) and float(rec['pre_rate'])==float(flag[prev].mean())
                else:assert rec['pre_rate']=='NA'
                assert (rec['hit']=='True')==(10*k>=n)
                if 10*k>=n:hs.add(eid)
                f0.append(Fraction(k,n));f1.append(Fraction(k2,n-n//2))
                ncheck+=1
            cov[name]=sum(f0)/len(f0)
            eq([len(hs),float(cov[name]),float(sum(f1)/len(f1))],[int(met['hits']),float(met['avg_coverage']),float(met['second_coverage'])],'rates')
            masks[name]=flag;sets[name]=hs
        m=masks['main'];eq(m,masks['MAIN'],'main')
        assert not np.any(lk['live']&~m) and not np.any(m&~lk['raw'])
        eq(m,lk['joint_route']|lk['rec_route'],'routes')
        hist={}
        for k in ['stage_REC','S3_constant','S3_joint','cap']:
            if k=='cap':
                er=take(ce.K/'cap_events.csv',method=k,dataset=d,mask='PURGED64' if d=='hai' else 'FULL')
            else:er=take(H/'events.csv',method=k,dataset=d)
            hist['SHIFT-01' if k=='S3_joint' else k]={v['event_id'] for v in er if v['hit']=='True'}
            if k=='S3_constant':constant=sum(Fraction(int(a['alarms']),int(a['endpoints'])) for a in er)/len(er)
        for pair in take(R/'pairs.csv',dataset=d):
            alt={**sets,**hist}[pair['right']]
            assert sets['MAIN']-alt==set(pair['new'].split()) and alt-sets['MAIN']==set(pair['lost'].split())
            assert len(sets['MAIN']&alt)==int(pair['retained'])
        x=check['data'][d]
        tp=int(y[m].sum());fp=int((~y[m]).sum())
        goal=[len(sets['MAIN'])>45,hist['stage_REC']<=sets['MAIN'],tp>=5389,fp<=4203] if d=='hai' else [fp<40929,hist['S3_constant']<=sets['MAIN'],cov['MAIN']>=constant]
        assert goal==list(x['goals'].values()) and all(goal)==x['pass_all']
        effects=take(R/'event_effects.csv',dataset=d)
        tally={}
        for k,flag in [('only_rec',m&~lk['joint_route']),('only_joint',m&~lk['rec_route']),('both',lk['joint_route']&lk['rec_route']),('protected_extra',m&~lk['live'])]:
            row=one(take(R/'route_overlap.csv',dataset=d,region=k))
            eq([int(row['TP']),int(row['FP'])],[int(y[flag].sum()),int((~y[flag]).sum())],k)
            if k=='protected_extra':
                eq([x['extra_TP'],x['extra_FP']],[int(row['TP']),int(row['FP'])],'add')
            else:
                tally[k]=dict(points=int(flag.sum()),events_ge_10pct=sum(int(r[k])*10>=int(r['n']) for r in effects))
        j=lk['main']&~lk['live']
        more=sets['main']-sets['live']
        second=set()
        for e in intervals:
            eid=str(e['id']);v=one([s for s in effects if s['event_id']==eid])
            l,r=ids.searchsorted([e['start'],e['end']]);n=r-l
            assert int(v['extra_TP'])==int((y[l:r]&j[l:r]).sum())
            mask=(y[l+n//2:r]&j[l+n//2:r])
            assert int(v['second_extra_TP'])==int(mask.sum())
            if eid!='28':second.update(set(np.flatnonzero(mask)+l+n//2))
            assert (v['new_hit']=='True')==(eid in more)
        assert x['second_extra_TP_no28']==len(second)
        if d=='swat':
            omit=one([e for e in intervals if str(e['id'])=='28'])
            keep=(ids<omit['start'])|(ids>=omit['end'])
            assert int((~keep).sum())==34209
            for row in take(R/'swat_no28.csv',dataset=d):
                name=row['method']
                with np.load(pred/(name+'.npz')) as f:ap=average_precision_score(y[keep],f['score'][keep])
                assert float(row['AP'])==ap and int(row['hits'])==len(sets[name]-{'28'})
                eq([int(row['TP']),int(row['FP'])],[int((masks[name]&y&keep).sum()),int((masks[name]&~y&keep).sum())],'no28')
        extra_zero={r['event_id'] for r in effects if r['pre_rate']=='0.0'} & more
        extra_full={r['event_id'] for r in effects if r['pre_rate']=='1.0'} & more
        on={r['event_id'] for r in take(R/'events.csv',dataset=d,method='MAIN') if r['already_on']=='True'}
        extras[d]=dict(routes=tally,new_hits_full_pre=he.ids(extra_full),new_hits_pre_zero=he.ids(extra_zero),new_hits_already_on=he.ids(on&more),
            new_hits_pre_na=he.ids({r['event_id'] for r in effects if r['pre_rate']=='NA'}&more),
            event_pre_full_among_hits=he.ids(sets['main']&set(x['full_pre'].split())),second_gain_count_no28=len(x['second_gain_ids_no28'].split()))
    assert ncheck==774 and tot==3233124
    dump('readback.json',dict(status='PASS',at=now(),order=times,verified_event_rows=ncheck,point_scores=tot,extra=extras,eval_sha=sha(R/'evaluation.json')))
    print(extras,flush=True)
if __name__=='__main__':action(readback)
