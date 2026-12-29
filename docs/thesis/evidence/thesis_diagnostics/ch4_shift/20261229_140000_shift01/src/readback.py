"""Independent readback of real score ledger, CSV numerators and trigger changes."""
from bridge import *
from review import verify_scores
from fractions import Fraction
def verify():
    guard=gitcheck()
    score=verify_scores()
    ev0=rd(R/'evaluation_checks.json')
    assert ev0['scores_sha']==sha(R/'logs/scores_lock.json') and sha(R/'src/evaluate_shift.py')==ev0['eval_sha']
    assert ev0['normal_sha']==score['normal_sha']
    locks=rd(R/'normal_freeze.json')
    clocks=[locks['locked'],rd(R/'logs/T_inputs.json')['at'],score['at'],rd(R/'score_checks.json')['at'],ev0['at']]
    assert clocks==sorted(clocks)
    ledger=rows(R/'joint_own_changes.csv')
    method_rows={};gates={};counts=[0,0];change_n=0;timing={}
    for d in dslist:
        with np.load(ce.uni(d)) as v,np.load(ce.C/f'{d}_scores.npz') as old:
            key=old['endpoint'];y=v['label'][key].astype(bool)
            assert arrsha(y)==ev0['labels'][d]
        recs=rd(ce.F/f'receipts/{d}_binding.json')['events']
        t=app.load_input(R/d/'T.npz',d,'T')
        eq(t['starts'],np.r_[True,(np.diff(t['seg'])!=0)|(np.diff(t['row'])!=1)|(np.diff(t['sec'])!=1)],'breaks')
        assert len(y)==len(t['seg'])
        flags={};identities={};means={}
        for boundary,file,events,group in [('own_B','metrics','events',methods(d)),('common','locked_comparison','locked_events',S3)]:
            mask={};hitsets={};cover={};meta={}
            for m in group:
                with np.load(R/d/'scores'/(m+'.npz')) as a:
                    J=a['J']
                    flag=a['flag' if boundary=='own_B' else 'locked_flag']
                    limit=locks['datasets'][d]['methods'][m if boundary=='own_B' else 'S3_constant']['raw_cuts']
                    eq(flag,(J>np.array(limit)[None,:]).any(axis=1),'J')
                    if boundary=='own_B':
                        eq(flag,a['score']>locks['datasets'][d]['methods'][m]['tau'],'score flag')
                mask[m]=flag;entry=one(take(R/(file+'.csv'),method=m,dataset=d))
                meta[m]=entry
                cm=np.bincount(y.astype(int)*2+flag,minlength=4)
                eq(cm,[int(entry[k]) for k in ['TN','FP','FN','TP']],'CM')
                rows0=take(R/(events+'.csv'),dataset=d,method=m)
                assert len(rows0)==len(recs)
                hitsets[m]=set();a0=[];a1=[]
                for e in recs:
                    eid=str(e['id']);row=one([x for x in rows0 if x['event_id']==eid])
                    ix=np.arange(e['start'],e['end'])
                    ii=key.searchsorted(ix);eq(key[ii],ix,'raw events')
                    p=flag[ii];n=len(p);alarm=int(p.sum())
                    assert (int(row['endpoints']),int(row['alarms']))==(n,alarm)
                    if alarm*10>=n:hitsets[m].add(eid)
                    assert (row['hit']=='True')==(alarm*10>=n)
                    assert row['delay_s']==(str(int(p.argmax())) if p.any() else '')
                    n2=n-n//2;k2=int(p[n//2:].sum())
                    eq([int(row['second_n']),int(row['second_alarms'])],[n2,k2],'second')
                    a0.append(Fraction(alarm,n));a1.append(Fraction(k2,n2))
                assert len(hitsets[m])==int(entry['hits'])
                cover[m]=sum(a0)/len(recs)
                eq(float(entry['avg_coverage']),float(cover[m]),'equal events')
                eq(float(entry['second_coverage']),float(sum(a1)/len(recs)),'second')
                counts[boundary=='common']+=len(rows0)
            flags[boundary]=mask;identities[boundary]=hitsets;means[boundary]=cover
            for pair in take(R/('pairs.csv' if boundary=='own_B' else 'locked_pairs.csv'),dataset=d):
                a=pair['left'];b=pair['right']
                assert set(pair['new'].split())==hitsets[a]-hitsets[b] and set(pair['lost'].split())==hitsets[b]-hitsets[a]
                for k in pair:
                    if k.startswith('delta_'):
                        name=k[6:]
                        eq(float(meta[a][name])-float(meta[b][name]),float(pair[k]),k)
                for lab,change in [('added',mask[a]&~mask[b]),('removed',mask[b]&~mask[a])]:
                    assert int(pair[lab+'_TP'])==int(y[change].sum())
                    assert int(pair[lab+'_FP'])==int((~y[change]).sum())
            actual=[e for e in ledger if e['dataset']==d and e['boundary']==boundary]
            changed=np.flatnonzero(mask['S3_joint']^mask['S3_own'])
            eq([int(e['endpoint']) for e in actual],key[changed],'joint delta keys')
            for e,i in zip(actual,changed):
                assert int(e['label'])==int(y[i]) and int(e['sec'])==int(t['sec'][i])
                assert (e['change']=='added')==bool(mask['S3_joint'][i])
                assert e['event_ids'].split()==[str(z['id']) for z in recs if z['start']<=key[i]<z['end']]
            change_n+=len(changed)
        h=identities['own_B'];j=h['S3_joint'];a=flags['own_B']['S3_joint']
        if d=='hai':v=[len(j)>45,h['stage_REC']<=j,int(y[a].sum())>=5389,int((~y[a]).sum())<=4203]
        else:
            v=[int((~y[a]).sum())<40929,h['S3_constant']<=j,means['own_B']['S3_joint']>=means['own_B']['S3_constant']]
            for name in ['S3_joint','S3_constant']:
                row=one(take(R/'metrics.csv',dataset=d,method=name))
                fp=flags['own_B'][name]&~y
                g=np.flatnonzero(fp)
                starts=np.flatnonzero(np.r_[True,(np.diff(g)!=1)|t['starts'][g[1:]]])
                eq([int(row['false_runs']),int(row['longest_false_s'])],[len(starts),np.diff(np.r_[starts,len(g)]).max()],'FP runs')
        assert v==list(ev0['goals'][d]['gates'].values()) and all(v)==ev0['goals'][d]['goal']
        gates[d]=all(v)
        timing[d]=dict(refrozen_vs_locked_gain=sorted(j-identities['common']['S3_joint']),refrozen_vs_locked_loss=sorted(identities['common']['S3_joint']-j))
        method_rows[d]={}
        for kind in ['pairs','locked_pairs']:
            method_rows[d][kind]=[{k:(float(x[k]) if k.startswith('delta_') else x[k]) for k in ['right','delta_TP','delta_FP','delta_avg_coverage','delta_second_coverage','new','lost']} for x in take(R/(kind+'.csv'),dataset=d,left='S3_joint')]
    assert counts==[652,430] and change_n==len(ledger)
    assert gates=={'hai':False,'swat':False},'Review interpretation'
    files={p.name:sha(p) for p in sorted(R.glob('*.csv'))}
    dump(R/'readback.json',dict(status='PASS',point_delta_records=int(change_n),main_events=counts[0],common_events=counts[1],ordered_stamps=clocks,index=guard,files=files,at=now()))
    dump(R/'decision.json',dict(task='CH4-SHIFT-01',status='COMPLETED',rows=15,main='S3_joint',hai_event_goal=gates['hai'],swat_goal=gates['swat'],details=ev0['goals'],boundary_change=timing,
       paired=method_rows,mechanism=dict(background='误报明显减少，同时损失攻击覆盖。SWaT 未通过全部三项。',joint_vs_own='两套数据共同边界都多保留攻击点和误报，均没有增加事件。独立作用限于点级。',joint_vs_catchup='事件后半覆盖均增加，SWaT 点级收益集中在 28，代价为更多误报。各自定阈两套事件身份均不变。',joint_vs_REC='两套各净增一件。HAI 丢失 T2-E20。',joint_vs_S2='HAI 点级有增量，无额外事件。SWaT 不适用。'),
       recommend_independent_confirmation=False,recommend_formal_candidate=False,scientific_decision='不推荐当前方案作为第四章正式候选。保留点级与持续性机制证据，不追加变体。',old_3B=pr['old_3B'],skipped_required=[],training=False,inference=False,ridge_fit=False,tuning=False,pa=False,git_write=False))
    print('Verified',counts,change_n,gates,timing)
if __name__=='__main__':invoke(verify)
