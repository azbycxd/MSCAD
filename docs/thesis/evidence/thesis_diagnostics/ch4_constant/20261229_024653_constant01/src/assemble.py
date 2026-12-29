from evaluate_v2 import *
fields=('AP','AUROC','F1','recall','FPR','TP','FP','hits','avg_coverage')
order=['stage_REC','S2_constant','S3_constant','direction_constant','S2_conditional','S3_conditional','direction_conditional','old_REC_S2','old_REC_S3']
def assemble():
    verify_manifest()
    metrics=[];events=[];proofs={}
    for d in ('hai','swat'):
        state=js(U/f'logs/{d}_eval.json')
        eq(state['score_receipt'],sha(U/f'logs/{d}_scores.json'),'receipt')
        by={v['method']:v for v in state['metrics']}
        if d=='hai':metrics.extend([by[m] for m in order])
        else:metrics.extend(state['metrics'])
        events.extend(state['events'])
        proofs[d]=state['reproduced']
    m={(r['dataset'],r['method']):r for r in metrics}
    groups={}
    for e in events:
        groups.setdefault((e['dataset'],e['method']),{})[e['event_id']]=e
    def ids(d,n):return {k for k,v in groups[d,n].items() if v['hit']}
    def pair(d,l,r):
        left=m[d,l];right=m[d,r]
        eq(left['n'],right['n'],'common support')
        eq(list(groups[d,l]),list(groups[d,r]),'ordered event identity')
        for i in groups[d,l]:eq(groups[d,l][i]['endpoints'],groups[d,r][i]['endpoints'],'same endpoints')
        a=ids(d,l);b=ids(d,r)
        return dict(dataset=d,left=l,right=r,**{'delta_'+k:left[k]-right[k] for k in fields},new=' '.join(i for i in groups[d,l] if i in a-b),lost=' '.join(i for i in groups[d,l] if i in b-a))
    pairs=[pair(d,l,r) for d in ['hai','swat'] for l,r in rules['paired'][d]]
    old=[]
    for l,r in rules['old_explanatory']:
        previous=one(take(L/'changes.csv',reference=r))
        row=pair('hai',l,r)
        for k in fields:near(row['delta_'+k],float(previous['delta_'+k]),k)
        eq([previous['new'],previous['lost']],[row['new'],row['lost']],'old comparison')
        old.append(dict(row,source='L changes.csv verified, explanatory only'))
    goals={}
    for name in rules['new_HAI']:
        n=m['hai',name];missed=sorted(ids('hai','stage_REC')-ids('hai',name))
        condition=dict(more_than_45=n['hits']>45,all_stage_REC_retained=not missed,TP_min_5389=n['TP']>=5389,FP_max_4203=n['FP']<=4203)
        goals[name]=dict(checks=condition,event_goal=all(condition.values()),missed_stage_REC=missed,retained_stage_REC=45-len(missed),net_FP_vs_stage_REC=n['FP']-2380)
    req(js(L/'decision.json')['event_goal'] is False,'old verdict')
    table('metrics.csv',metrics);table('events.csv',events)
    table('pairs.csv',pairs);table('historical_pairs.csv',old)
    table('hai_focus_events.csv',[e for e in events if e['dataset']=='hai' and e['event_id'] in ['T2-E14','T2-E20']])
    table('swat_lost_events.csv',[e for e in events if e['dataset']=='swat' and e['event_id'] in set().union(*(ids('swat','stage_REC')-ids('swat',k) for k in ['S3_constant','S3_conditional']))])
    core=[(d,n) for d,names in [('hai',rules['new_HAI']),('swat',['stage_REC','S3_constant','S3_conditional'])] for n in names]
    ready=[str(k) for k in core if k in m and m[k]['status']=='COMPLETED']
    status='COMPLETED' if len(ready)==5 else ('PARTIAL' if ready else 'FAILED')
    save(U/'decision.json',dict(nature=tag,task='CH4-CONSTANT-01',status=status,core_completed=len(ready),core_planned=5,core=[m[k] for k in core],HAI_event_goals=goals,previous_direction_conditional_event_goal=False,baseline_checks=proofs,SWaT_optional_S2='BLOCKED_MISSING_NORMAL_S2',old_swat_3B='FAILED_FUSION_REPRODUCTION',goals_are_separate=True,answers=[
        'HAI 固定均值下 S3 较 S2 改善点级排序和固定阈值计数，事件命中集合不变。两个新增行均丢失 T2-E20。',
        '固定均值下方向分解的 AP 略高，但 AUROC、F1 略低且误报点增加。条件估计对 S2 有得有失，对 S3 未显示总体优势。',
        'SWaT 两种 S3 较工段 REC 减少误报点，AP、AUROC、Recall 和命中下降，平均事件覆盖略升。误报仍严重。'],
        source_limits='HAI PURGED64 removes identified shared input rows only. Later development times and historical feature dependencies remain. No independent holdout.',no_training=True,no_inference=True,no_ridge_refit=True,no_method_replacement=True,no_test_tuning=True,no_git_write=True))
    log('assembled',status,len(metrics),len(pairs),len(events),goals)
    for r in pairs:log(r['dataset'],r['left'],r['right'],[round(r['delta_'+k],8) for k in fields],r['new'],r['lost'])
if __name__=='__main__':runner(assemble)