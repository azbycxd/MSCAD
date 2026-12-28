"""Integrate separate records; keep all unrounded CSV sources."""
from refcommon import *
def read(name,**kwargs):
    return [x for x in rows(D/(name+'.csv')) if all(x[k]==str(v) for k,v in kwargs.items())]
def one(name,**kw):
    r=read(name,**kw);req(len(r)==1,(name,kw));return r[0]
def numbers(x,keys):
    return {k:(None if x[k]=='' else float(x[k]) if '.' in x[k] or 'e-' in x[k] else int(x[k])) for k in keys.split()}
def event_merge():
    changes=[]
    for table0 in ['hai','cap']:
        changes.extend(dict(source=table0,**r) for r in read(table0+'_event_changes'))
    for a in read('swat_direct_events'):
        state=('LOSS' if a['lost_event']=='True' else ('COMMON' if a['remaining_hit']=='True' else 'MISS'))
        b=one('cap_events',dataset='swat',mask='FULL',method='R',event_id=a['event_id'])
        req(a['R_n']==b['alarms'] and a['n']==b['valid_n'],'direct event')
        changes.append(dict(source='attribution',dataset='swat',mask='FULL',base='R',comparison='R minus AIT201/51 (direct only)',event_id=a['event_id'],file=b['file'],valid_n=a['n'],base_count=a['R_n'],comparison_count=a['remaining_n'],base_rate=a['R_cover'],comparison_rate=a['remaining_cover'],delta_rate=a['delta_cover'],category=state))
    return changes
def charts():
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    navy,orange,green='#18385c','#cb5728','#137c7d'
    frame=pd.read_csv(D/'swat_hourly.csv',low_memory=False)
    frame['hour']=pd.to_datetime(frame.hour)+pd.Timedelta(minutes=30)
    frame=frame[frame.cohort.isin(['A','B','Test_normal'])]
    fig,axes=plt.subplots(4,1,figsize=(12,8.3),sharex=True,layout='constrained',height_ratios=[1.25,1.45,1.1,.6])
    for unit,col in [('AIT201',orange),('AIT402',navy),('AIT501',green),('P2','#7461a5')]:
        seen=False
        for (phase,seg),g in frame[frame.unit==unit].groupby(['cohort','segment']):
            a=g.sort_values('hour');ts=a.hour
            axes[1].plot(ts,a.abs_error_p50,color=col,label=None if seen else unit,lw=1.8)
            seen=True
            if unit=='AIT201':
                key='A' if phase=='A' else ('B' if phase=='B' else 'Test '+seg)
                color={'A':green,'B':'#4467b1','Test 1':navy,'Test 2':orange}[key]
                axes[0].plot(ts,a.physical_p50,label=key,color=color,lw=2)
                axes[2].plot(ts,100*a.over_threshold_n/a.n.replace(0,np.nan),lw=1.8,color=color)
                axes[3].bar(ts,a.n/3600,width=.038,color=color)
    for i,title in enumerate(['AIT201 原值中位数','绝对误差中位数\n（标准化单位）','原始 REC 超阈率（%）','正常小时数']):
        axes[i].set_ylabel(title);axes[i].grid(axis='y',alpha=.17);axes[i].margins(x=.01)
    for i in (0,1):axes[i].legend(ncol=4,loc='upper right',frameon=False)
    axes[0].set_ylim(145,310);axes[1].set_ylim(-.8,24);axes[2].set_ylim(-5,105)
    axes[0].set_title('SWaT 2015   |   正常点的 AIT201 偏移与系统误报',loc='left',fontsize=16,pad=12,color=navy)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator());axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    axes[-1].set_xlabel('采集时间，按自然小时和连续片段分别统计。无正常点时留空。P2 为段内逐点平均误差。阈值为原始 R 的 B-q99。\n'+TAG)
    fig.savefig(D/'figures/swat_hours.png',dpi=135);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11.5,5.1),layout='constrained')
    q=read('cap_event_changes',dataset='swat',mask='FULL',base='R',comparison='cap')
    v=np.arange(len(q));width=.38
    ax.bar(v-width/2,[100*float(x['base_rate']) for x in q],width,label='原始 REC',color=navy)
    ax.bar(v+width/2,[100*float(x['comparison_rate']) for x in q],width,label='固定限幅',color=green)
    for k,x in enumerate(q):
        if x['category']=='LOSS':ax.text(k,102,'×',ha='center',color=orange,weight='bold',fontsize=13)
    ax.axhline(10,ls='--',color=orange,lw=1,label='命中线 10%')
    ax.set_xticks(v,[x['event_id'] for x in q]);ax.set_ylim(0,125);ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel('报警覆盖率（%）');ax.set_xlabel('官方事件编号。各自采用 B-q99。橙色叉号标出丢失的命中。  '+TAG)
    ax.margins(x=.01);ax.legend(ncol=3,frameon=False,loc='upper right')
    ax.set_title('SWaT 2015   |   36 个事件中有 9 个在限幅后跌破命中线',loc='left',color=navy,fontsize=15)
    fig.savefig(D/'figures/swat_event_coverage.png',dpi=135);plt.close(fig)
def integrate():
    frozen();tot=js(D/'receipts/finaltests.json')
    req(tot['code']==0 and '28 passed' in tot['output'],'tests')
    by=js(D/'receipts/hai_metrics.json')
    nm=js(D/'receipts/hai.json')['result'];a=js(D/'receipts/attribution.json')['result']
    changes=event_merge()
    checks=[]
    def verify(label,ok,detail):
        req(ok,label);checks.append(dict(check=label,status='PASS',detail=detail))
    verify('A1 files',len(read('hai_sources'))==8 and nm['all_pairs']==28,'15 cross, 3 internal development, 10 internal test')
    verify('A1 clocks and exact features',len(nm['common'])==2 and not nm['time_sensitivity'] and not nm['ambiguity_within_files'],nm['common'])
    verify('A2 time/values/independent windows',nm['masks']=={'FULL':401690,'EXACT64':358552,'PURGED64':358488} and nm['exact64_checked_by_windows'],nm['masks'])
    verify('A2 all removed endpoints negative',all(int(r['dropped_positive'])==0 for r in read('mask_counts')),'all files, three masks')
    verify('A3 FULL',len(by['replay'])==32 and all(r['gate']=='PASS' for r in read('hai_replay_checks')),'32 rows, six metrics, counts, thresholds, original events')
    verify('A3 FP bound',by['bound']['purged_gap']>=by['bound']['minimum_gap'],by['bound'])
    verify('A3 persistence',js(D/'receipts/persistence.json')['historical_cells']=='exact','E3 original, both tiers and leave-one-event-out')
    verify('B1 workbook',sum(v['exact_numeric_cells_after_float32'] for v in js(D/'receipts/swat.json')['result']['source'].values())==48190869,'Normal v1 and Attack v0')
    verify('B1 rounding',a['threshold_disagreements']==0 and len(read('swat_attribution'))==696,a['max_complement_discrepancy'])
    verify('B2 fixed cap',len(read('cap_limits'))==130 and len(read('cap_steps'))==12,'A-only linear q99, zero exceptions recorded')
    verify('B2 28',all(int(r['valid_n'])==34209 for r in read('cap_events',dataset='swat',event_id='28')),'full count 34209')
    verify('No change in native raw REC between A3 and B2',all(one('cap_metrics',dataset='hai',mask=mask,file='all',method='R')[k]==one('hai_metrics',mask=mask,file='all',method='R_raw')[k] for mask in ['FULL','PURGED64'] for k in ('fp','tp','tn','fn','threshold','aupr','f1','event_hits','auroc')),'both masks')
    for title,txt in [('SWaT 3B','FAILED_FUSION_REPRODUCTION unchanged, no fusion in B'),('HAI time sensitivity','Not triggered. No clock-only conflicts.'),('HAI deployment','Future development and full-file schema remain. No forward inference claim.'),('GDN','68-row arithmetic and cumulative prefix masks separately reported.')]:
        checks.append(dict(check=title,status='HISTORICAL_FAILURE' if title=='SWaT 3B' else ('NOT_TRIGGERED' if title=='HAI time sensitivity' else 'LIMITATION'),detail=txt))
    rr=one('swat_attribution',segment='all',cohort='FP',unit='AIT201')
    d0=dict(task='CH4-REF-01',status='COMPLETED',execution_status='COMPLETED',test_count=28,
        phase2=False,independent_validation=False,main_mask='PURGED64',scope='Local retrospective fixed-score evaluation only',
        protocol=sha(D/'protocol.json'),normal_freeze=sha(D/'normal_freeze.json'),checks=checks,
        HAI21=dict(shared_rows=sum(i['exact'] for i in nm['common']),samples=nm['masks'],files=nm['files'],bound=by['bound'],randoms=by['random'],
           primary={k:numbers(one('hai_metrics',mask='PURGED64',method=k,file='all'),'n tp fp tn fn aupr auroc precision recall f1 fpr event_hits high19_hits') for k in ['REC','S1','S2','S3','REC+S2','REC+S3','R_cal','R_real']},
           persistence=numbers(one('hai_persistence',mask='PURGED64',scope='local_only',tier='all',file='all'),'weight p_attack p_normal delta covered_events loo_min loo_max'),
           conclusion='局部 REC 与 S3 持续性仍有回顾性信号。融合相对 S2 只在固定工作点有小幅差异，AP、AUROC 未改善。'),
        SWaT=dict(AIT201=numbers(rr,'n necessary_n necessary_rate sufficient_n sufficient_rate remaining_n'),direct_lost=a['lost_event_ids'],
                  previous_3B='FAILED_FUSION_REPRODUCTION',conclusion='AIT201 单独足以触发大量报警，多数原误报仍能由其余误差触发。'),
        cap=js(D/'receipts/cap.json')['summary'],cap_comparisons=[x for x in js(D/'receipts/cap.json')['steps'] if x['base']=='R' and x['comparison']=='cap'],
        recommendation='不替换正式方法。SWaT 限幅减少误报点，但牺牲攻击召回与事件覆盖。HAI 误报反增。未启动融合原型。',
        limitations=['HAI 所有 Test 早于 train2 和 train3。历史类型元数据依赖八文件特征。','GDN 逐点使用四个误差，累计前缀状态另作保守限制。','P0-R 的 S2 正常期来源为 RECONSTRUCTED_NORMAL_V6。','SWaT 仅分解直接评分贡献。'],
        excluded=['No ambiguous clock keys, hence no extra TIME64 sensitivity.','LatentFlow has zero completed historical seeds; no eligible score.','Prior SWaT 3B remains failed. No repair attempted.'],
        no_training=True,no_refit=True,no_inference=True,no_test_tuning=True,no_primary_change=True,no_git_write=True,no_upload=True)
    charts()
    table('event_changes.csv',changes);table('checks.csv',checks)
    save('decision.json',**d0)
    log('cross-checks',len(checks),'event rows',len(changes))
if __name__=='__main__':run(integrate)
