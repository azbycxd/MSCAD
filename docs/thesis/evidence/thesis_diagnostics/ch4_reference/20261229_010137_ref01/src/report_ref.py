"""中文报告。只读取锁定的结果与表格。"""
from integrate import *
def report():
    frozen()
    res=js(D/'decision.json')
    blocks=[]
    def text(x):blocks.append(x.strip())
    def tab(title,data):
        labels=title.split()
        lines=['| '+' | '.join(labels)+' |','|'+'|'.join(['---']+['---:']*(len(labels)-1))+'|']
        for r in data:
            req(len(r)==len(labels),(r,labels))
            lines.append('| '+' | '.join(str(v).replace('|','、') if v!='' else '—' for v in r)+' |')
        req(len(lines)>2,title);blocks.append('\n'.join(lines))
    def f(x):return f'{float(x):.6f}' if x!='' else '—'
    def p(x):return f'{float(x):.4%}' if x!='' else '—'
    def diff(x):return f'{float(x):+.6f}'
    def signed(x):return f'{int(x):+d}'
    def hits(t):return f"{t['event_hits']}/{t['valid_events']}"
    hm=read('hai_metrics',file='all')
    def panel(mask,methods):
        rs=[next(r for r in hm if r['mask']==mask and r['method']==m) for m in methods]
        tab('方法 阈值 TP FP AP AUROC Precision Recall F1 FPR 命中 HIGH',
            [(r['method'],f"{float(r['threshold']):.9g}",r['tp'],r['fp'],f(r['aupr']),f(r['auroc']),p(r['precision']),p(r['recall']),f(r['f1']),p(r['fpr']),hits(r),r['high19_hits']+'/'+r['high19_n']) for r in rs])
    text('''# CH4-REF-01　HAI21 共享记录复核与重构误报归因

**RETROSPECTIVE_DIAGNOSTIC　｜　执行完成　｜　冻结预测的回顾性对照**

## 1　去除共享输入后，哪些结论仍成立

HAI 21.03 的 401,690 个原有效端点中，有 43,202 个端点的 64 行输入至少共享一条开发记录，全部标签为正常。主口径 PURGED64 留下 358,488 点，含 8,947 个攻击点和 349,541 个正常点。50 个事件的起止和有效分母均保留，含原 HIGH19。下表各行使用各自历史阈值。''')
    main=['REC','S1','S2','S3','REC+S2','REC+S3','R_raw','R_cal','R_real']
    panel('PURGED64',main)
    text('''REC 采用全正常验证期阈值。R_raw 使用同一原始分数及 B 段阈值。R_cal 为 E1 全局校准，R_real 为 E1 真实工段评分。S1、S2、S3 沿用 P1 v6 冻结单支口径。两项融合均沿用 P0-R 的两路证据最大值和各自的 B 阈值。AP 由 `average_precision_score` 计算，CSV 中字段名为 aupr。命中要求闭区间内报警数的 10 倍不小于有效端点数，零分母单列。没有点调整。

### 1.1　配对增量

以下差值均为右侧减左侧。共同命中、共同未命中及逐事件变化见 [配对表](hai_pairs.csv) 和 [事件变化表](hai_event_changes.csv)。''')
    tab('对照 ΔTP ΔFP ΔAP ΔAUROC ΔF1 ΔRecall 新增 丢失 覆盖下降事件数',[(r['base']+' → '+r['comparison'],signed(r['delta_tp']),signed(r['delta_fp']),diff(r['delta_aupr']),diff(r['delta_auroc']),diff(r['delta_f1']),f"{float(r['delta_recall'])*100:+.4f}pp",r['gain_ids'],r['loss_ids'],r['lower_coverage']) for r in read('hai_pairs',mask='PURGED64')[:4]])
    text('''- **单支 S3 有增量。** 相对 S2，额外命中 4 个事件且无丢失，AP、AUROC 及当前阈值下的召回均增加。仍有 4 个事件的覆盖率下降。
- **加入 REC 后两种判据的差异很小。** REC+S3 较 REC+S2 多 55 TP，少 13 FP，F1 提高 0.004300，AP 和 AUROC 均略低。两者命中的 45 个事件相同。相对历史 REC，REC+S3 多命中 T2-E06，失去 T2-E19。不能由总命中相同推断逐事件等价。
- **真实工段 REC 的优势经过去重仍可见。** 对照 R_cal，FP 从 4,578 减至 2,380，TP 增 63 个，召回提高 0.7041 个百分点。命中增减各一，22 个事件覆盖下降。20 组冻结随机分组中仍有 1 组 AP 不低于真实分组。该比较支持保留工段信息作为研究线索，不足以证明因果优势或跨系统通用性。

### 1.2　历史重放和删除负例的影响''')
    tab('口径 端点 攻击 正常 S2命中 S3命中 两融合命中 ΔTP ΔFP 工段AP 随机AP中位数 工段胜出',[
        (mask,r['n'],r['positive'],r['negative'],hits(one('hai_metrics',file='all',mask=mask,method='S2')),hits(one('hai_metrics',file='all',mask=mask,method='S3')),hits(one('hai_metrics',file='all',mask=mask,method='REC+S2'))+' 与 '+hits(r),signed(t['delta_tp']),signed(t['delta_fp']),f(m['real']),f(m['median']),m['real_gt']+'/20')
        for m in read('hai_random') for mask in [m['mask']] for r in [one('hai_metrics',file='all',mask=mask,method='REC+S3')] for t in [one('hai_pairs',mask=mask,base='REC+S2',comparison='REC+S3')]])
    text('''两项差值均为 REC+S3 减 REC+S2。全部 32 项历史重放通过各自校验。对同一固定评分器，删去负例后 TP、FN、Recall 及事件报警数和命中不变，FP 与 TN 减少之和等于删除的负例数。AP 和 F1 均未下降。负例基数及分布改变即可引起 AP 上升，不能记作算法进步。分文件及三个口径的完整指标见 [hai_metrics.csv](hai_metrics.csv)，逐事件首报、有效点与覆盖见 [hai_events.csv](hai_events.csv)。

**误报差额交叉检查。** 全局校准的 A、B 各有 92,067 点。B 证据阈值 2.0948769893 下，A、B 实际超阈 738、920 点。已证实两块完整重复分数同源，另有 63+1 个部分共享端点。故全局最多删除 740+921+63+1=1,725 个 FP，历史差额 2,475 至少保留 750。实测全局删除 603+485=1,088，工段删除 120+691=811。其余 64 点均未删去两者的 FP。实际保留差额 2,475−1,088+811=2,198，符合保守界。[逐块证据](hai_fp_bound_detail.csv)

## 2　共享记录和时间顺序

15 对开发与测试文件、3 对开发文件、10 对测试文件均按时间查交集。排除时间列与攻击标签，逐列核对同一时间戳的 79 个过程值。没有歧义时间键、共享时刻异值或缺失冲突。开发内部含 train2/3 交界及测试内部均无重复。只发现下列两处交集。行号从零起，端点均含。''')
    tab('开发片段 测试片段 时间 共享行 完全共享窗口 部分共享窗口',[
        ('train1 训练第 0 行','test2 第 118800 行','2020-07-11 00:00:00',1,0,1),
        ('train1 验证第 172800–216000 行','test3 第 0–43200 行','2020-07-13 00:00:00–12:00:00',43201,43138,63)])
    text('''test3 的 43,138 个完整窗口中，A、B 各 21,569 个。EXACT64 留下 358,552 点，遗漏了 64 个部分共享窗口。PURGED64 在各文件、各连续区间内，对共享行区间 [a,b] 屏蔽 [a,b+63] 中的合法末端。并集裁至本段，用前缀和及独立逐窗检查交叉验证。test3 首个无共享窗口从 12:00:01 开始，到 **12:01:04** 结束。按数据集、文件或片段、原始行号绑定，再核对采集时刻。去留先于标签确定，不跨文件、缺口或剔除区间连接。

![HAI21 文件与开发时序](figures/hai_chronology.png)

**开发用途。** 各训练文件前 80% 用于标准化、网络训练及最终岭回归拟合。发现阶段另在训练部分内按 80/20 划分拟合与技能门控。后 20% 用于网络选模、验证技能门控、逐目标稳健中心与尺度及原阈值。保留历史滞后 30 的正常期单支口径与从第 63 行开始的共同端点口径。正常验证各段内合法端点按顺序前半取整为 A，其余为 B。P0 当时缺少 S2 正常分数，P0-R 已在 HAI21 按 v6 恢复，来源标为 `RECONSTRUCTED_NORMAL_V6`。本轮仅使用冻结存档。S1 的额外核验从存档逐目标残差和冻结参考重聚合，与已存系统分数逐点相等。

**两个独立限制。** 第一，训练或验证用到同一秒的原始值会污染评价。去重已处理对照端点的直接共享输入，未消除旧的开发决策。历史 `audit_hai21_a0.py` 第 134–235 行按全部八文件的特征建立类型与非常量元数据，`run_hai21_final_unified.py` 第 156–165 行沿用它界定候选。此处存在测试特征依赖，未见由该步骤将攻击标签用于拟合的证据。第二，五个测试文件均早于 train2 与 train3。去重无法恢复真实部署的时间先后关系。本报告只作回顾性评价，不具备独立留出或前向外推效力。

[文件版本及采样](hai_sources.csv) · [开发用途](hai_development.csv) · [所有文件对](hai_pair_scan.csv) · [共享区间](overlap.csv) · [掩码统计](mask_counts.csv) · [本地掩码](cache/hai_masks.npz)

### 2.1　额外历史与共同端点

LSTM-AE、USAD、GDN 的历史共同口径从各文件第 64 行起，全量为 401,685 点。GDN 以 64 行预测下一点，四点尾均值使有效输入最早到 t−67，段首三项为零。以下使用共同算术依赖掩码 COMMON68，保留 358,480 点与全部 50 个事件。GDN 原累计计算可能保留更早的浮点前缀影响，故另列更保守的 COMMON_STATE。''')
    cmp=['LSTM-AE','USAD','GDN','REC','REC+S3','R_real']
    panel('COMMON68',cmp)
    text('''COMMON_STATE 进一步排除前缀状态受污染的 test3，保留 293,747 点，含 7,412 个正例和 42 个可评价事件，HIGH 剩 17 个。其余 8 个事件没有有效分母，不能当作漏报。两表分母不同，不能纵向解读为性能变化。''')
    panel('COMMON_STATE',cmp)
    text('''### 2.2　S3 单支时间持续性

复用 CH4-FEAS-01 的 E3 代码。当前工段 S3 尾概率低于 0.05 且同工段 REC 未高响应时，检查前一秒同工段 S3 是否也高响应。系统口径再要求所有工段 REC 均未高响应。必须同文件、相邻行、相差 1 秒，两个端点均保留。新片段首点没有前驱。按工段及两路强度分层，尾概率分界为 0.05、0.01、0.001，饱和单列。各层用正常与攻击计数较小值加权。以下为条件持续比例，差值用百分点。''')
    tab('口径 范围 子集 共同层 权重 攻击 正常 差值 覆盖事件 逐事件剔除范围',[(r['mask'],r['scope'],r['tier'],r['common_strata'],r['weight'],p(r['p_attack']),p(r['p_normal']),f"{100*float(r['delta']):+.3f}",r['covered_events'],f"{100*float(r['loo_min']):+.3f} 至 {100*float(r['loo_max']):+.3f}") for r in read('hai_persistence',file='all') if r['mask']=='PURGED64' or (r['scope']=='local_only' and r['tier']=='all')])
    text('''局部单支差值由 +11.262 增至 +11.672 个百分点。删除任一事件时总体差值仍为正，但 test1 只有 31 条攻击工段记录，差值为 −15.253 个百分点。其余四文件为正。统计单位是满足条件的工段与时刻组合，不能替代独立攻击事件数。该结果支持持续性关联，尚未验证把持续性用于报警会提高检测性能。未重跑空间置换。

[分文件](hai_persistence.csv) · [分层支持](hai_persistence_strata.csv) · [逐事件剔除](hai_persistence_loo.csv)''')

    text('''## 3　SWaT 2015 的原始重构报警由哪些误差维持

### 3.1　正常期与测试期的量值核对

从 Normal v1 和 Attack v0 原始表逐秒比对 944,919 行时间及原顺序的 51 列。48,190,869 个过程值按历史 float32 精度一致。使用前 396,000 行对应的冻结均值和有效尺度。原值保留工作簿的物理量纲，不在异量纲通道间平均。z 为标准化输入，误差为该空间的末端绝对误差。对缓存误差按原生归约核对，未发现列错位或变换不一致。以同一个 B-q99 0.18869098544120785 计算原 R 报警，正常点 395,172 个、FP 282,586 个、TP 50,087 个。历史全验证阈值 0.18396227061748505 不用于此对照。

下表为 AIT201 的逐组中位数，正常总体包含所有正常点。''')
    tab('片段 样本组 样本数 原始值 z 绝对误差',[(r['segment'],r['cohort'],r['n'],f(r['physical_p50']),f(r['standardized_p50']),f(r['abs_error_p50'])) for r in read('swat_distributions',unit='AIT201') if (r['segment'] in ('Normal_v1','all') and r['cohort'] not in ('TP','Test_all')) or (r['segment'] in ('1','2') and r['cohort']=='Test_normal')])
    text('''正常 B 与测试正常的 AIT201 中位数相差约 62.10 个原始单位。测试第 2 段的 145,347 个正常点全部被原 R 报警。低原值伴随强负向标准化偏移和较大重构误差，攻击时也有相似现象。该观测不能区分仪表变化、工况变化或其他潜在原因。各自然小时均列明样本数、缺失、恒值、连续跳变和最大跳变时刻。P2 用工段内标准化误差作摘要。

![SWaT 正常时段及误报](figures/swat_hours.png)

[分布全表](swat_distributions.csv) · [自然小时](swat_hourly.csv) · [工作簿及冻结尺度](receipts/swat.json)

### 3.2　单独足够与实际必要

对集合 G 只扣除其原始贡献 c_G=Σ r_j/51。固定分母、原阈值、其他误差与模型输入。c_G>τ 记为充分，R>τ 且 R−c_G≤τ 记为必要。末四列依次为两者兼具、仅必要、仅充分、两者皆非。正常总体一栏以全部 395,172 点为分母，余项仍报指 R−c_G>τ 的点数。''')
    att=read('swat_attribution',segment='all')
    tab('样本组 贡献项 必要数 必要占比 充分数 充分占比 余项仍报 兼具 仅必要 仅充分 皆非',[(r['cohort'],r['unit'],r['necessary_n'],p(r['necessary_rate']),r['sufficient_n'],p(r['sufficient_rate']),r['remaining_n'],r['necessary_and_sufficient_n'],r['necessary_only_n'],r['sufficient_only_n'],r['neither_n']) for r in att if r['cohort'] in ('FP','TP','Test_normal') and r['unit'] in ('AIT201','AIT402','AIT501','P2','P2/P4/P5')])
    text('''**AIT201 对 68,433 个 FP 必要，占 24.2167%。** 直接扣掉该项后仍有 **214,153 个**误报点。单列足以越线的 207,846 点中有大量报警同时能由其他项维持。P2 对 63.65% 的原 FP 必要，合计 P2、P4、P5 时这一比例达 99.46%，但三工段同时对 32.37% 的原 TP 必要。集合有重叠，必要比例不能相加。

仅扣 AIT201 时 TP 减少 1,945 个。事件 21 的覆盖由 695/721 降为 0/721，唯一丢失该事件。对所有列和各工段的减法与直接求其余列之和交叉核验，最大绝对偏差 4.75209×10⁻⁷，阈值判断分歧为零。该分解只能解释冻结分数中的直接贡献，无法表示删掉传感器后模型输出如何变化。没有移除任何输入。''')
    tab('样本组 点数 无需扣除 1列 2列 3列 至少4列',[(r['cohort'],r['n'],r['zero_n'],r['one_n'],r['two_n'],r['three_n'],r['ge4_n']) for r in read('swat_min_columns',segment='all')])
    text('''以上按逐点误差降序扣除至 R≤τ。只需一列即可消除的原误报约占四分之一。逐列、六个单工段与三工段联合的四格计数及占比见 [swat_attribution.csv](swat_attribution.csv)，另见 [最少列数](swat_min_columns.csv) 和 [AIT201 逐事件变化](swat_direct_events.csv)。

## 4　固定通道限幅的收益与代价

### 4.1　正常期冻结

逐个连续片段按时间将正常验证合法端点前 floor(n/2) 行分给 A，余下给 B。SWaT 的 A/B 分别为 49,468/49,469，HAI21 为 92,067/92,067。各通道独立取 A 的线性 q99 作为上限，计算 R_cap=mean_j min(r_j,c_j)。零上限列原样保留，本次 130 列中无零上限。R 和 R_cap 各用自身 B 的线性 q99，严格大于才报警。未作尾概率映射。''')
    tab('数据 评分 B点数 阈值 超过 超阈率 等于阈值 唯一值 重复值所占点数 最大同分数',[(r['dataset'],r['score'],r['n'],f"{float(r['threshold']):.12f}",r['above'],p(r['rate']),r['at_threshold'],r['unique'],r['ties_at_repeated_values'],r['max_tie']) for r in read('cap_normal_B')])
    text('''四组参考均无大规模同分。测试掩码不改变正常参考。[上限明细](cap_limits.csv) · [B 统计](cap_normal_B.csv)

### 4.2　各用自身正常阈值的主比较

WITHOUT_28 仅为长事件敏感性。点级始终使用原始标签，逐事件沿用官方区间。''')
    cm=read('cap_metrics',file='all')
    cm.sort(key=lambda r:(r['dataset']!='swat',r['mask']!='FULL'))
    tab('数据 口径 评分 TP FP FPR Recall AP AUROC Precision F1 命中 等权覆盖',[(r['dataset'],r['mask'],r['method'],r['tp'],r['fp'],p(r['fpr']),p(r['recall']),f(r['aupr']),f(r['auroc']),p(r['precision']),f(r['f1']),hits(r),p(r['mean_coverage'])) for r in cm if r['method']!='cap_fixed'])
    text('''- **SWaT 全量**。原 R 的 282,586 个 FP 减至 40,929，净少 241,657，FPR 下降 61.1524 个百分点。与此同时少 10,197 个 TP，Recall 下降 18.6686 个百分点。36 个事件中 32 个覆盖下降，等权覆盖由 76.25% 降至 36.89%。丢失 6、10、20、21、27、29、30、39、41，无新增。F1 和 AUROC 虽上升，AP 和事件命中都下降。
- **长攻击影响**。第 28 号事件有 34,209 个有效点。限幅后的 39,890 个 TP 中有 33,605 个来自该事件，占 84.24%。只在敏感性统计里排除它，Recall 从 77.79% 降到 30.79%，AP 从 0.196723 降至 0.124982。全量点级召回明显受该事件主导。
- **HAI21**。PURGED64 上 FP 净增 312，TP 少 1,424，41 个事件覆盖下降。FULL 上 FP 也净增 1,009。两种掩码都丢失 T1-E02、T2-E03、T2-E04、T2-E15、T2-E16、T2-E19、T5-E06，无新增。没有证据支持将这一简单限幅处理替换进正式方法。

![SWaT 事件覆盖与丢失](figures/swat_event_coverage.png)

### 4.3　改变贡献与改变阈值分别造成什么

cap_fixed 只把 R_cap 暂放在 R 的原 B 阈值下，作为中间诊断行。最后一步 cap 使用自身 B 阈值。同一步内既有原报警移除也可能有新报警加入。净差不能代替这两个数。''')
    tab('数据 口径 路径 移除FP 新增FP 移除TP 新增TP Δ命中',[(r['dataset'],r['mask'],r['base']+' → '+r['comparison'],r['fp_removed'],r['fp_added'],r['tp_removed'],r['tp_added'],signed(r['delta_event_hits'])) for r in read('cap_steps') if r['mask']!='WITHOUT_28'])
    text('''SWaT 单改贡献后只剩 53 FP 与 22 TP，事件命中为 0。把阈值改为限幅自身的正常 B 分位后，恢复 39,868 TP，同时增加 40,876 FP。HAI21 去重后先减少 3,416 FP，再增加 3,728 FP，最终误报反增。归因和限幅是两个不同问题，后者对所有列执行同一规则并重定正常阈值。

### 4.4　误报段、跨片段一致性和开销

按文件、缺口、标签边界截段，仅用于事后统计。时长单位为秒，每正常小时按实际正常端点数折算。''')
    tab('数据 口径 评分 正常小时 FP每正常小时 连续段数 中位时长 P90时长 最长时长',[(r['dataset'],r['mask'],r['method'],round(float(r['normal_hours']),2),round(float(r['fp_per_normal_hour']),2),r['fp_runs'],r['fp_median'],r['fp_p90'],r['fp_longest']) for r in cm if r['method']!='cap_fixed' and r['mask']!='WITHOUT_28'])
    tab('数据 口径 片段 原FPR 限幅FPR 原Recall 限幅Recall',[(r['dataset'],r['mask'],r['file'],p(r['fpr']),p(s['fpr']),p(r['recall']),p(s['recall'])) for r in read('cap_metrics',method='R') if r['file']!='all' and (r['dataset'],r['mask']) in (('swat','FULL'),('hai','PURGED64')) for s in [one('cap_metrics',dataset=r['dataset'],mask=r['mask'],method='cap',file=r['file'])]])
    text('''SWaT 两段误报点均减少，最长连续误报从 46,321 秒缩短到 1,378 秒，但误报段由 539 增至 3,797。第 2 段的召回损失更大。HAI21 文件 1、3 的 FPR 上升，五个文件的 Recall 全部下降。误报段数不直接等于实际值班通知次数。

额外存储仅计 float64 上限，SWaT 408 字节，HAI21 632 字节。在本机 CPU 上用 8,192 点批量比较 NumPy 均值与逐列裁剪后均值，预热 2 次、重复 10 次。此次每点增量约 0.134 和 0.282 微秒。计时可能受并行负载影响，不含读取、模型或端到端报警开销。

[完整结果](cap_metrics.csv) · [两步分解](cap_steps.csv) · [首报及覆盖](cap_events.csv) · [命中变化](cap_event_changes.csv) · [开销](cap_cost.csv) · [统一事件索引](event_changes.csv)

## 5　执行质量、证据边界与决策

**执行质量。** 先锁定任务书和口径，完成无标签匹配、历史缓存核验与正常参考冻结，再将标签接入评价。历史哈希和计数按精确一致检查，历史指标误差上限 10⁻⁶，原更严检查保留。最终专项测试 28/28 通过，含独立逐窗核对、边界与前驱、数值冲突、零上限、严格等阈值、归因守恒、纯负例删除及结果回读。12 项执行检查通过。首次核验发现原始 float32 分位与先转 float64 的差异，以及 E3 表行序差异。均按存档生产顺序恢复，保留首次失败记录。归因阶段并发日志有一行截断，单项回执与读回校验完整。详见 [重放说明](REPLAY.md) 和 [执行检查](checks.csv)。

**未执行与受限项。** 无时间歧义，未触发额外的仅时间排除。LatentFlow 无已完成的历史种子，未从聚合表反推。旧 SWaT 3B 保持 `FAILED_FUSION_REPRODUCTION`，未修复，也未用于本轮 B。GDN 额外前缀和 HAI21 的时序、元数据限制见第 2 节。P1 的固定目标集合已经历分歧稳定性筛选，S2 与 S3 的差异只适用于相同冻结目标条件。没有将这些诊断解释为独立泛化验证。

**研究判断。** 保留 HAI21 局部 REC 和 S3 持续性两条研究线索。单支 S3 相对 S2 有优势，但融合后的整体排序增量未获支持。SWaT 存在明显多通道共同维持的误报，直接扣项没有因果解释。固定正常期限幅牺牲覆盖，在 HAI21 还多报，不能据此更改正式评分。未启动融合原型。

**保护范围。** 沿用已有冻结数据、分数及逐列误差，未训练、推理、重拟合、重选变量、读取新留出集或进行测试集调参。无 PA、Oracle、POT。未修改正式方法、论文、数据或历史结果，未执行暂存、提交、推送或外部上传。

[机器判定](decision.json) · [协议](protocol.json) · [初始版本与索引](git_before.json) · [输入清单](input_manifest.json) · [基线补充](baseline_inputs.json) · [正常冻结](normal_freeze.json) · [历史重放检查](hai_replay_checks.csv) · [最终完整性](integrity.json) · [交付哈希](delivery_files.json)''')
    write('REPORT.md','\n\n'.join(blocks)+'\n')
    log('report blocks',len(blocks))
if __name__=='__main__':run(report)
