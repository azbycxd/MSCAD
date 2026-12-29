"""Render a fixed-run report. Only sealed tables and audit receipts are consumed."""
from gbase import *
def write(k,s):
    with (R/k).open('x',encoding='utf-8',newline='\n') as f:f.write(s.strip()+'\n')
def fmt(x,typ):
    if x in ('','NA',None):return 'NA' if x=='NA' else '—'
    if typ=='p':return f'{float(x):.4%}'
    if typ=='d':return f'{float(x)*100:+.4f}'
    if typ=='s':return x
    if typ=='i':return f'{int(x):,}'
    if typ=='v':return f'{float(x):+.6f}'
    if typ=='n':return f'{int(x):+,}'
    return f'{float(x):.{typ}f}'
def grid(h,rr):
    return '\n'.join(['| '+' | '.join(map(str,r))+' |' for r in [h,['---']*len(h),*rr]])
def tb(name,fields,d=None,x=None):
    rec=rows(R/(name+'.csv')) if x is None else x
    spec=[z.split('/') for z in fields.split()]
    return grid([j[0] for j in spec],[[fmt(r[k],t) for _,k,t in spec] for r in rec if not d or r['dataset']==d])
def main_tab(d):
    return tb('metrics','方法/method/s AP/AP/6 AUROC/AUROC/6 TP/TP/i FP/FP/i FN/FN/i TN/TN/i 精确率/precision/p 召回率/recall/p F1/F1/6 FPR/FPR/p 命中/hits/i 等权覆盖/avg_coverage/p 后半覆盖/second_coverage/p 最长误报秒/longest_false_s/i B越线率/B_rate/p 测试饱和率/saturation_rate/p',d)
def event_detail(d):
    rows0=take(R/'event_effects.csv',dataset=d)
    ev=take(R/'events.csv',dataset=d,method='MAIN')
    data=[]
    for v in rows0:
        m=one([z for z in ev if z['event_id']==v['event_id']])
        pre=m['pre_alarms']+'/'+m['pre_normal_n'] if m['pre_normal_n']!='0' else 'NA'
        data.append([v['event_id'],v['n'],v['raw_alarms'],v['live_alarms'],v['main_alarms']+(' ✓' if v['main_hit']=='True' else ''),v['extra_TP'],v['second_extra_TP'],fmt(v['delta_second_coverage'],'d'),pre,fmt(v['pre_rate'],'p'),v['rec_route_alarms'],v['joint_route_alarms']])
    return grid(['事件','点数','raw','live','main','新增TP','后半新增TP','后半差pp','前窗报/点','前窗率','R路','J路'],data)
def report():
    r=read(R/'readback.json');e=read(R/'evaluation.json')
    assert r['status']=='PASS' and r['eval_sha']==sha(R/'evaluation.json')
    verify(e['tables'])
    hai=e['data']['hai'];sw=e['data']['swat']
    reply=dict(task='CH4-GUARD-01',status='COMPLETED',primary='MAIN',completed=8,rows=list(g.ROWS),hai_event_goal=hai['pass_all'],swat_goal=sw['pass_all'],
        joint_goals_pass=hai['pass_all'] and sw['pass_all'],recommend_formal_candidate=False,recommend_independent_confirmation=False,
        reason='HAI 四项均达到。SWaT 三项均未达到，保护大量持续正常报警，逐测点粒度的普遍必要性不成立。',
        mechanisms=dict(granularity='HAI 小幅点级收益但事件相同。SWaT 覆盖增加，误报和 AP 代价过大。',protection='两套数据均增加攻击覆盖，SWaT 去 28 仍有后半增量，但正常预报警严重。',S3='HAI 有独立的增量检测价值。SWaT 增加一件，同时误报增加、排序下降，不支持普遍必要。'),
        evidence=e['data'],extra=r['extra'],primary_overwrite=False,method_change=False,training=False,inference=False,ridge_refit=False,test_tuning=False,git_writes=False,
        old_3B='FAILED_FUSION_REPRODUCTION',failed_required=[],skipped_required=[],prior_attempt='首个前缀复核有单行归约末位差。保留首次记录。第二次严格逐列和同形状聚合核对通过，未重跑评分。')
    dump('decision.json',reply)
    out=f"""# CH4-GUARD-01　逐测点背景校正与持续突变保护

**RETROSPECTIVE_DIAGNOSTIC · COMPLETED · 8/8 行 · 唯一主方案 MAIN**

**HAI21 四项全部达到，SWaT 三项均未达到。** 在相同的 MAIN 原始报警界限下，保护在 HAI 多保住 1,194 个攻击点、带回 345 个正常误报点，在 SWaT 多保住 44,463 个攻击点、带回 187,573 个误报点。加入第三章 S3 后，HAI 比独立定阈的 REC 多命中 2 件并提高 AP。SWaT 多命中 1 件，AP 下降且误报增加。现有证据支持 HAI 上的协同增量，**不建议将当前完整方案作为第四章正式候选，也不进入下一次独立确认**。

[研究判定](decision.json) · [主指标](metrics.csv) · [逐事件](events.csv) · [配对差异](pairs.csv) · [共同边界](locked.csv) · [协议](protocol.json) · [重放与核验](REPLAY.md)

## 1　两套主表

每行独立校准。命中分母分别为 50 和 36。覆盖率按事件等权，后半段从零基 floor(n/2) 起算。B 越线率按严格大于阈值计。测试饱和指至少一列严格超过该行 A 参考最大值。

### HAI21 PURGED64

{main_tab('hai')}

### SWaT 2015

{main_tab('swat')}

### 校准与并列

{tb('metrics','数据/dataset/s 方法/method/s B阈值/tau/12 B点/n_b/i 越线/b_gt/i 并列/b_eq/i 测试并列/test_equal/i 饱和点/test_saturated/i 正常误报段/false_runs/i HIGH命中/high19_hits/i HIGH中位/high19_median/p')}

8 行都能正常报警。上尾饱和和分数并列原样保留。SWaT MAIN 与 LIVE 的 B 阈值和越线数量相同，测试报警却相差 232,036 个端点。正常期的报警率没有保证部署期误报率。

## 2　原目标按未舍入值裁决

| 数据集 | 冻结条件 | MAIN 实际值 | 判定 |
|---|---|---|---|
| HAI | 命中 >45 | 47/50 | 通过 |
| HAI | 原工段 REC 的 45 件全部保留 | 45/45，新增 T2-E06、T2-E16 | 通过 |
| HAI | TP ≥5,389 | 6,115 | 通过 |
| HAI | FP ≤4,203 | 2,636 | 通过 |
| SWaT | FP <40,929 | 200,094，高于参照 159,165 | 未通过 |
| SWaT | 静态 S3 的 31 件全部保留 | 27/31，新增 2，丢失 1、13、16、21 | 未通过 |
| SWaT | 36 件等权覆盖不低于静态 S3 | 69.6808% 对 83.1559%，低 13.4751 个百分点 | 未通过 |

**HAI。** 原工段 REC 命中的 45 件全部保留，HIGH19 全中。T2-E20 需 12/119，主行有 68/119，首报延迟 12 秒。其前 119 个连续正常点没有报警。对照静态 S3 与 SHIFT-01，两者都换回了 T2-E20、丢失 T5-E09，原有 47 件保住 46 件。主行漏掉 T2-E05、T2-E14、T5-E09。三者在共同 raw 界限上分别只有 1/123、0/152、5/241，均不够命中。T2-E14 在 MAIN 和 raw 均没有报警点。

**SWaT。** 静态 S3 的 317,803 FP 降至 200,094，减少 117,709，但 FPR 仍为 50.6347%，最长正常连续误报 17,606 秒，约 4.89 小时。原工段 REC 的 34 件丢失 1、3、13、14、16、21。主行全部未命中为 1、3、4、7、13、14、16、21。4、13、16 完全没有报警，raw 在三件分别有 390/390、233/233、276/276。三件均在校正后失去报警信号。该固定界限下 raw 可命中 36 件，但同时有 379,651 个 FP，不能把这一上界当成可用候选。

## 3　逐测点校正、突变保护和第三章证据

### 3.1　逐测点与工段级校正

- HAI 对 STAGE 多 17 TP、少 141 FP，AP 增 0.000540、F1 增 0.006716，AUROC 降 0.003244。两者命中相同的 47 件，STAGE 也以 16/119 命中 T2-E20。逐测点校正有小幅点级收益，没有额外事件收益。
- SWaT 对 STAGE 多 8,979 TP、多命中 9 件，同时多了 193,199 个 FP。STAGE 的 AP 为 0.757164、F1 为 0.774508，主行分别为 0.527376、0.316335。逐测点校正增加了覆盖，但大幅提高了正常报警负担。数据不支持其跨数据集必要性。STAGE 只命中 19/36，保留为消融。

### 3.2　共同界限下保护带回的报警

统一用 MAIN 在正常期确定的逐列原始上界。下表为同一界限的解释掩码，不单独定阈、不进入候选排名。live 与主表 LIVE 的阈值来源不同。

{tb('locked','数据/dataset/s 掩码/method/s TP/TP/i FP/FP/i 命中/hits/i 覆盖/avg_coverage/p 后半覆盖/second_coverage/p 最长误报秒/longest_false_s/i')}

逐点检查 live ⊆ main ⊆ raw，且 main = rec_route ∪ joint_route。无逆序，无遗漏。主行相对 live 只多保留报警。

| 数据集 | 多保住 TP | 多带回 FP | 新增命中 | 后半等权覆盖变化 |
|---|---:|---:|---|---:|
| HAI | 1,194 | 345 | T2-E10、T2-E20 | +17.2230 个百分点 |
| SWaT | 44,463 | 187,573 | 17、25、27、28、29、30、32、36、41 | +55.0234 个百分点 |

HAI 的 MAIN 对独立定阈 LIVE 净增 1,066 TP、219 FP。机制归因只采用上表的同界限差异。SWaT 的同界限 live 只有 12,521 FP，低于 40,929，保护带回了主行 FP 的 {187573/200094:.2%}。由此可见基础跟踪在这个界限下仍有误报余量，实际保护已把余量用尽。

**攻击前警报。** 为每个事件从起点向前取最多等长、同段连续的正常端点。遇到攻击点、段首或缺口即止。前窗不参与调整。SWaT 所命中的 28 件中，23 件从前一正常点至攻击起点持续报警。12 件在可用正常前窗全程报警，分别为 24、29、30、32、33、34、35、37、38、39、40、41。保护新增的 9 件中，25、29、30、32、36、41 的报警跨过起点，其中 29、30、32、41 在正常前窗全程报警。11 和 28 没有可用正常前窗，记 NA。事件覆盖不能直接解释为攻击定位能力。HAI 新增的 T2-E10、T2-E20 的正常前窗越线数均为零。

**保护导致的最长新增正常误报。** 在 main 且非 live 的正常点中，HAI 有 55 段，最长 36 秒，主要为工段 1 的 P1_FT01Z 重构、P1_B3004 与 P1_LIT01 协同分量。SWaT 有 4,339 段，最长 1,736 秒，位于第一段原行 269,528 至 271,263。工段 2 的 AIT201 重构、工段 4 的 LIT401 重构、工段 2 的 AIT202 分歧贡献最大。这里只在实际越线工段统计保护后与未保护校正值的正差，除以完整工段通道数后累加。重构列同时参与 R 和 J 时只计一次。该量描述保留幅度，不能认定测点物理故障或正常切换的因果来源。

{tb('protected_fp_sources','数据/dataset/s 工段/group/i 分量/stream/s 测点/name/s 正差秒/positive_n/i 累积保留量/sum_added/5',x=hai['risk']['major']+sw['risk']['major'])}

### 3.3　保护是否只依赖最长事件

仅在评价时掩去 SWaT 28 号的 34,209 个端点，保留原始评分与后续运行状态。剩余 415,584 点，含 20,412 个攻击点，分母为 35 件。

{tb('swat_no28','方法/method/s AP/AP/6 AUROC/AUROC/6 TP/TP/i FP/FP/i 召回/recall/p F1/F1/6 命中/hits/i 覆盖/avg_coverage/p 后半覆盖/second_coverage/p')}

共同界限保护所增的 44,463 TP 中，33,638 来自 28 号，占 {33638/44463:.2%}。去掉 28 后，共同界限仍多 10,825 TP，事件命中从 19 增至 27。其余 35 件中有 28 件后半段增加了有效攻击报警，共 5,910 点，后半等权覆盖从 14.9242% 升到 68.6626%。这支持部分持续异常被保留，但前窗误报削弱了解释力度。去 28 后主行 AP 为 0.136297，低于 LIVE 的 0.138038，不能推断保护普遍改善了排序。

- 21 号只有 1/721，延迟 701 秒，前窗报警 7/462。raw 为 721/721，说明当前保护未能保住这次持续偏离。
- 27 号从 live 的 93/1,691 变为 1,690/1,691，后半增加 845 个有效点。正常前窗已经有 781/1,691 报警。
- 28 号从 220/34,209 变为 33,858/34,209，后半从 0 增至 17,105/17,105。与上一个攻击紧邻，无连续正常前窗。

### 3.4　S3 的独立价值

两条路径的独有与共同报警按点分解。最后一列仅统计相应分区自身达到 10% 的事件数，分区之间不能累加求命中。正式命中始终先求逐点并集。

"""
    data=[]
    for v in rows(R/'route_overlap.csv'):
        if v['region']=='protected_extra':continue
        z=r['extra'][v['dataset']]['routes'][v['region']]
        data.append([v['dataset'],v['region'],v['TP'],v['FP'],z['events_ge_10pct']])
    out+=grid(['数据','报警分区','TP','FP','分区达到 10% 的件数'],data)
    out+=f"""

- HAI 的 R 路命中 44 件，J 路命中 46 件，逐点并集为 47 件。并集较 R 路补上 T2-E06、T2-E10、T2-E16，较 J 路补上 T2-E20。后者 R 路有 68 个点，J 路为 0。相对独立定阈 REC，MAIN 多 855 TP、323 FP，新增 T2-E06、T2-E16 且无丢失，AP 提高 0.066490。两路相互补充，S3 具有可核对的增量。
- SWaT 的 R 路命中 27 件，J 路和并集均为 28 件。2 号 R 路 35 点、J 路 45 点，并集 46/443，越过 45 点命中线，前窗 0/374。对独立定阈 REC，MAIN 多 1,598 TP、4,454 FP，增加 2 号一件，AP 却下降 0.092143。J 路独有的 2,264 TP 同时关联 49,466 个 FP，不能主张 S3 在 SWaT 上全面占优。
- 两套数据没有出现单路都未达 10% 而靠逐点并集新增命中的事件。J 是 R 加校正后 S3 的联合证据，J 独有报警与单独的 S3 检测器不可等同。rec_route 使用 MAIN 的系统预算，与 REC 消融的独立 B 阈值有区别。

## 4　历史参照和配对

历史固定限幅取 CH4-REF-01 的 cap 行，沿用其自身正常 B 阈值。SHIFT-01 取已存 S3_joint，未重跑。静态 S3 与工段 REC 由旧参考和本轮输入复现。历史聚合与校准可能不同，只用于整体取舍。

{tb('history','数据/dataset/s 历史方法/method/s AP/AP/6 AUROC/AUROC/6 F1/F1/6 TP/TP/i FP/FP/i 命中/hits/i 等权覆盖/avg_coverage/p')}

MAIN 减去对照。Δ覆盖、Δ后半按百分点表示，横线表示空集或历史未报。

{tb('pairs','数据/dataset/s 对照/right/s ΔAP/delta_AP/v ΔF1/delta_F1/v ΔTP/delta_TP/n ΔFP/delta_FP/n Δ命中/delta_hits/n Δ覆盖/delta_avg_coverage/d Δ后半/delta_second_coverage/d 新增/new/s 丢失/lost/s')}

SWaT 比 SHIFT-01 多保留 8 件，同时多 152,677 个 FP。HAI 虽达到既定目标，仍比静态 S3 少 467 TP，AP 下降 0.013508。主方案的结论不因某个消融的高分而改变。
"""
    out+=f"""
## 5　复现、反例和结论边界

1. 输入来自已封存的 SHIFT、CONSTANT、FEAS、REF、v6 及 SWaT 正常期存档。实际读取的历史依赖在[清单](inputs.json)中逐文件锁定。HAI 直接使用 FEAS 逐目标原始分歧，哈希与 CONSTANT、P0-R 已核验路径相同，无需重新计算正常预测。SWaT 从 98,970 个正常端点按名称取得正式 15 列，只剔除一次前 33 点。REC 为 R0 种子 1 的逐测点末端绝对误差，先核对原精度哈希再转 float64，无广播，无 MAD 变换。保留 FIT601 及全部传感器。
2. HAI 79 列、54 目标、4 工段。正常三段依次 43,138、45,298、95,698，分段前半下取整后 A 与 B 各 92,067。先验 401,690 个完整键，再剔除 43,202 个端点，无热启动。测试保留 358,488 点，其中攻击 8,947，正常 349,541。SWaT 51 列、15 目标、6 工段。正常 A 与 B 为 49,468 和 49,469。测试按 T25 独立两段保留 449,793 点，其中攻击 54,621，正常 395,172。按原始文件和段、原行号、整数秒核验，无重复。攻击起止不重置。
3. 每列用 A 的分歧均值取超额正部。16 点非重叠块先评分后更新，完整块中位数在 A 内估中心、上界和五块差分绝对值的 q99。按同段三块最低值跟踪，五块发生足够大的分离时保护指定幅度，强突变可替换，回落按附件解除。每条路径原始分母为完整工段通道数。先在 A 建各列加一经验上尾参考，左插入，系统最大值在 B 定一次线性 q99，严格大于报警。A、B、T 状态独立，只有同段过去完整块能改变下一块状态。详见[原公式](src/MSCAD_CH4_GUARD_01.md)、[任务书](src/CODEX_TASK.md)和[评分核心](src/guard.py)。
4. 先冻结两套正常期状态，再写全部无标签测试评分和哈希，之后才解封标签并评价。AP 采用 average_precision_score，AUROC 使用连续评分。事件使用归档首末秒，按原端点键映射到保留行。命中条件为报警点数乘 10 不低于有效点数。后半段从零基 floor(n/2) 起保留末点。SWaT 10 与 11 的共有端点在各自分母中保留，点级计数按原标签只计一次。事件与点级标签不能相互替代。
5. 旧 R、D3 在 A/B/T 均逐点相等。四个历史锚点的标签、分数、阈值、布尔报警、事件身份与计数精确一致，未舍入指标最大绝对差 1.11×10⁻¹⁶，符合历史 10⁻¹² 容差。测试原始分歧最大绝对差均为 0。SWaT 历史 3B 保留 FAILED_FUSION_REPRODUCTION。
6. 随包 21 项单元测试通过。第一次前缀核验在 HAI 第五段首点发现单行与批量归约相差 5.55×10⁻¹⁷，逐测点相同。[首次诊断](attempt02/prefix_diagnosis.json)和失败记录已保留。仅把核验改为归约前逐列比较前缀，再用完整批量形状比较归约结果。未放宽容差，未重跑评分。两类 Streaming 实现分别从每段首点推进到残尾，全部 808,281 端点吻合。168 个截断检查均通过。原始次序与布尔嵌套逆序均为零，路由并集逐点相等。独立复查了 3,233,124 个评分和 774 条事件记录。
7. HAI PURGED64 清除已识别重叠，不能消除既有时间外推和全文件变量元数据依赖。两套数据均被反复查看，本次为回顾性诊断。未训练、重拟合、新增模型推理、测试选参、删通道、做 PA 或 Oracle，也没有修改历史、方法、论文或 Git 索引，未上传。本轮不主张统计显著、独立泛化或工业适用。

**结论**　保留 HAI 双路径互补和部分持续保护的证据。逐测点粒度没有普遍优势。SWaT 的高误报、事件损失和提前持续报警共同限制当前方案，两个数据集的联合目标不成立。按协议停止。

## 附表　固定 MAIN 界限下的逐事件复核

每行给出同一组界限的报警点数。✓ 代表主行命中。新增 TP 和后半新增 TP 均以 main 相对 live 多出的点与正式标签交集计算。后半差以百分点表示。前窗为 MAIN 在此前连续正常端点上的报警点数与样本数，无连续正常点记 NA。每个对照的独立前窗和延迟详见 [events.csv](events.csv) 与 [locked_events.csv](locked_events.csv)。

### HAI21 全部 50 件

{event_detail('hai')}

### SWaT 全部 36 件

{event_detail('swat')}

[分事件机制](event_effects.csv) · [分区统计](route_overlap.csv) · [去 28](swat_no28.csv) · [最长误报归因](protected_fp_sources.csv) · [正常状态](normal_freeze.json) · [评分校验](attempt02/checks.json) · [完整性](integrity.json) · [交付清单](delivery_files.json)
"""
    write('REPORT.md',out)
    write('REPLAY.md',"""# CH4-GUARD-01 本地复核指南

RETROSPECTIVE_DIAGNOSTIC。原目录已封存，禁止原地重放。实验依赖原始工作树及 Git 只读快照、两份输入附件、历史同源缓存。完整版本和 SHA-256 见 inputs.json、protocol.json、attachment.json 和交付清单。指标使用 Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2。历史工作树变化可能阻止复现，不要替换来源哈希。

本次执行参数见 commands.json 和 logs。以下顺序仅供后续在得到授权的新目录中复核。复制 src、attempt02 下有效的 Python 源码和 attachment.json、git_before.json 到独立的同层时间戳目录，建立空的 logs 和 tmp，设置 TMP、TEMP 指向本轮 tmp，设置 PYTHONUTF8=1、PYTHONIOENCODING=utf-8、PYTHONDONTWRITEBYTECODE=1。所有命令使用 python -B。除单元测试外工作目录为论文项目根。只读独立使用随包入口时应把 A、B、T 路径指向相应数据集目录，状态与评分输出必须是新目录。

1. 进入 src 执行 python -B -m unittest -v，标准错误和输出合并为 UTF-8 logs/unit.txt。无须重新执行开发实验。
2. 在项目根依次执行 src/gbase.py、src/adapt.py freeze、src/adapt.py score。各文件均用新运行目录的完整路径。后两步自动调用原 run_guard.py，两套正常期先共同冻结。只运行一次评分。
3. 后续程序依赖本轮 src 与 attempt02 位于模块搜索路径中。按顺序在同一项目根使用 python -B 执行 attempt02/verify_guard_v2.py、attempt02/evaluate_guard.py、attempt02/readback_guard.py、attempt02/report_guard.py。首个 verify_guard.py 为历史失败核验代码，已由第二次核验替代。原始差异诊断存档不用于评分。本轮文稿内的实数说明仅适用于相同数据和已核对的表格。
4. 最后核对根目录 CSV、各数据集 states/state.npz 和 pred 下键、各行、共同界限、块后状态。seal_guard.py 供本次封存，首次失败记录属于本次执行历史，不必在未来复核时伪造。新目录和时间戳会使日志、路径与部分文件哈希不同。

本次没有对真实数据作额外变体或搜索。预设的 RAW、LIVE 同界限、单路与重叠统计只用于解释，没有新的系统阈值。""")
if __name__=='__main__':action(report)
