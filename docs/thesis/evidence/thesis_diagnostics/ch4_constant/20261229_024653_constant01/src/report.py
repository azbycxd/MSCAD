from assemble import *
def render():
    decision=js(U/'decision.json')
    metrics=rows(U/'metrics.csv'); pairs=rows(U/'pairs.csv')
    out=[]
    def say(s):out.append(s.strip())
    def tablemd(header,values):
        header=header.split()
        lines=['| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)]
        for row in values:
            req(len(row)==len(header),header)
            lines.append('| '+' | '.join(str(v).replace('|','、') if v!='' else '—' for v in row)+' |')
        out.append('\n'.join(lines))
    def fmt(x):return f'{float(x):.7f}'
    def pc(x):return f'{float(x):.4%}'
    def dif(x):return f'{float(x):+.8f}'
    def pp(x):return f'{100*float(x):+.5f}'
    def sgn(x):return f'{int(x):+d}'
    def main_table(d):
        data=[m for m in metrics if m['dataset']==d and m['status']=='COMPLETED']
        tablemd('方法 AP AUROC Precision Recall F1 FPR 命中 平均覆盖'+(' HIGH19' if d=='hai' else ''),[
            [m['method'],fmt(m['AP']),fmt(m['AUROC']),pc(m['precision']),pc(m['recall']),fmt(m['F1']),pc(m['FPR']),m['hits']+'/'+m['events'],pc(m['avg_coverage'])]+([m['high19_hits']+'/19'] if d=='hai' else []) for m in data])
        tablemd('方法 B-q99 B超阈数 B实报率 TP FP TN FN',[
            [m['method'],f"{float(m['threshold']):.12f}",m['B_alarms'],pc(m['B_rate']),m['TP'],m['FP'],m['TN'],m['FN']] for m in data])
    def comparison(sub):
        tablemd('左项 右项 ΔAP ΔAUROC ΔF1 Δ召回 ΔFPR ΔTP ΔFP Δ命中 Δ平均覆盖 新增 丢失',[
            [v['left'],v['right'],dif(v['delta_AP']),dif(v['delta_AUROC']),dif(v['delta_F1']),pp(v['delta_recall']),pp(v['delta_FPR']),sgn(v['delta_TP']),sgn(v['delta_FP']),sgn(v['delta_hits']),pp(v['delta_avg_coverage']),v['new'],v['lost']] for v in sub])
    def focused(file,d,mnames,idset):
        e={(v['method'],v['event_id']):v for v in rows(U/file) if v['dataset']==d}
        def show(v):return f"{v['alarms']}/{v['endpoints']} · {pc(v['coverage'])} · "+('命中' if v['hit']=='True' else '未中')
        tablemd('方法 '+' '.join(idset),[[m]+[show(e[m,j]) for j in idset] for m in mnames])
    say('''# CH4-CONSTANT-01　固定均值对照与 SWaT 验证

**RETROSPECTIVE_DIAGNOSTIC · COMPLETED · 5/5 项核心工作完成**

## 研究问题的答案

1. **HAI21 固定均值下，S3 相对 S2 有点级增量。** AP 提高 0.00660534，AUROC 提高 0.00216888，F1 提高 0.00856316。多检测 81 个攻击点，少误报 87 个正常点。平均事件覆盖提高 1.32564 个百分点。两者均命中相同的 47/50 个事件和全部 HIGH19。
2. **方向分解没有表现出一致的独立优势。** 固定均值下，分开扣均值后 AP 增加 0.00018880，AUROC 下降 0.00005375，F1 下降 0.00038869，TP 多 2 个，FP 多 15 个，命中身份不变。S2 加条件估计后有取舍，S3 加条件估计后在 HAI21 和 SWaT 均未见总体增益。
3. **SWaT 两种 S3 减少了误报点，同时损失攻击覆盖。** 相对工段 REC，固定均值和条件估计分别减少 14,013 和 13,890 个误报点，少检测 287 和 302 个攻击点。两种方法的 AP、AUROC、Recall 均下降，F1 略升。平均事件覆盖略升但均丢失 2、3、14 号事件，命中由 34/36 降到 31/36。FPR 仍在 80% 以上。

程序完成与目标达成分开判定。两项 HAI 新增行均因丢失 T2-E20 未通过原目标。未替换主方案，未据此认定创新点或统计显著性。

## 1　HAI21 PURGED64

401,690 个历史端点按冻结掩码保留 358,488 个，含 8,947 个攻击点、349,541 个正常点。全部 50 个事件的有效分母完整。先核对历史七行逐点分数、阈值、事件身份与历史结果，再合并两个新行。B 有 92,067 个端点。平均覆盖对每个事件等权。''')
    main_table('hai')
    say('''### 1.1　任务书指定的八项配对

均为左项减右项。召回率、FPR 和平均覆盖的差值按百分点表示，AP、AUROC 和 F1 用原始差值。配对基于未舍入值。''')
    comparison([r for r in pairs if r['dataset']=='hai'])
    say('''**比较边界。** 固定均值下比较 S3 与 S2，可直接检验同一工段规则下的判据差异。比较两种新行与旧 REC+S3 时，聚合位置和校准对象均发生改变，整体收益不能单独归于方向分解或工段位置。

**方向分解。** H+C 等于绝对预测分歧。H 和 C 各自减均值并截取正部之后，一侧的不足量不能抵消另一侧的超出量。因此与先合并再扣均值一般不等价。该差异没有带来稳定的指标优势。

**条件估计。** S2 的 AP 增加 0.00127598，少 16 个 FP，同时少 21 个 TP，AUROC、F1 和平均覆盖均下降。S3 相比自己的固定均值行少 32 个 TP、多 143 个 FP，AP 和 F1 分别下降 0.00156681、0.00714736。两项条件对照的事件集合均不变。

### 1.2　仅作解释的上轮配对

下表复核上轮已存 changes.csv。不得用其中一行代替固定均值下的方向对照。''')
    comparison(rows(U/'historical_pairs.csv'))
    say('''在条件估计设定下，方向分解的 AP 增量仅 0.00002061，F1 略升且召回下降。在方向分解固定时，相对常量期望改为条件期望使 AP 和 F1 均下降。把不同的条件设定分开后，未获得方向分解具有一致增益的证据。

### 1.3　原目标逐项判定''')
    hp={m['method']:m for m in metrics if m['dataset']=='hai'}
    tablemd('方法 命中>45 保留原45件 TP≥5389 FP≤4203 相对工段REC的ΔFP event_goal',[[n,hp[n]['hits']+' 通过',str(v['retained_stage_REC'])+'/45 未通过',hp[n]['TP']+' 通过',hp[n]['FP']+' 通过',sgn(v['net_FP_vs_stage_REC']),str(v['event_goal']).lower()] for n,v in decision['HAI_event_goals'].items()])
    say('''两个新增行相对工段 REC 新增 T2-E06、T2-E16、T5-E09，丢失 T2-E20。相对旧 REC+S3，新增 T2-E19、T5-E09 且无丢失。原 direction_conditional 的历史 event_goal=false 保持不变。

### 1.4　重点事件的报警点数、覆盖率和命中''')
    focused('hai_focus_events.csv','hai',order,['T2-E14','T2-E20'])
    say('''T2-E14 至少需要 16 个报警点，九行最多 2 个，均未命中。T2-E20 至少需要 12 个，只有工段 REC 命中。两个新增行都只有 3 个报警点。没有根据单个事件调整评分。

## 2　SWaT 2015

保留全部 449,793 个合法端点，包括 54,621 个攻击点与 395,172 个正常点。保留 36 个事件，包括第 28 号长事件。R_raw 是 REF-01 的全局未校准 REC，使用原始 B-q99，仅作背景。stage_REC 是 F 的 R_real 工段基线。B 有 49,469 个端点。''')
    main_table('swat')
    say('''### 2.1　SWaT 指定配对

同样按左减右，率差及覆盖差为百分点。''')
    comparison([r for r in pairs if r['dataset']=='swat'])
    say('''两种 S3 的 FPR 相对工段 REC 分别下降 3.54605 和 3.51493 个百分点，仍高于背景全局 REC 的 71.5096%。两者保留相同的 31 个事件。条件估计较固定均值多 123 个 FP，少 15 个 TP。未出现更好的排序，不能认定条件关系估计能缓解严重误报。

### 2.2　丢失的事件''')
    focused('swat_lost_events.csv','swat',['stage_REC','S3_constant','S3_conditional'],['2','3','14'])
    say('''三件事件分别至少需 45、39、44 个报警点。两个 S3 均未达到命中线。平均覆盖为 36 件事件覆盖率的算术平均，其他事件的覆盖增加可以抵消这三件的损失。事件命中数只按逐事件是否达标统计。

### 2.3　严格超阈和并列''')
    tablemd('方法 低于阈值 等于阈值 高于阈值',[(r['method'],r['lower'],r['equal'],r['above']) for r in rows(U/'swat_B_ties.csv')])
    say('''两种 S3 的 B-q99 相同，阈值上恰好有 406 和 414 个并列点。采用严格大于，实际超阈比例约为 0.32% 和 0.33%。因此各方法均按 B-q99 报警时，B 上的实际报警负担也不完全一致。没有添加扰动、调整分位或在测试上匹配误报率。

**可选行阻断。** SWaT S2_constant 为 BLOCKED_MISSING_NORMAL_S2。仅检查上轮核验记录及直接指向的存档。未有同源逐目标原始 S2 或正常期对齐观测与跨变量预测。自预测不是 S2 的必需输入。该行的指标在 metrics.csv 留空。S3 只需原始双预测分歧，无需观测。旧 SWaT 3B 继续保留 FAILED_FUSION_REPRODUCTION，没有重做、比较或修复。

## 3　数据、公式与复核

- 原型位于 scripts/thesis/07_local_fusion/mscad_fusion.py，核实与 original 压缩包内源码逐字节相同。只复用纯函数。正式 REC 为 R0 seed 1 的末端绝对误差矩阵。全部 HAI 79 列、54 目标、4 个工段，SWaT 51 列、15 目标、6 个工段，含 FIT601。没有预测器的列继续贡献工段重构项。
- HAI 正常来源为 RECONSTRUCTED_NORMAL_V6。三段分别由原始 30 起点按 valid 取 63 起点，对齐 43,138、45,298、95,698 行。当前观测取 Q、V 的 z。SWaT 正常从 ABL d2 的 25 个候选按名称选出正式 15 目标，全长 98,970 个点先核对旧尺度与 Stage D，再按唯一验证段去前 33 行，得到 98,937 行。F.z 仅用于校验。测试按 T25 两个片段独立从 63 起点对齐，V 的 0、1 分别对应 F 的 1、2。保留 298,774、151,019 行。
- S2 原始量为 |x−c|，S3 为 |a−c|。固定均值用各自正常 A 逐目标算术均值，增量取超出部分。条件估计在 A 上逐目标按原型计算非负斜率和自由截距，恒定重构列斜率取零，期望下限为零。未做原始分歧的预标准化。工段值等于全部通道的平均重构误差加目标增量和除以该工段全部通道数。
- A 的每列工段值升序排列。以左侧搜索位置 k 计算 −log10((1+n−k)/(1+n)) 并取工段最大值。每种评分各自在 B 上求线性 q99。AP 使用 average_precision_score，AUROC 和 AP 均用连续评分，保留并列。严格大于才报警。命中条件为 10×报警点数≥事件有效端点数，点级标签取原始存档，未由事件反推。
- 10 项小数组测试通过。通用入口在 HAI 全正常期的 S3 条件工段值与原型精确一致，在 358,488 个 PURGED64 端点上分数和报警也逐点一致。两个固定均值分支另以直接扣减逐元素和逐工段核对。两套测试期的 v6 原始分歧与共享预测计算结果最大差均为 0。SWaT 工段基线的 B 数组哈希、测试分数哈希、各工段局部值与原归档精确一致。
- 正常参数和阈值已先于测试冻结，两套无标签评分均落盘后才进入评价。HAI 七行、SWaT 工段及全局背景均与未舍入历史值核验，历史指标差不超过 10⁻¹²，计数与可用的逐点报警严格一致。HAI 仅去除已确认的输入重叠，原有时间顺序及元数据依赖仍在。结论仅适用于当前回顾性协议。
- 保留两项实现修正。首次保存 HAI 无标签分数时 file 列名与 NumPy 的参数重名，改用标准 NPZ 成员逐一写入，原失败空文件未用作输入。首次读取历史 CSV 核验时数值是字符串，现解析为浮点再按原精度检查。无参数、方法、目标或容差变化。完整痕迹见 [重放说明](REPLAY.md) 及 logs 目录。
- 无训练、微调、Ridge 重拟合、模型前向、测试调参、PA、Oracle 或新留出集。没有更改论文、历史结果和正式脚本，未暂存、提交、推送或上传。

[执行判定](decision.json) · [协议](protocol.json) · [输入清单](input_manifest.json) · [正常冻结](normal_freeze.json) · [指标](metrics.csv) · [配对](pairs.csv) · [历史解释对照](historical_pairs.csv) · [逐事件](events.csv) · [重点事件](hai_focus_events.csv) · [完整性](integrity.json) · [交付摘要](delivery_files.json)''')
    with (U/'REPORT.md').open('x',encoding='utf8') as h:h.write('\n\n'.join(out)+'\n')
    log('report sections',len(out))
if __name__=='__main__':runner(render)
