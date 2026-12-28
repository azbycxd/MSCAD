"""RETROSPECTIVE_DIAGNOSTIC. Chinese report for this run, using only sealed CSVs and receipts."""
from protect import *
from datetime import timedelta
log('python -B src/report.py')
dec=jread(RUN/'decision.json');man=jread(RUN/'input_manifest.json')
require(sha(RUN/'input_manifest.json')==dec['inputs_sha256'] and dec['status']=='FAILED','scope')
integrity=jread(RUN/'integrity.json')
require(sha(RUN/'integrity.json')==man['protection']['sha256'] and integrity['status']=='COMPLETED','protection')
for k,v in jread(RUN/'snapshots/08_tables.json')['tables'].items():require(sha(RUN/k)==v['sha256'],k)
M=rows(RUN/'metrics.csv'); P=rows(RUN/'decomposition.csv'); T=rows(RUN/'ties.csv')
events=rows(RUN/'event_coverage.csv')
def fmt(x,style='.6f'):return format(float(x),style) if x!='' else '—'
def pc(x):return fmt(x,'.6%')
def table_md(h,rr):
    line=lambda row:'| '+' | '.join(map(str,row))+' |'
    return '\n'.join([line(h),line(['---']*len(h))]+[line(r) for r in rr])
def path_table(metric):
    return table_md(['数据集','路径','原始','校准','取最大值','校准变化','合并变化','总变化'],[
        [r['dataset'],r['path'],*[fmt(r[k]) for k in ['raw','calibrated','fused']],*[fmt(r[k],'+.6f') for k in ['calibration_change','merge_change','total_change']]]
        for r in P if r['stage']=='P0-2' and r['metric']==metric])
def metrics(mode):
    return table_md(['数据集','序列','阈值','AP','AUROC','精确率','召回率','F1','FPR','命中'],[
      [r['dataset'],r['score'],*[fmt(r[k]) for k in ['threshold','aupr','auroc','precision','recall','f1','fpr']],r['event_hits']+'/'+r['event_total']]
      for r in M if r['threshold_mode']==mode and r['status']=='COMPLETED'])
def tm(ds,score,group='ALL'):return next(r for r in T if (r['dataset'],r['score'],r['group'])==(ds,score,group))
def ties():
    out=[]
    for ds in ('HAI21','SWaT'):
        for b in ['REC','S3']:
            r=tm(ds,'RAW_'+b);c=tm(ds,'CAL_'+b)
            f=pc(tm(ds,'REC_PLUS_S3')['mixed_fraction']) if ds=='HAI21' else '—'
            out.append([ds,b,c['saturated_n']+'/'+c['n'],pc(c['saturated_fraction']),pc(r['mixed_fraction']),pc(c['mixed_fraction']),f])
    return table_md(['数据集','分支','严格上限点数','饱和率','原始混合并列','校准混合并列','融合混合并列'],out)
def fullties():
    return table_md(['数据集','序列','唯一值','最大并列','并列组','并列点','混合组','混合点','非上限新并列点'],[[r[k] or '—' for k in ['dataset','score','unique_values','largest_tie','tie_groups','tie_points','mixed_groups','mixed_points','merged_other_points']] for r in T if r['group']=='ALL'])
def saturation():
    return table_md(['数据集','分支','A 长度','A 最大值','证据上限','正常饱和','攻击饱和','等于最大值'],[
       [r['dataset'],r['branch'],r['reference_n'],r['reference_max'],fmt(r['ceiling']),
       *[u['saturated_n']+'/'+u['n']+' ('+pc(u['saturated_fraction'])+')' for u in [tm(r['dataset'],r['score'],g) for g in ['NORMAL','ATTACK']]],r['equal_max_n']]
       for r in T if r['group']=='ALL' and r['score'].startswith('CAL_')])
def counts():
    return table_md(['事件','分母','最低报警数','历史 REC','共同 REC','共同 S3','REC 独有','S3 独有','均报警','均未报','并集'],[[r[k] for k in ['event_id','valid_count','required_alarms','historical_rec','shared_rec','shared_s3','rec_only','s3_only','both','neither','union']] for r in events if r['event_id'] in ['T2-E06','T2-E14','T2-E16','T2-E19']])
def timeline():
    data=[]
    for ds,s in man['dataset_evidence'].items():
        for x in s['normal']['segments']:
            data.append([ds,x['file'],x['validation_start'],x['end_exclusive'],x['points'],str(x['A']),str(x['B']),x['A_length'],x['B_length']])
    return table_md(['数据集','文件或段','验证起点','右开终点','共同点','A 闭区间','B 闭区间','A 长度','B 长度'],data)
def cn(x):
    # PowerShell emits a seventh decimal place. Preserve original receipt, render to whole seconds.
    x=(x[:26]+'+00:00') if x.endswith('Z') else x
    return datetime.fromisoformat(x).astimezone(timezone(timedelta(hours=8)))
log('report formatting only: support 7-place PowerShell UTC after initial parser error, unchanged source receipts and tables')
stamp=cn(now());first=cn(man['prior_stop']['initial_state']['utc']);begin=cn(man['invocation_utc'])
def duration(x):
    minutes,seconds=divmod(int((stamp-x).total_seconds()),60)
    return f'{minutes} 分 {seconds} 秒'
assert len(events)==50 and len(M)==22 and dec['checks']['FAILED']==1
s=fr"""# MSCAD 双分支异常检测回顾性诊断

**RETROSPECTIVE_DIAGNOSTIC　·　整体 FAILED　·　{RUN.name}**

保留 HAI21 完整的校准与融合诊断、SWaT 单分支诊断和两套数据的历史事件核对。SWaT 正式融合未通过复现。两套数据均缺正常期 S2 逐点分数，不能量化把 S2 换成 S3 后的融合增量。本文只评估已看过的测试结果。

## 1　HAI21 融合新增和丢失了哪些事件

**新增 T2-E06，丢失 T2-E19，T2-E14 仍漏检。** 历史 REC 和正式融合各命中 45/50，共同命中 44，新增 1，丢失 1，共同漏检 4。三项事件均出自 test2.csv.gz。先按文件与事件编号核对原表，再对通过复现的端点复算。每个事件要求报警数至少达到有效端点数的 10%。

{counts()}

- **T2-E06** 的历史 REC、共同阈值 REC、最终并集覆盖率依次为 8.59375%、3.125%、50%。S3 单独 128/256 已超过 26 点门槛，其中独有 120 点。
- **T2-E19** 的覆盖率依次为 12.605042%、4.201681%、4.201681%。从历史 REC 换到校准后共同工作点时，报警已从 15 降到 5，S3 无报警补入。共同阈值下取最大值没有删掉 REC 的报警。
- **T2-E14** 需要 16/152。历史单支 S2 报警 1 点、S3 报警 23 点，历史 REC 与正式融合均为 0。历史 S3 命中不能直接推到共同融合阈值。
- 同一条融合报警线下，REC、S3 和并集分别命中 43、41、45 个事件。并集相对共同 REC 新增 T2-E06 和 T2-E16。T2-E16 在历史 REC 下已有 15/65，故不列为相对历史 REC 的新增。

依据为 [event_pairs.csv](event_pairs.csv) 中 HAI21 的 RAW_REC → REC_PLUS_S3、[event_coverage.csv](event_coverage.csv) 中上述 ID 及 [event_endpoint_counts.csv](event_endpoint_counts.csv) 的 T2-E14 行。

## 2　排序变化发生在哪一步

表内 AP 为 average precision，沿用项目 AUPR 口径。差值先用未舍入数计算。横线代表依赖检查未通过，下同。

{path_table('aupr')}

{ties()}

- **SWaT** 的 CAL_REC 已降至 0.206775，略高于 3B 历史融合 AP 0.206747。已确认在校准阶段出现大幅下降。上限组同时容纳 145910 个正常点和 41045 个攻击点，此外 262151 点落入合并不同原始分数的普通阶梯。正式融合复现失败，未用历史值补算第二步或总变化，不能给最大值合并分配损失比例。
- **HAI21** 的 REC 路径两步 AP 均增加，S3 路径也有增益。共同端点上的排序改善和事件净增量是两个问题。分数映射单调不减，阶梯会合并原先不同的分数。并列可以改变 AP，不能由饱和率推导因果占比。

依据为 [decomposition.csv](decomposition.csv) 的 P0-2、aupr 行和 [ties.csv](ties.csv) 的 ALL 行。混合并列比例以同时包含正常和攻击标签的精确等值组内全部端点数除以该数据集有效端点数。

## 3　固定 REC 换用 S2 或 S3 的增量

| 数据集 | 方案及证据 | AP | F1 | FPR | 命中 | 相对历史 REC 的净变化及交换 |
|---|---|---:|---:|---:|---|---|
| HAI21 | REC_PLUS_S2 缺正常参考 | — | — | — | — | — |
| HAI21 | REC_PLUS_S3 已复核 | 0.617897 | 0.617350 | 0.012627 | 45/50 | 0，新增 T2-E06，丢失 T2-E19 |
| SWaT | REC_PLUS_S2 缺正常参考 | — | — | — | — | — |
| SWaT | REC_PLUS_S3 仅历史 3B | 0.206747 | 0.260789 | 0.692531 | 28/36 | −1，无新增，丢失 ID21，仅表级 |

**两套数据的 ΔAP、ΔF1、ΔFPR 和两种融合之间的逐事件交换均不可得。** ΔAP 的方向固定为 REC_PLUS_S3 减 REC_PLUS_S2。缺正常 A 的 D2 经验分布和同端点配对 B，不能给出 τ₂。未借用 τ₃，未以 Test 或原始 S2 指标替代。SWaT 另受正式融合失败限制。[fusion_comparison.csv](fusion_comparison.csv) 按数据集和指标列出可用侧与缺口，[fusion_event_pairs.csv](fusion_event_pairs.csv) 仅有表头。

单支比较能确认 HAI21 的 S2 → S3 为 AP 0.555541 → 0.570193，40 → 44 个事件。SWaT 为 0.531623 → 0.167510，均命中同样 2 个事件。接入 REC 后是否仍有这些差异，现有数据无法回答。见 [metrics.csv](metrics.csv) 的 HISTORICAL、RAW_S2 / RAW_S3 以及 [event_summary.csv](event_summary.csv)。

## 4　论文表述可以支持到何种程度

**第三章判据分析。** 可写明 HAI21 冻结目标上双预测分歧相对跨变量观测残差的单支四项事件增益，同时列出 SWaT AP 下降和相同事件命中。正式筛选曾使用 S3 稳定性，比较以这组目标为条件。不能据此认定 S3 普遍更优、具有独立的融合增量或已排除筛选影响。v6 的 sensitivity_skill_only.csv 仅核实存在及范围。

**第四章融合分析。** 可给出 HAI21 的逐步 AP、阈值切换、事件交换及正常点新增报警。与历史 REC 相比，融合 FPR 从 0.016133 降至 0.012627，但同一阈值下相对 CAL_REC 增加 1690 个正常报警，两个参照口径须分开。SWaT 可报告校准后的并列和排序下降，历史 ID21 的丢失只说明事件身份。对最大值步骤的归因、跨数据集普遍改善、显著性与独立验证结论均应保留。未改论文或注册表。

**FIT601 只做可用性检查。** SWaT 的 ABL1 d2_no_gate/swat 下 validation_scores.npz 和 test_scores.npz 保留 FIT601 及其余目标的逐点 S3 分歧数据。结合目标顺序、正式尺度、时间映射和已核实标签，S3 聚合及分段 A/B 的文件条件具备。正常 S2 仍缺件。未剔除、屏蔽、降权或计算剔除后的任何分数。详见 [SWaT 绑定快照](snapshots/04_binding_swat.json) 中 fit601。

## 5　执行状态、异常与恢复

| 阶段 | HAI21 | SWaT |
|---|---|---|
| 输入与正式定义比对，REC / S3 正常参考及端点绑定 | COMPLETED | COMPLETED |
| 已有事件表核对 | COMPLETED | COMPLETED |
| REC、S3、S2 单支核验与 REC、S3 校准分析 | COMPLETED | COMPLETED |
| 正式融合复现及 P0-2 完整分解 | COMPLETED | FAILED |
| P0-1 两套融合直接对照 | BLOCKED | BLOCKED |
| 专项测试、输入保护及结果表复核 | COMPLETED | COMPLETED |
| 按数据集汇总 | PARTIAL | FAILED |

1. **关键失败。** [checks.csv](checks.csv) 的 SWaT / REPRODUCTION / REC_PLUS_S3_auroc 行记录 3B 预期 0.7083750969633809、回放 0.7083902505978713、绝对差 0.000015153634490450152，超过 0.000001。该项为标量，第一个及最大失败键均为此项。立即停止后续依赖核验，未发布该回放的融合指标、共同报警线拆解或融合贡献。需先恢复同批 3B 的逐端点 D3、两支证据、F4 及端点键，核对预处理精度、正常参考与版本，按原门槛再核验。
2. **两处 BLOCKED_MISSING_NORMAL_S2。** 先恢复同版外部正常验证 D2 序列，或含 z、pred_cross、目标名、尺度与段内键的完整正常期归档。需覆盖每段 A 与按时序配对的 B。若无存档且需要重新推理或拟合，应另行授权。当前只确认本机所查目录缺失。路径、生产脚本和恢复要求见 [missing_inputs.csv](missing_inputs.csv) 与 [检索快照](snapshots/03_search.json)。
3. **程序和实验检查分开。** 新增指标前 18 项通过，结束后 27 项通过，后者包含前者及 9 项回读检查。374 条证据核对中 328 PASS、40 DIAGNOSTIC、5 NOT_AVAILABLE、1 FAILED。不可核验项包括两份同路径原始逐点档、两套正常 S2 和 SWaT 失败后跳过的融合分析。已验证 {integrity['files']['unchanged']}/{integrity['files']['before_count']} 个输入 SHA256、14 张表的行数与哈希、事件初稿及快照链接。Git 原有工作区与暂存区保持原状，仅新增未跟踪的根目录任务书和被忽略的独立诊断目录。

- 输出目录　§{RUN}§
- 中文报告　§{RUN/'REPORT.md'}§
- 状态文件　§{RUN/'decision.json'}§
- [输入清单](input_manifest.json)　[检查明细](checks.csv)　[保护结果](integrity.json)　[运行日志](run.log)　[新增文件清单](delivery_files.json)

---

## 6　原表与端点证据

先读取 3B 的 manifest、summary、cross_dataset_metrics 及两份事件表并保存 SHA256。HAI21 用文件与事件 ID，SWaT 用官方事件 ID 和闭区间起止时间。只用 rec_hit_rate、dual_hit_rate、tail_fusion_hit_rate 与 v6 单支记录。先落盘的 [event_pairs.csv](event_pairs.csv) 共有 258 行 EVENT_TABLE_ONLY。随后在 [event_pairs_verified.csv](event_pairs_verified.csv) 独立保存 222 行有效回放配对，HAI21 150 行，SWaT 72 行。未从比例反推 SWaT 融合报警数。

{table_md(['数据集','方向','共同命中','新增','丢失','共同漏检','净变化'],[[r[k] for k in ('dataset','direction','BOTH_HIT','GAIN','LOSS','BOTH_MISS','net')] for r in rows(RUN/'event_summary.csv')])}

- HAI21 的 REC → 原始 S3 新增 T2-E06、T2-E14、T5-E09，丢失 T2-E10、T2-E11、T2-E19、T4-E05。
- HAI21 的原始 S2 → 原始 S3 新增 T1-E04、T2-E14、T2-E15、T5-E06，无丢失。
- SWaT 逐事件表的 REC → 正式融合为 29/36 → 28/36，仅 ID21 从 97.780860% 降到 0.138696%。未对 ID21 作共同阈值分支归因。两套数据的完整事件分母和已核实报警数见 event_endpoint_counts.csv。

## 7　校准、并列与报警

### 7.1　AUROC 的两步变化

{path_table('auroc')}

HAI21 两条路径的 AP、AUROC 差值均在未舍入值上闭合，误差为 0。相对 S3 的融合 AUROC 下降 0.014484，AP 则上升 0.047703。两项指标的方向并不总一致。

### 7.2　上限与普通阶梯

{saturation()}

{fullties()}

上限条件为原始值严格超过参考最大值，等于最大值仍计入上尾。新增并列指同一个校准值包含至少两个不同原始值。以 SWaT REC 为例，439110 个唯一值降至 4002 个，423420 个端点属于混合并列组。上限与普通阶梯均抹去了部分原始次序。各类别分母、原有并列和混合新并列的完整明细见 ties.csv。

### 7.3　三种工作点

**历史阈值。** 仅列本轮通过复核的结果，SWaT 历史融合单列于第 3 节。

{metrics('HISTORICAL')}

**各自正常 B 的 q99。** 以下是相同定阈值规则下的诊断，不写回历史值。

{metrics('OWN_B_Q99')}

**共同融合阈值。** HAI21 的 401690 个端点均满足融合报警等于两支报警的逻辑或。50 个事件内，REC 独有、S3 独有、共同报警、均未报警四项计数守恒。

{metrics('SHARED_FUSION_TAU')}

{table_md(['范围','端点','REC 较高','S3 较高','等值','同时饱和','相对 REC 抬分','抬分比例','新增报警','新增报警占比'],[[r[k] for k in ['group','n','rec_gt_s3_n','rec_lt_s3_n','rec_eq_s3_n','both_saturated_n','raised_n']]+[pc(r['raised_fraction']),r['added_alarms_n'],pc(r['added_alarms_fraction'])] for r in T if r['score']=='REC_PLUS_S3'])}

同时饱和属于等值组中的子集。S3 使 94158 点获得更高证据，其中 2793 点新增报警。1103 个攻击点和 1690 个正常点越线。报警比较采用严格大于，事件命中采用不低于 10%。逐事件工作点见 [event_working_points.csv](event_working_points.csv)，混淆矩阵见 metrics.csv。

## 8　输入、冻结和异常追溯

本地 §{ROOT}§，分支 §{man['local']['branch']}§，HEAD §{man['local']['head']}§。参考仓库 §{REF}§，参考提交 §{BASE}§。核对 13 个相关源文件与参考 Git 对象的字节、5 项发布证据、15 条 A2 关联。正式脚本只读，未调用历史 runner。根目录任务书与下载原件字节一致，SHA256 为 §{integrity['files']['brief_sha256']}§。

- REC 取 seed 1 已存 endpoint MAE，核对 checkpoint、scaler 与分段来源。S2 为标准化当前观测与跨变量预测的绝对残差，S3 为两种预测的绝对分歧。各用自身完整正常验证端点的目标中位数和稳健尺度，目标间取正部最大值。S3 使用正式分组参考，未在 A 重新估计尺度。
- v6 存档按目标名重排，HAI21 从 56 个候选映射到冻结 54 个，SWaT 从 25 个映射到 15 个。S3_formal 和 S3_replay2 的 dtype、shape 和字节一致，两套数据共同预测源的原始、目标标准化及全局分歧最大差均为 0。此结论限于 v6 存档内部。
- ABL1 stage_D_scores.npz 提供与 v6 哈希相符的 S3 配对序列，E1 保存的正式 A 排序数组提供经验分布。正常段最大滞后 30，若从 30 开始只再裁 33 点。每段从 63 开始配对，前一半向下取整入 A，其余入 B。两个分支在 B 内保持时序配对，先取逐点最大值再按线性插值求 q99。

{timeline()}

HAI21 正常 A/B 为 92067/92067，SWaT 为 49468/49469。用 A 中大于等于待查分数的点数加一，除以 A 长度加一，再取负十进对数。两套 B 的融合阈值分别为 2.3820453461309685 和 2.3911370739084905。SWaT 原始 REC 的 float32 阈值 0.18396227061748505 保持不变，转为 float64 后的对照 0.18396223545074458 仅作来源核验。

HAI21 按五份 Test 文件保留 401690 个合法端点，SWaT 按两段保留 449793 个，未跨文件或断点。逐点核验复合键、时间戳、有效掩码与原标签。正常统计、阈值与输入、目标、端点哈希均在新增 Test 指标前冻结。详见 snapshots 下 03_normal、04_binding、05_reproduction 系列。

### 8.1　不同来源不能互换

同路径原始 3B 测试逐点档不可用。已验证的 v6 重放和 E2-R1D 重建分别核对。A2 的 F4 使用 E2，F3 为旧稳健标准化，不能把 A2 和 E2 计为两份独立原始证据。

| 数据集 | E2 与 v6 原始 D3 不同点 | 上尾计数不同点 | 分支证据不同点 | 最大值分数不同点 | 融合报警不同点 |
|---|---:|---:|---:|---:|---:|
| HAI21 | 396612 | 9253 | 9253 | 1896 | 0 |
| SWaT | 449793 | 103117 | 103117 | 19256 | 0 |

上述是复现检查中的跨存档对照。SWaT 第一处最大值分数差异为段 0 局部 63，最大差 0.03207036827455978 位于段 0 局部 42183。原始 D3 最大差 0.8635878833010793 位于段 0 局部 162019。STAB seed 1 的融合序列与 v6 在 HAI21 相同，在 SWaT 有 19256 个不同点。这些位置不能当作相对缺失原档的首差位置。相同报警也无法证明排序等价。3B 与 v6 的 SWaT 变换前后精度转换顺序值得核实，现有证据不足以认定是根因。

E1 与 v6 对应的排序 S3 正常 A 有极小数值差别，HAI21 共 4891 处，最大约 1.00×10⁻¹¹，SWaT 共 15896 处，最大约 1.71×10⁻¹⁰。固定查询值后，B 和 Test 的上尾计数、证据和报警均未发生变化。见 [archive_differences.csv](archive_differences.csv) 和 checks.csv 的 D3_A_ordered_separate_paths、B_E1_vs_v6A 行。

### 8.2　第一次停止与输入保护

首次运行 §{OLD}§ 在两份 seed 1 的 metrics.json 元数据摘要与旧清单不符时停止并原样保留。仅在内存把 training_runtime_seconds 对应行的 null 和 LF 还原为 0 和 CRLF，两份文件分别重现清单中的原 SHA256，其他字段相同。新目录将这两个未用于计分的摘要单独标为 DIAGNOSTIC，实际分数、阈值、模型与尺度来源另行按哈希核对。未改动任何旧文件或放宽正式复现条件。

## 9　复核方法与交付范围

北京时间首次检查 {first:%Y-%m-%d %H:%M:%S}，当前目录启动 {begin:%H:%M:%S}，报告生成 {stamp:%H:%M:%S}。至生成报告含首次停止共 {duration(first)}，当前目录 {duration(begin)}。具体阶段时间采用 UTC。报告初次排版遇到 PowerShell 七位小数时间戳与 Python 3.10 的格式兼容问题，仅在显示时处理精度，原始时间和全部结果表保持不变。Python 与依赖版本、输入 shape、dtype、冻结时间、SHA256 对象和命令见 input_manifest.json 与 run.log。测试覆盖尾概率、精确并列、非有限数、段边界、错序、重复、缺列、阈值等号、事件整数判定、OR、差值闭合、独立 B 阈值、阻断模拟及结果回读。

以下 PowerShell 命令仅用于**另建空白运行目录**后复核分析，禁止在已交付目录内重跑。新目录放在同一父路径下，只复制 src 和 tests 子目录。原次用 PowerShell 采集 Git 与 3B 五份摘要，prepare_fresh.py 提供等价设置。每步异常都应按依赖规则停下，不应手动跳过。gates.py 会将各数据集的失败写入独立快照，后续脚本仅执行许可子项。

§§§powershell
# 新目录为当前工作目录
$py = '{sys.executable}'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = (Join-Path (Get-Location) 'src') + ';{V/'_deps'}'
$env:TEMP = Join-Path (Get-Location) 'tmp'
$env:TMP = $env:TEMP
& $py -B src/prepare_fresh.py
if ($LASTEXITCODE) {{ throw 'setup stopped' }}
foreach ($step in 'start','binding','gates','diagnose','comparator','collect') {{
    & $py -B "src/$step.py"
    if ($LASTEXITCODE) {{ throw $step }}
}}
& $py -B src/test_run.py after
if ($LASTEXITCODE) {{ throw 'readback stopped' }}
& $py -B src/protect.py
§§§

start.py 顺序执行输入盘点、HAI21 与 SWaT 事件核对、前置测试及正常期冻结。record.py、report.py 和 seal.py 是当前批次专用的收尾记录，包含本批次的失败键和解释，不能套用于新结论。delivery_files.json 列出实际新增文件，清单自身仅列名。未执行训练、推理、重拟合、目标重选、Test 调整、PA、Oracle、正式覆盖、暂存、提交、推送或外传。
"""
with (RUN/'REPORT.md').open('x',encoding='utf8') as f:f.write(s.replace('§',chr(96)))
log('report',sha(RUN/'REPORT.md'),len(s))