"""Chinese P0-R report from frozen local receipts. No scientific calculations."""
from base_r import *
from datetime import timedelta
def cn(t):return datetime.fromisoformat(t[:26]+'+00:00' if t.endswith('Z') else t).astimezone(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
def md(cols,data):
    line=lambda r:'| '+' | '.join(str(s) for s in r)+' |'
    return '\n'.join([line(cols),line(['---']*len(cols))]+[line(x) for x in data])
def report():
    c=js(D/'hai_comparison.json')
    f=js(D/'normal_freeze.json');dec=js(D/'decision.json');sw=js(D/'swat_details.json')
    im=js(D/'input_manifest.json');i=js(D/'integrity.json');p=js(D/'snapshots/01_coefficients.json')
    require(dec['HAI21']['status']=='COMPLETED' and dec['status']=='FAILED' and sw['reason_code']=='FAILED_FUSION_REPRODUCTION','scope')
    prior=js(P/'decision.json')
    require(prior['status']=='FAILED' and prior['failures'][0]==sw['prior_gate'],'history')
    vals=rows(D/'fusion_comparison.csv');detail=rows(D/'event_coverage.csv')
    a=rows(D/'metrics.csv');work=rows(D/'working_points.csv')
    hs=js(D/'replay_check.json')['hit_sets']
    m=list(x['event_id'] for x in detail if x['category']=='BOTH_MISS')
    up,down,eq=[[r['event_id'] for r in detail if int(np.sign(float(r['delta_rate_S3_minus_S2'])))==k] for k in (1,-1,0)]
    require((len(up),len(down),len(eq))==(22,5,23) and len(m)==5,'event coverage interpretation')
    def num(x,r):
        v=float(x)
        if r['metric'] in ('event_hits','tp','fp','tn','fn','high19_hits'):return str(int(v))
        return f'{v:.9f}'
    def comparevalues(row):
        x=row['delta_s3_minus_s2']
        return [row['metric'],num(row['rec_plus_s2'],row),num(row['rec_plus_s3'],row),('+' if float(x)>0 else '')+num(x,row)]
    summary=md(['指标','REC＋S2','REC＋S3','S3 方案减 S2 方案'],[comparevalues(x) for x in vals])
    changes=md(['事件','HIGH19','分母','REC 报警','REC＋S2 报警','REC＋S3 报警','覆盖率变化（百分点）'],[[x['event_id'],'是' if x['high19']=='True' else '否',x['valid_count'],x['RAW_REC_alarms'],x['REC_PLUS_S2_alarms'],x['REC_PLUS_S3_alarms'],f"{100*float(x['delta_rate_S3_minus_S2']):+.4f}"] for x in detail if float(x['delta_rate_S3_minus_S2'])!=0])
    contacts=md(['数据集','层次','不等点','最大绝对差','第一处（文件或段，局部行）','最大处（文件或段，局部行）'],[[r['dataset'],r['comparison'].replace('E2_vs_v6_',''),r['differing'],r['max_abs'],r['first_key'] or '—',r['largest_key'] or '—'] for r in rows(D/'archive_differences.csv') if r['comparison'].startswith('E2_vs_v6_')])
    body=fr"""# P0-R　正常期 S2 恢复与融合复现排查

**RETROSPECTIVE_DIAGNOSTIC　·　总体 FAILED　·　HAI21 对照 COMPLETED　·　SWaT 原复现门槛 FAILED**

## 首页结论

1. **授权范围。** 本轮用户明确授权 HAI_NORMAL_REFIT，要求优先使用可证明同源的系数。实际仅在 HAI 正常验证段使用冻结系数重放。未重新拟合岭回归，未运行神经网络。见 [授权记录](authorization.json) 和 [P0-R 任务书](protocol/MSCAD_P0R_正常期S2恢复与复现排查.md)。
2. **HAI 正常 S2 的来源。** 证据等级为 **RECONSTRUCTED_NORMAL_V6**。用已归档的 ABL1 全候选岭回归系数和同版正常期数据重建。已核验生成过程、54 个目标的专属 S2 统计、S3 全序列和两次重放。未找到原 v6 正常 S2 逐点文件或其独立哈希，不能声称找回了原档。
3. **融合对照已完成。** 固定 REC、预测器、正式目标、端点和阈值规则。HAI 401690 个 Test 端点的模型输出全取自已有存档。两套正常参考及阈值在正式读取 Test 分数前冻结。历史 REC、S3、REC＋S3、S2 的六指标、混淆矩阵与 50 个事件均通过原门槛。
4. **双预测分歧带来的变化。** 从 REC＋S2 换到 REC＋S3，AP 从 0.618619 降至 0.617897，ΔAP 为 **−0.000722**，AUROC 降低 0.002048。在各自正常 q99 工作点，F1 上升 0.005499，FPR 降低 0.000143，多检出 55 个攻击点，少误报 56 个正常点。两套方案命中同样的 45/50 个事件，HIGH19 均为 19/19。相对历史 REC 均新增 T2-E06、丢失 T2-E19，T2-E14 均漏检。
5. **SWaT 仍为 FAILED_FUSION_REPRODUCTION。** 3B 的正式 AUROC 与原 P0 回放相差 0.00001515363449，超过 0.000001。已确认标准化前后的类型转换顺序、正常参考矩阵计算方式和下游存档依赖存在区别。原运行的逐点中间量仍不可得，具体根因待证。
6. **未执行动作。** 无神经网络训练或前向、测试期模型计算、测试调参、SWaT 新预测、目标重选、FIT601 剔除、PA 或 Oracle。未修改论文、方法、历史实验或 Git 索引。未暂存、提交、推送或外传。

## 1　HAI21 两套方案

[融合差值](fusion_comparison.csv) · [工作点](working_points.csv) · [含历史 REC 的指标](metrics.csv) · [逐事件配对](fusion_event_pairs.csv)

{summary}

AP 采用项目原 average precision 口径。比较方向始终是 REC＋S3 减 REC＋S2。AP 与 AUROC 评价排序，F1、查准率、召回率与误报率对应各自正常阈值。表中 FPR 为比例，下降约 0.01426 个百分点。B 段严格大于阈值的点数分别为 921 和 920。没有使用额外分位数、测试期自适应或跨方案借用阈值。

### 1.1　事件身份与覆盖

| 方向 | 共同命中 | 新增 | 丢失 | 共同漏检 | 净变化 |
|---|---:|---|---|---:|---:|
| REC＋S2 → REC＋S3 | 45 | 0 | 0 | 5 | 0 |
| 历史 REC → REC＋S2 | 44 | T2-E06 | T2-E19 | 4 | 0 |
| 历史 REC → REC＋S3 | 44 | T2-E06 | T2-E19 | 4 | 0 |

两套融合共同漏检 {'、'.join(m)}。两者间覆盖率上升 22 个、下降 5 个、相同 23 个，均未改变命中类别。事件取同一文件内的闭区间，命中以 10 × 报警数 ≥ 有效点数判定。HIGH19 使用历史冻结名单，覆盖率中位数从 83.7209% 升至 83.8863%，增加约 0.1653 个百分点。

- T2-E06 共 256 个有效点，历史 REC 报警 22 个，两个融合方案分别为 126 和 128。两套方案都超过 26 点门槛。
- T2-E19 共 119 个有效点，历史 REC 报警 15 个，两种融合降为 6 和 5，均未达到 12 点。
- T2-E14 共 152 个有效点，至少需 16 个报警。原 S2、S3 单支分别有 1 和 23 个报警，历史 REC 与两套融合均为 0。该事件不能作为 S3 接入 REC 后独有的增益证据。

正式 REC＋S3 使用共同阈值时，REC 触发的事件为 {len(hs['shared_REC'])} 个，S3 为 {len(hs['shared_S3'])} 个，并集为 {len(hs['formal'])} 个。并集相对共同阈值 REC 补足 T2-E06 与 T2-E16。T2-E16 已由历史 REC 命中。两套方案逐点验证了最大值超过各自阈值等价于两路报警的逻辑或，逐事件核验双方独有、共有、均未报四类计数守恒。

[三组对照的全部 150 行](event_pairs.csv) · [50 事件覆盖](event_coverage.csv) · [类别改变清单](event_changes.csv) · [两方案共同阈值计数](joint_event_breakdown.csv)

### 1.2　可支持的研究结论

在这 54 个冻结目标和本次 HAI 数据上，S3 的优势限于当前工作点的点级查准率、召回率、F1 和误报率，另有 HIGH19 覆盖率中位数小幅上升。两种排序指标均略低，未增加命中事件。单支 S3 比 S2 多命中的 4 个事件，不能解释为融合后保留下来的独有收益。正式目标曾经过 S3 稳定性筛选，样本已经查看过。本次不作显著性、跨数据集优势或 S3 必要性的判断，也未变更正式结论。

## 2　证据来源和正常期恢复

[来源表](source_lineage.csv) · [输入及环境](input_manifest.json) · [补充输入](supplemental_inputs.json) · [系数指纹](coefficients.csv)

### 2.1　缺件与路径选择

原 P0 缺少可按时间配对的正常 S2。核对前次清单、v6 变量落盘逻辑和 121 份 NPZ 的目录索引。real_helper.py 中的 val_predictions 与 normal_predictions 在正常期生成，v6 留下参考统计和正常 S3 验证哈希。shared_predictions_hai.npz 对应五份 Test 文件的 401690 点。未发现同版正常 S2 原始样本或可独立核验的历史逐点哈希。旧正常尺度、聚合 q99 和排序参考均不能还原 B 的联合配对。

**实际采用的系数。** [系数核验快照](snapshots/01_coefficients.json) 记录 §{p['chosen']}§，SHA256 为 §{p['sha256']}§。ABL1 的 D2 No-Gate 是消融编号，其 validation_scores.npz 中保存的是两预测分歧。恢复使用 ridge_state.npz 中的权重与截距，并未把该编号当作 S2。ABL1 和 v6 均按相同工段对全 56 个候选列求解，使用相同训练前缀、源列和滞后。按冻结表名称映射 54 个正式目标，完全保留其顺序。没有可供直接对比的 v6 原系数字节文件，依据是生成路径和独立的正常期一致性检查。

**仅核查的替代来源。** E1 按已筛选 54 个输出列求解。核对 E1 的 feature_ordering_json、系数哈希和 STAB fixed_dual_paths、build_fixed_dual_state，确认该路径关联 E2-R1D 重建的逐目标参考。与 ABL1 相比，P1_PIT02 和 P1_TIT01 的 cross 系数与截距字节不同，最大系数差约 6.016×10⁻¹⁰。E2 的 54 个分歧参考与 v6 分组参考相比，有 48 个中位数和 49 个尺度不完全一致。未切换到这些系数或参考。正式 E1 排序 A 与 3B 阈值继续按 P0 使用。

### 2.2　原函数、正常键与冻结

使用三个 Normal Train 文件各自前 80% 训练前缀的冻结 79 维 StandardScaler，只转换验证尾段。自身滞后为 1、5、10、20、30，跨变量滞后为 0、1、5、10、20、30，同工段排除目标。沿用 α=1 的既有 Ridge 系数，无新拟合。取经审查的 real_helper.predictions、LinearModel.predict、design 和 stats_v5.normal_statistics_v5 函数定义，不运行历史主程序。

| 文件 | 验证原始行号，右开 | A 原始行号，闭区间 | B 原始行号，闭区间 | A / B 点数 |
|---|---|---|---|---:|
| train1.csv.gz | [172800,216001) | 172863–194431 | 194432–216000 | 21569 / 21569 |
| train2.csv.gz | [181440,226801) | 181503–204151 | 204152–226800 | 22649 / 22649 |
| train3.csv.gz | [383040,478801) | 383103–430951 | 430952–478800 | 47849 / 47849 |

每个文件从验证局部下标 30 开始，合计 184233 个合法正常点。跨段汇集完整合法样本，S2 用 |z−c|，S3 用 |a−c|。各目标中心为中位数，尺度为 max(1.4826 × MAD, 10⁻⁶)。S3 先按原分组矩阵次序还原权重列，用原分组参考校验尺度，逐目标打分路径保持原 v6 语义。单目标分数取正部，再跨目标取最大值。

- 两次正常验证的 z、a、c、分歧、S2 统计与聚合分数形状、dtype 和 SHA256 一致。用 v6 原统计函数核对正常参考表和正常统计表，162 行共 9396 项比较无差异。S2、S3 的原始全验证 q99 分别是 {f['raw_s2_q99']} 和 {f['raw_s3_q99']}。
- 正常 S3 与 v6 双次确定性记录和 ABL1 stage_D_scores.validation_global 字节相同，SHA256 为 §{f['normal_hashes']['D3_full']['sha256']}§。S2 用观测值与跨变量预测的绝对残差及其独立统计核对。原始 S2 逐点哈希校验仍为 NOT_AVAILABLE。
- 每个文件额外裁 33 点后与 REC 从局部 63 对齐。分文件取前一半入 A，剩余入 B。A 和 B 各 92067 点，按文件、时间戳、原始行号及掩码核对。每一支按自身 A 中大于等于待查值的个数加一、除以 A 长度加一，再取负十进对数。保留 B 顺序，逐点取最大值后按线性插值求 q99。校验了 P0 的 14 组正常数组、计数和报警哈希。
- 两套 τ 分别为 **{f['tau_2']}** 和 **{f['tau_3']}**。正常产物冻结于北京时间 {cn(f['utc'])}。两套 Test 的 E_R 指纹相同，均为 §{c['output_hashes']['REC_PLUS_S2']['shared_E_R']['sha256']}§。所有新 Test 对照均在正常冻结与既有结果复现后进行。

[分段及时间戳清单](normal_segments.csv) · [正常冻结与参数](normal_freeze.json) · [S2 独立统计](normal_stats.csv) · [原函数核验](snapshots/exact_v6.json) · [逐文件正常预测](normal/) · [正常数组](hai_normal_only.npz)

三个正常文件保存 z、pred_self、pred_cross、target_order、source_file、raw_index、validation_index、timestamp 和掩码。timestamp 为按原数据无时区墙钟解析的秒值。正常数组为本地复用资产，未上传。

### 2.3　HAI Test 门槛

使用已有 Test 数组，未打开五份原始 Test CSV。按文件、局部行号、全局行号和时间戳核对合法键、标签、掩码、源哈希及目标顺序。两次 S3 与同源预测归档逐字节核对。共同预测源的原始分歧、标准化分歧和聚合分歧最大绝对差均为 0，门槛 10⁻⁹。历史六指标门槛 10⁻⁶，额外核对 v6 的六位小数口径和 P0 未舍入存档的精确值。复核混淆矩阵、逐事件边界、报警数及命中身份。直接的早期正式逐点档缺失，证据为 P0 已核验的 v6 Test 数组及历史原表，未以 E2 近似替代。

[正式回放记录](replay_check.json) · [复现检查](reproduction_checks.csv)

## 3　SWaT 2015 独立档案与源码排查

**保留原 P0 失败，不发布新的 SWaT 对照。** 复现门槛 10⁻⁶。正式 AUROC 为 0.7083750969633809，原 P0 回放为 0.7083902505978713，绝对差 0.000015153634490450152。此处只引用旧值。现有证据无法确定相对原 3B 逐点数组的首差位置，未把跨路径差异当作相对原档的差异。

3B 主程序的写盘调用位于 242、291、293 行，保存七张表、两个 JSON 和独立文档。输出目录核实为九个文件。检查邻近目录和 mscad.zip 的 1722 个成员名，未见同次运行的 D3、F4、复合键和标签原档。判断为**在可见生成代码与目录中未发现保存原始逐点档的证据**，没有材料表明原档曾生成后丢失。今后若能提供同次运行的分支分数、融合分数和键，再按原门槛核对。

| 路径 | 观察到的变换顺序 | 依赖及局限 |
|---|---|---|
| 3B | float32 输入先 transform，再转 float64 后分段 | 正常参考按组计算，Test 按目标单列。单支表引用 Final Unified。 |
| P1 v6 | 分段后先转 float64 再 transform | 与 Final Unified 先提升精度的顺序相符，不能据此认定与 3B 内部一致。 |
| E2-R1D | 原精度 transform 后转 float64 | 使用 E1 系数和逐目标重建参考。A2 使用其 Test 分数。 |
| STAB seed 1 | Test D3 引用 E2-R1D | 重新组合固定 D3 和 REC，不能提供独立的原 3B 证据。 |

SWaT 缓存头为 float32，形状 449919 × 51。S1 与 E2 归档均值和有效标准差的头部也是 float32。data/transforms.py 直接减、除，没有先统一转成同一精度。因而计算顺序确实存在差异。原 3B 内存中的分支中间量不可得，无法判定精度、参考计算方式各自造成的影响。25 个候选按名核实 15 个正式目标。正常 A 和 B 分别为 396063–445530 与 445531–494999。两个 Test 段分别有 298837、151082 行，每段从 63 开始，对应 449793 个合法端点。未重建特征或重新打分。历史 36 个事件中 ID21 丢失仅作原表记录。

### 3.1　P0 已留存的路径差异

以下是 **v6 与 E2-R1D 经 A2 留存副本** 的旧核查数值。所有首差与最大差均用原始文件或段号及局部行号表示。完整表还列出两边实际数值、总数、全局下标、STAB 和正常 A 的对照。

{contacts}

固定 v6 查询值切换 v6 与 E1 的 S3 正常 A 时，旧核查的上尾计数差异为零。不能将 SWaT 的失败归因于这一项。相同的二值报警并不保证连续分数排序相同。未对 SWaT 进行新的推理、聚合、分支归因或相减。正常 S2 的同版逐点档仍未发现，P0-1 保持 BLOCKED_MISSING_NORMAL_S2。

[写入点与备份检索](swat_details.json) · [生成路径](swat_paths.csv) · [跨来源差异](archive_differences.csv) · [停止项空表](blocked_swat.csv)

## 4　验收、保护与复核

- 首次编排报告时缺少 hai_comparison.json 的读取语句，出现 [报告脚本报错](snapshots/report_failure.json)。补齐文件读取后仅重新生成报告，未改变计算或重跑诊断。
- 前置 46 项、最终 56 项专项测试均在本次隔离环境执行。最终数量包含前置测试，未累加旧结果。覆盖错误路径和关闭授权、位置错配、B 键乱序、精度和阈值边界、错用 S3 尺度、配对 q99、整数事件规则、逻辑或与输出回读。见 [前置测试](snapshots/tests_before.json) 和 [最终测试](snapshots/tests_after.json)。
- [检查表](checks.csv) 有 214 项通过、1 项跨路径诊断、3 项无法进行原档核验、1 项历史失败和 1 项受阻。三个缺口为直接的早期 HAI 单支逐点档、HAI 原始正常 S2 逐点档、SWaT 原始 3B 逐点档。原 P0 的 FAILED 原样保留。
- [完整性](integrity.json) 已核对 {i['unchanged']}/{i['source_files']} 个输入文件的 SHA256。开始时未查到相关写进程，输入通过文件共享占用检查，结束时复核 Git 状态与索引。前后索引 SHA256 同为 §{i['index_after']}§。
- 正式研究工作区 HEAD §{im['repo']}§，源码参照提交 §{im['source_reference']}§，P0 报告归档提交 §{im['publication_commit']}§。工作区与发布库用途分开，核对源码与归档字节，未切换分支。
- 本轮最初只查到 P0 任务书，按明确授权做过一次独立预核查，目录 §{OLD}§。P0-R 文件到位后保留该目录，依据完整任务书重新从来源核查开始。所用归档、精度、目标和分段均未因预核查结果调整。预核查产生的正常序列只用于重复性核对，未当作历史原档。
- 当前运行目录 §{D}§。北京时间 {cn(js(D/'git_before.json')['utc'])} 启动，{cn(utc())} 生成报告。运行日志为 UTC。环境为 Python {sys.version.split()[0]}、NumPy {np.__version__}、pandas {im['environment']['pandas']}、SciPy {im['environment']['scipy']}、scikit-learn {im['environment']['sklearn']}、PyArrow {im['environment']['pyarrow']}。仅使用原项目已有依赖。

[判定文件](decision.json) · [实际命令日志](run.log) · [交付清单](delivery_files.json) · [实现](src/) · [测试](tests/)

归档命令使用 §{sys.executable} -B§，工作目录为本次独立目录，PYTHONPATH 包含本次 src 和 v6 的 _deps，缓存和临时目录隔离。阶段依次为 sources.py、extended.py、testsuite.py before、recover.py、hai_gate.py、compare.py、testsuite.py after、finalize.py、report_r.py 与 seal.py。独立的 swat_audit.py 和 swat_details.py 在 Normal 恢复期间执行。源文件副本见 source_copies。不得在原交付目录覆盖式重跑。

## 附表　两套融合的覆盖率变化明细

以下仅列覆盖率不同的事件，不表示命中身份改变。全部 50 个事件均可按文件名与编号从 [event_coverage.csv](event_coverage.csv) 检查。

{changes}
"""
    with (D/'REPORT.md').open('x',encoding='utf8') as fp:fp.write(body.replace('§§3–8','第 3 至 8 节').replace('§',chr(96)))
    log('REPORT.md',sha(D/'REPORT.md'))
if __name__=='__main__':run('report',report)