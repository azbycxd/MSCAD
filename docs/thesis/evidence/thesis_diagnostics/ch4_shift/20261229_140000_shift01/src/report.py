"""Render the registered retrospective comparisons. Numerical claims reflect this sealed run only."""
from bridge import *
def out(n,s):
    with (R/n).open('x',encoding='utf-8',newline='\n') as f:f.write(s.strip()+'\n')
def data(n):return rows(R/(n+'.csv'))
def fmt(x,k):
    if x=='':return '—'
    if k=='p':return f'{float(x):.4%}'
    if k=='d':return f'{float(x)*100:+.5f}'
    if k=='n':return f'{int(x):,}'
    if k=='i':return f'{int(x):+,}'
    if k=='s':return str(x)
    if k=='v':return f'{float(x):+.7f}'
    return f'{float(x):.{k}f}'
def grid(header,records):
    return '\n'.join(['| '+' | '.join(map(str,row))+' |' for row in [header,['---']*len(header),*records]])
def table(records,spec):
    parts=[p.split('/') for p in spec.split()]
    return grid([v[0] for v in parts],[[fmt(row[b],k) for _,b,k in parts] for row in records])
def render():
    check=rd(R/'readback.json')
    for k,h in check['files'].items():assert sha(R/k)==h
    met=data('metrics');ev=data('events');pairs=data('pairs');locked=data('locked_comparison');lpairs=data('locked_pairs')
    def subset(records,d):return [x for x in records if x['dataset']==d]
    def main(d):
        return table(subset(met,d),'方法/method/s AP/AP/6 AUROC/AUROC/6 精确率/precision/p 召回率/recall/p F1/F1/6 FPR/FPR/p TP/TP/n FP/FP/n 命中/hits/n 等权覆盖/avg_coverage/p 后半覆盖/second_coverage/p'+(' HIGH命中/high19_hits/n HIGH中位/high19_median/p' if d=='hai' else ''))
    def focus(d,ids):
        e=subset(ev,d)
        def show(m,i):
            r=one([a for a in e if a['method']==m and a['event_id']==i])
            return r['alarms']+'/'+r['endpoints']+(' ✓' if r['hit']=='True' else '')
        return grid(['方法']+ids,[[m]+[show(m,i) for i in ids] for m in methods(d)])
    def comparisons(d):
        return table(subset(pairs,d),'左/left/s 右/right/s ΔAP/delta_AP/v ΔAUROC/delta_AUROC/v ΔTP/delta_TP/i ΔFP/delta_FP/i ΔFPR/delta_FPR/d ΔF1/delta_F1/v Δ召回/delta_recall/d Δ覆盖/delta_avg_coverage/d Δ后半/delta_second_coverage/d 新增/new/s 丢失/lost/s')
    def losses():
        out0=[]
        for i in rd(R/'decision.json')['details']['swat']['lost_constant'].split():
            def entry(k):return one([e for e in ev if e['dataset']=='swat' and e['method']==k and e['event_id']==i])
            c,j=entry('S3_constant'),entry('S3_joint')
            out0.append([i,j['endpoints'],(int(j['endpoints'])+9)//10,c['alarms'],j['alarms'],fmt(j['coverage'],'p'),j['delay_s'] or '—',j['second_alarms']+'/'+j['second_n']])
        return grid(['事件','点数','命中所需','静态报警','主行报警','主行覆盖','首报秒','主行后半'],out0)
    joint=rd(R/'decision.json')
    assert joint['status']=='COMPLETED' and not (joint['swat_goal'] or joint['hai_event_goal'])
    result=f"""# CH4-SHIFT-01　工段背景更新与持续异常保护

**RETROSPECTIVE_DIAGNOSTIC · COMPLETED · HAI21 PURGED64 8/8，SWaT 2015 7/7**

**不建议将 S3_joint 作为第四章正式候选。** SWaT 的正常误报点由静态 S3 的 317,803 降到 47,417，降幅 {270386/317803:.2%}，仍超出固定限幅参照 6,488 个。静态命中的 31 件只保住 20 件，平均事件覆盖由 83.1559% 降至 45.8174%。HAI 命中 47/50，四项条件通过三项，仍缺工段 REC 命中的 T2-E20。共同限制在固定边界下确实多保留了一些攻击点，但也增加误报，两套数据均未多命中一件。只接纳新增量对长事件 28 有保护，对 21 号则失效。这组结果不满足进入独立确认的条件。

[判定](decision.json) · [协议](protocol.json) · [主指标](metrics.csv) · [逐事件](events.csv) · [配对差值](pairs.csv) · [共同边界](locked_comparison.csv) · [完整性](integrity.json) · [重放](REPLAY.md)

## 1　SWaT 2015

全部 449,793 个合法端点进入评价，其中攻击点 54,621，正常点 395,172。36 件攻击等权。唯一主行 S3_joint，各行分别使用正常 B 严格越过 q99 的报警规则。AP 为连续评分的平均精确率。后半覆盖从各事件零基下标 floor(n/2) 起算。

{main('swat')}

### 1.1　降误报的代价

- **三项门槛均未满足。** FP 需严格少于 40,929，实际 47,417。静态 S3 的 31 件须全保留，实际 20 件，新增 0 件。等权覆盖需不低于静态 S3，按各事件整数分数比较，实际下降 37.33851 个百分点。
- 误报点减少 270,386，TP 同时减少 11,634。FPR 下降 68.42236 个百分点，召回率下降 21.29950 个百分点。AP 和 F1 上升不能抵消事件覆盖的损失。按攻击点、文件及缺口切断，正常连续误报从 2,700 段降至 1,788 段，最长从 46,321 秒降至 27,834 秒。最后一项仍接近 7.73 小时。
- [固定参照](swat_context.csv)来自 CH4-REF-01 的 FULL、all 行。相对原始全局 REC 的 282,586 FP、29/36，少 235,169 FP、净少 9 件。相对工段 REC 的 331,816 FP、34/36，少 284,399 FP、少 14 件。固定限幅 cap 行为 40,929 FP、20/36、等权覆盖 36.8915%，主行同为 20 件，平均覆盖较高但误报更多。限幅的聚合不同，只作工程参照，命中数相等不代表事件身份相同。
- 普通扣背景 S3_free 的 FP 降到 8,645，但召回仅 7.1456%，丢失静态 S3 的 14 件。过度抵扣会同时消除大部分攻击报警。

### 1.2　静态 S3 转为主行时丢失的 11 件

{losses()}

下表是报警点数与有效分母，✓ 表示达到 10% 命中。2、3、14 已在工段 REC 转为静态 S3 时丢失。21 从全覆盖降至 26/721，虽立即首报，却未达到 73 点。主行还漏掉 4、7，这两件在工段 REC 中也未命中。

{focus('swat',['2','3','14','21','27','28'])}

### 1.3　长事件 28 对点级指标的影响

仅在评价时去除 34,209 个端点。保存的原评分、后续背景状态与阈值保持不变。其余 35 个事件的分母完整。下表只作敏感性检查，主表含全部 36 件。

{table(data('swat_exclude28'),'方法/method/s 攻击点/positive/n TP/TP/n AP/AP/6 召回/recall/p 命中/hits/n 等权覆盖/avg_coverage/p')}

28 号占全部攻击点的 {34209/54621:.2%}，贡献主行 TP 的 {32047/39331:.2%}。去掉该事件后，主行 AP 仍高于静态 S3，但召回只有 35.6849%，静态为 82.0890%。主表的 72.0071% 召回不能代表典型事件表现。

## 2　HAI21 PURGED64

401,690 个原端点先按已核验掩码剔除 43,202 个，再从零状态评分。剩余 358,488 个端点含 8,947 个攻击点、349,541 个正常点。全部 50 件的有效端点均保留。HIGH 列分母为 19。

{main('hai')}

| 原目标 | 实际 | 判定 |
|---|---|---|
| 命中超过 45 件 | 47/50 | 通过 |
| 包含工段 REC 的全部 45 件 | 保住 44/45，丢失 T2-E20 | 未通过 |
| TP 至少 5,389 | 6,306 | 通过 |
| FP 至多 4,203 | 3,313 | 通过 |

相对工段 REC 新增 T2-E06、T2-E16、T5-E09，丢失 T2-E20。相对静态 S3 保留 47/47，未新增事件，均未命中 T2-E05、T2-E14 和 T2-E20。少 546 FP，代价是少 276 TP，AP 下降 0.007894，平均覆盖下降 2.87168 个百分点。F1 只增加 0.000330。HIGH19 仍全中，其中位覆盖从 84.1232% 降到 80.7087%。

{focus('hai',['T2-E14','T2-E20','T2-E06','T2-E16','T5-E09'])}

T2-E14 需 16 点，主行仅 3 点。T2-E20 需 12 点，工段 REC 报警 67 点，REC_own 恰好 12 点，主行只报 2 点。事件净数无法替代原命中身份的保留条件。

## 3　共同报警边界与机制

用 S3_constant 的正常 A 参考和 B 阈值还原逐工段原始 J 上界，以任一工段严格越线判定。逐点复核同一静态参考下的完整上尾映射，未把同一数值阈值施加到各自的校准分数。共同边界仅解释报警变化。最后两列是各自定阈主表减去共同边界的点数。

{table(locked,'数据/dataset/s 方法/method/s TP/TP/n FP/FP/n 命中/hits/n 等权覆盖/avg_coverage/p 后半覆盖/second_coverage/p 主表ΔTP/delta_main_TP/i 主表ΔFP/delta_main_FP/i')}

主行相对各对照，左减右。覆盖与后半覆盖均为百分点。下面的差值都在共同边界下计算。

{table(lpairs,'数据/dataset/s 对照/right/s ΔTP/delta_TP/i ΔFP/delta_FP/i Δ覆盖/delta_avg_coverage/d Δ后半/delta_second_coverage/d 新增/new/s 丢失/lost/s')}

### 3.1　共同限制的独立作用

共同边界下，主行相对静态 S3 在 HAI 去掉 1,392 FP 与 477 TP，在 SWaT 去掉 285,219 FP 与 13,209 TP。换回各自正常期参考与阈值之后，主行在 HAI 净多 201 TP、846 FP，恢复 T5-E09，在 SWaT 净多 1,575 TP、14,833 FP，恢复 17、19、33、34、36。不能把这些事件计为共同限制的独立贡献。

- **共同边界，joint 对 own。** HAI 多保留 84 TP、59 FP，SWaT 多保留 194 TP、168 FP，两者均无反向移除，也均未改变命中身份。SWaT 增加的 194 个攻击点分布在事件 8、27、1，分别为 141、48、5 点。每条新增报警都用原始标签和原端点复核。
- **各自定阈，joint 对 own。** HAI 实际新增 66 TP、86 FP，同时移除 2 TP、22 FP，净增 64 TP、64 FP。SWaT 只增 103 TP、599 FP。AP 分别增加 0.007710 和 0.005669，F1 分别变化 +0.002226 和 −0.001312，仍均无事件变化。共同限制具有可观测的点级增量，也带回误报。没有证据支持其提升事件检出数。
- 逐点新增及移除共 1,383 条，包含两个数据集和两种边界，详见 [变化明细](joint_own_changes.csv)。报警解释按点标签区分 TP 和 FP，事件清单只用于定位。

下表按每个工段的全部测试完整块作为分母。只比较限额大于 0 的分量在抵扣状态截断前接纳的新增量。两列同时变化按并集计一次。逐块记录在各数据集 admissions.npz。S3 两分量的限额均为正，接纳量不同与允许比例不同的计数一致。

{table(data('block_updates'),'数据/dataset/s 工段/group/n 完整块/blocks/n R变化/changed_R/n R比例/rate_R/p D变化/changed_D/n D比例/rate_D/p 任一变化/changed_either/n 比例/rate_either/p')}

### 3.2　只接纳新增量是否保护持续异常

相对 free，主行使 HAI、SWaT 的事件后半平均覆盖分别提高 33.14411、32.88783 个百分点。SWaT 多命中 27、28、36，但多 38,772 个 FP。free 同时改变了限额使用方式，识别重复写入的主要对照为 catchup。

- **HAI 对 catchup。** 47 件身份相同，后半覆盖由 68.4017% 到 68.7263%，仅增加 0.32460 个百分点。多 15 TP，伴随 50 FP，F1 略降。
- **SWaT 对 catchup。** 各自定阈均为相同的 20 件，后半覆盖由 37.5443% 到 46.5124%，增加 8.96803 个百分点。多 15,115 TP，同时多 33,582 FP。共同边界下多命中 27，后半覆盖多 5.12370 个百分点。
- **支持与反例。** 28 号全事件从 catchup 的 17,947 点增加到 32,047 点，贡献净增 TP 的 {14100/15115:.2%}。其后半段 17,105 点中，free 为 0，catchup 为 3,040，own 和 joint 均为 17,105。这支持单次新增量对该平台的保护，不能归因于共同缩放。21 号反例中，三种受限行都只报 26 点，后半段仅 1/361。27 号主行虽命中，后半段也只剩 3/846。缓慢上升和反复波动仍可能被抵扣，不能保证普遍保护。

### 3.3　S3 本身的增量

相对 REC_own，HAI 多 1,178 TP、897 FP，新增 T2-E06、T5-E09，丢失 T2-E20。SWaT 多 1,415 TP、1,291 FP，新增 36，无丢失。该比较同时涉及加入分歧和改变背景接纳规则。HAI 的同构替代更直接，S3_joint 比 S2_joint 多 41 TP、少 289 FP，AP 多 0.007683，F1 多 0.013313，命中相同的 47 件。SWaT 未设 S2 行，未补造正常预测三元组，不能外推。

"""
    result+=f"""## 4　完整配对与校准

两行差值均为左减右。FPR、召回、等权覆盖和后半覆盖为百分点，AP、AUROC、F1 为原量纲。新增与丢失按事件身份列出，空集用横线表示。各自正常 B 定阈后的报警通常不嵌套。

### HAI21 PURGED64

{comparisons('hai')}

### SWaT 2015

{comparisons('swat')}

### 阈值、并列与上尾饱和

正常 A 每个工段的经验上尾采用左插入位置与加一修正，工段间取最大。正常 B 采用线性 q99，等于阈值不报警。测试饱和指至少一项 J 严格超过该行该工段的正常 A 最大值。不同方法即使数值阈值相同，原始工段界限也可能不同。

{table(met,'数据/dataset/s 方法/method/s B阈值/threshold/12 B点/B_n/n B越线/B_alarms/n B并列/B_equal/n B越线率/B_rate/p 测试并列/test_equal/n 饱和点/test_saturated/n 测试饱和率/saturation_rate/p TN/TN/n FN/FN/n')}

SWaT 静态 S3 有 406 个 B 点并列，只有 159 个越线。主行有 6 个并列、491 个越线。测试上尾饱和由 76.1268% 降至 14.2412%，分数可区分的范围发生变化。排序改善与固定报警规则下的事件保留需要分别判断。

## 5　复现、方法边界与可用性

- [输入清单](input_manifest.json)绑定 CH4-CONSTANT-01 封存清单及实际使用文件。原缓存没有独立保存全部 R、D 工段矩阵。使用原逐通道 R0 seed 1 末端误差、原始预测分歧、冻结目标与正常 A 均值重建两项，核对 C 的完整静态 J。没有从最大值、尾概率或两项之差反推。HAI 79 通道、54 目标、4 工段，SWaT 51 通道、15 目标、6 工段，含 FIT601。
- HAI 正常输入来自 P0-R 的 RECONSTRUCTED_NORMAL_V6，按有效键取 43,138、45,298、95,698 个端点。SWaT 正常来自 U 的 25 个候选，按名称取 15 列，98,970 点裁一次前 33 点得到 98,937。F.z 只做同源校验。两套测试期均核验 v6 预测差与正式原始分歧，最大绝对差均为 0。HAI D2 使用标准化观测与跨预测的绝对残差。
- R 是工段所有末端绝对误差均值。D 是目标原始分歧或残差扣除各自正常 A 均值后的正部之和，分母为工段全部通道数。没有目标时 D 取零。A 期对每个工段的两个分量，分别用完整块中位数的中位数为中心、段内相邻完整块中位数绝对变化的线性 q99 为限额。每个工段独立共用一个接纳比例，零限额只禁用本分量。实际执行的公式与状态递推见[任务书](package/MSCAD_CH4_SHIFT_01_Codex.md)和[未改动的核心](package/shift01.py)。
- HAI 的 A/B 各 92,067 点，A 完整块 1,437，段内差 1,434。SWaT 的 A/B 为 49,468/49,469 点，A 完整块 772，段内差 771。[正常期冻结](normal_freeze.json)含每行工段中心、限额、列均值、零限额清单、原始界限和状态哈希。正常冻结先于所有 T 输入，所有测试评分及其哈希先于标签评价。
- HAI 先核对五个文件及原始键再应用 PURGED64。保留段长为 43,138、118,737、64,737、39,538、92,338，第三文件首个保留原行号 43,264。SWaT 按 T25 两段各 298,774、151,019 点。A、B、T 与各连续段独立从零开始。状态仅用过去完整的 64 点原始块，保留冷启动和末尾残块。正常参数、参考和阈值固定，等效原始报警边界随过去状态变化。
- [评分核验](score_checks.json)包含 HAI 282 次与 SWaT 98 次前缀检查。首块、跨块、段尾和正常片段中部截断后均逐点一致。free ≤ own ≤ joint ≤ constant 的 J 与共同报警集合均无逆序，catchup 不在该链上。合成测试 21/21，通过无目标工段、零限额、并列、分段等检查。三组等尺寸合成流程也通过。
- [复现核对](evaluation_checks.json)中四条静态行的键、标签、B 阈值、逐点评分与报警、事件计数和身份均一致。未舍入指标最大绝对差 1.11×10⁻¹⁶，原上限 10⁻¹²。事件按原始键映射，报警点数乘 10 不小于有效分母才命中。首报延迟按事件开始至第一个报警点计秒，未报留空。原始点标签独立读取，未以事件反推。AP 用 average_precision_score，AUROC 用连续评分。
- [交叉回读](readback.json)验证 15 行主表、652 条事件记录、15 组配对，以及 10 行共同边界、430 条事件、8 组配对。四项 HAI 判断和三项 SWaT 判断均以整数及未舍入事件分数计算。规定项目全部完成，无缺失项。SWaT 旧 3B 保留 FAILED_FUSION_REPRODUCTION，未纳入本轮。
- HAI PURGED64 只清除了已识别的重叠，原有时序关系、全文件变量元数据及历史窗口依赖仍在。历史基线已知，内部门槛属回顾性标准。没有独立泛化、显著性、首创或工业可用的结论。未训练、重新拟合、增加模型推理、测试调参、使用 PA、Oracle 或新留出集。未改正式方法、论文及历史结果，未暂存、提交、推送或对外上传。

**研究决定**　保留双预测分歧相对同构 S2 的 HAI 点级证据，以及新增量保护部分持续异常的观察。共同限制没有带来额外事件，两项目标均未通过，当前候选止于本轮。

[共同边界逐事件](locked_events.csv) · [共同边界配对](locked_pairs.csv) · [分块更新](block_updates.csv) · [事件 28 排除检查](swat_exclude28.csv) · [交付哈希](delivery_files.json)
"""
    out('REPORT.md',result)
    out('REPLAY.md',"""# CH4-SHIFT-01 本地复核

RETROSPECTIVE_DIAGNOSTIC。交付原目录不可直接重跑。完整复核需要原研究工作树、同版本 Git 索引和所有私有缓存、原压缩包及 p310。只在获得复核授权后，于 ch4_shift 下使用同级全新时间戳目录。将本轮 package、src、protocol.json、git_before.json 原样复制，建立空的 logs 和 tmp。不得修改输入哈希绕过校验。执行根目录为 mscad-thesis。使用 Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2，设置 PYTHONUTF8=1、PYTHONIOENCODING=utf-8、PYTHONDONTWRITEBYTECODE=1，TMP 和 TEMP 指向新目录的 tmp。

先在 package 目录运行 python -B -m unittest -v 和 python -B check_sizes.py，合并标准输出及错误流，分别以 UTF-8 保存至新目录 logs/unittest.txt 和 logs/sizes.txt。每一步必须正常退出。再回项目根目录，依次用 python -B 启动新目录下的文件。

1. src/bridge.py 核对输入。输入清单将 C 与 F、K、Q、V、U 对应到封存的 SHA-256。
2. src/build.py freeze 输出 A.npz、B.npz 和各方法 frozen/*.npz。所有行在两套数据正常期统一锁定。
3. src/build.py score 构造无标签 T.npz。用 C 的静态核复核后写入各行 scores/*.npz。以 scores/keys.npz 的 seg、row、sec 为准，按文件和原始位置保序。
4. src/review.py 复核严格判定、共同边界、截断未来不变性和逐工段完整块接纳差异。
5. src/evaluate_shift.py 此时才解封原标签和事件做评价。主表和共同边界分别导出。
6. src/readback.py 检查表、逐点文件、事件分母、配对差、判定与原指标之间的关系。
7. src/report.py 输出本轮已审核数值的报告，解释段仅适用于该组封存输入。src/seal.py 复核文件哈希和 Git 快照并生成交付清单。

哈希与键核对以当前交付原件为准。新运行可能产生不同时间、日志或文件级摘要。若任一核对失败，停止受影响项并保留失败证据。禁止在当前交付目录覆盖。本文档及报告、CSV、评分状态与标签核验记录统一归属本轮回顾性诊断。""")
if __name__=='__main__':invoke(render)
