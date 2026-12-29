"""Render conclusions and paired tables for the locked run. Only reads verified tables."""
from fm import *
from f_eval_v2 import needed
def take(k,**sel):
    return [r for r in rows(tb/(k+'.csv')) if all(r[x]==str(z) for x,z in sel.items())]
def table(title,lines):
    a=title.split();l=['|'+'|'.join(a)+'|','|'+'|'.join(['---']+['---:']*(len(a)-1))+'|']
    for q in lines:
        assert len(q)==len(a),(q,a)
        l.append('|'+'|'.join(str(x).replace('|','／') for x in q)+'|')
    return '\n'.join(l)+'\n'
def n(r,k):return float(r[k])
def fmt(x):return f'{float(x):.6f}' if x!='NA' else 'NA'
def f(r,*kk):return [fmt(r[k]) for k in kk]
def label(r):
    return ('HAI21' if r['dataset']=='hai' else 'SWaT')+(' 去28' if r.get('mask')=='NO28' else '')
def slim(r):return r['method'].replace('STAGE_','')
def tally(r):return r['hits']+'/'+r['valid_events']
def block(k,**sel):
    return table('数据 方法 AP F1 AUROC TP FP 命中 等权覆盖 后半覆盖',[[label(r),r['method'],*f(r,'AP','F1','AUROC'),r['TP'],r['FP'],tally(r),*f(r,'coverage','second_coverage')] for r in take(k,**sel)])
def jump(k,mask):
    def delta(r,kk):
        v=r['delta_'+kk]
        return f'{float(v):+.6f}' if v!='NA' else 'NA'
    def cnt(r,t):return f"+{r['added_'+t]} / −{r['removed_'+t]} / {int(r['delta_'+t]):+d}"
    return table('数据 左−右 ΔAP ΔF1 TP增/减/净 FP增/减/净 Δ命中 Δ覆盖 Δ后半 新命中 丢失',[[label(r),r['left'].replace('STAGE_','')+' − '+r['right'].replace('STAGE_',''),delta(r,'AP'),delta(r,'F1'),cnt(r,'TP'),cnt(r,'FP'),r['delta_hits'],delta(r,'coverage'),delta(r,'second_coverage'),r['new_ids'] or '—',r['lost_ids'] or '—'] for r in take(k,mask=mask)])
def run():
    assert js(mn/'readback.json')['result']=='PASS'
    validate(js(mn/'fe_summary.json')['outputs'])
    assert js(mn/'fd_readback.json')['status']=='PASS'
    assert len(take('main'))==12
    ex=[];pre=[]
    for m in take('main'):
        d=m['dataset'];k=m['method']
        a=needed(take('secondary_events'),dataset=d,seed=1,method=k)
        u=needed(take('efficiency'),dataset=d,method=k,device='cpu')
        ex.append(dict(m,subset=a['subset'],sub_hits=a['hits'],sub_total=a['valid_events'],sub_coverage=a['coverage'],sub_median=a['median_coverage'],**{x:u[x] for x in ['trainable_params','ridge_coefficients','inference_bytes','mean_ms','p95_ms','peak_rss_bytes']}))
        e=take('events',dataset=d,method=k,seed=1,event_type='official')
        v=[r for r in e if r['pre_n']!='0'];t=[int(r['first_delay_s']) for r in e if r['first_delay_s']!='NA']
        def count(col):return sum(r[col]=='True' for r in v)
        pre.append(dict(nature=TAG,dataset=d,method=k,seed=1,events=len(e),with_pre=len(v),pre_rate_mean=np.mean([n(r,'pre_rate') for r in v]),last=count('pre_last'),across=count('cross_boundary'),all_pre=count('pre_all'),any_alarm=len(t),first_delay_median_s=np.median(t) if t else 'NA',no_pre=' '.join(r['event_id'] for r in e if r not in v)))
    sets=table('数据 方法 AP F1 AUROC 精确率 召回率 FPR TP FP 命中 等权覆盖 后半覆盖 子集命中 CPU毫秒',[[label(r),r['method'],*f(r,'AP','F1','AUROC','precision','recall','FPR'),r['TP'],r['FP'],tally(r),*f(r,'coverage','second_coverage'),r['sub_hits']+'/'+r['sub_total'],round(n(r,'mean_ms'),3)] for r in ex])
    pretab=table('数据 方法 有前窗 前窗平均报警率 前一秒报警 跨界报警 前窗全报警 至少一响 首报中位秒',[[label(r),r['method'],str(r['with_pre'])+'/'+str(r['events']),fmt(r['pre_rate_mean']),r['last'],r['across'],r['all_pre'],r['any_alarm'],r['first_delay_median_s']] for r in pre])
    locked=table('数据 原界限下的集合 TP FP 单独达线事件 等权覆盖 后半覆盖',[[label(r),r['method'],r['TP'],r['FP'],tally(r),*f(r,'coverage','second_coverage')] for mask in ('ALL','NO28') for r in take('locked',mask=mask)])
    var=table('数据 W B分位 AP F1 TP FP 命中 等权覆盖',[[label(r),r['W'],r['q'],*f(r,'AP','F1'),r['TP'],r['FP'],tally(r),fmt(r['coverage'])] for r in take('sensitivity')])
    seed=table('数据 种子 AP F1 误报 命中 覆盖 ΔAP对S2 ΔF1对S2 ΔTP ΔFP',[[label(m),m['seed'],*f(m,'AP','F1'),m['FP'],tally(m),fmt(m['coverage']),*f(s,'delta_AP','delta_F1'),s['delta_TP'],s['delta_FP']] for m in take('seeds',method='STAGE') for s in [needed(take('seed_pairs'),dataset=m['dataset'],mask=m['mask'],seed=m['seed'],right='STAGE_S2')]])
    def stat(r):return f"{n(r,'mean'):.5f} ± {n(r,'sample_std'):.5f} [{n(r,'minimum'):.5f}, {n(r,'maximum'):.5f}]"
    a=take('seed_stats')
    roll=table('数据 方法 AP均值±样本标准差及范围 F1均值±样本标准差及范围',[[label(r),r['method'],stat(r),stat(needed(a,dataset=r['dataset'],mask=r['mask'],method=r['method'],metric='F1'))] for r in a if r['metric']=='AP'])
    eff=table('数据 方法 神经参数 岭系数 推理KiB 经验参考KiB 状态字节 CPU平均毫秒 CPU峰值MiB GPU路径平均毫秒',[[label(r),r['method'],r['trainable_params'],r['ridge_coefficients'],round(n(r,'inference_bytes')/1024,1),round(n(r,'reference_bytes')/1024,1),r['state_bytes'],round(n(r,'mean_ms'),3),round(n(r,'peak_rss_bytes')/2**20,1),round(n(needed(take('efficiency'),dataset=r['dataset'],method=r['method'],device='cuda'),'mean_ms'),3) if r['method']!='DUAL' else 'NA'] for r in take('efficiency',device='cpu')])
    h=table('历史数据 旧掩码 方法 AP F1 TP FP 命中',[[label(dict(v,mask='ALL')),v['mask'],v['method'],*f(v,'AP','F1'),v['TP'],v['FP'],v['hits']+'/'+v['events']] for v in take('history_H')])
    hc=table('存档 案例数 判据 AUROC中位数 AP中位数',[[v['task'],v['units'],v['criterion'],*f(v,'median_auroc','median_aupr')] for v in take('H_controls')])
    targets=[]
    for d in dslist:
        a=take('target_diff',dataset=d)
        for g in sorted({r['group'] for r in a}):
            def names(k):return ' '.join(r['channel'] for r in a if r['group']==g and r[k]=='True') or '—'
            targets.append([label(a[0]),g,names('full_candidate'),names('full_retained'),names('short_retained')])
    tar=table('数据 工段 候选 完整门控保留 短滞后保留',targets)
    p=proto()
    report=f"""# FORMAL-01　局部滞后双视角与工段级双路径检测

**运行 {ID} · {TAG} · P0 已完成 · P1 已完成 · 独立验证待数据**

## 1　结论与统一主表

种子 1 的 STAGE 在两套数据的六行主表中 AP 和固定阈值 F1 最高。**证据支持 HAI21 上的点级改进，不能支持跨数据集稳定领先。** SWaT 对种子和长攻击高度敏感。种子 43 有 265,004 个误报点，AP 仅 0.163904。种子 1 相对 REC 少报 275,685 个正常点，同时少命中 10 件攻击。按同一联合结构替换 S2 后，S3 只在 HAI21 上呈现可重复的小幅点级增量，未在任一数据集增加命中事件。

P0 的 E1–E6 与 P1 的三种子及单因素对照均有结果。唯一未执行的研究环节是独立实测，状态为 PENDING_INDEPENDENT_DATA。没有证据表明现有其他版本符合资格，本轮也未获准打开新测试数据。两套数据已多次用于开发，B 参与过正常选模，HAI 部分训练时间晚于测试。所有 F 结论限于回顾性统一对照。历史 SWaT 3B 仍为 FAILED_FUSION_REPRODUCTION。

{sets}
表中误报 FP 按正常点计。AP 为保留并列值的 average_precision_score。F1 以各方法在正常 B 共同端点的线性 q99 为阈值，严格大于才报警。子集列在 HAI21 为 HIGH19，在 SWaT 为另列的 35 个 Physical 区间。CPU 列为完整排序路径单点平均，不含读盘。样本分母、TN、FN、实际 B 越线率与分数哈希在 [主表](tables/main.csv) 和 [合并开销表](tables/main_with_costs.csv)。

![共同端点 PR](figures/01_precision_recall_steps.png)

### 相对各基线的事件与点级变化

下表均为左减右。增、减按同一端点从不报警变为报警、从报警变为不报警分别计数。覆盖为事件内报警比例的等权均值，事件编号保留原文件身份。

{jump('baseline_pairs','ALL')}
- HAI21 对比 LSTM-AE，少 2,918 个误报点，但 TP 少 80，命中同为 47/50，等权覆盖略低。DUAL 的 AUROC 也高于 STAGE。对比 REC，新命中 T2-E06、T2-E20。对比 DUAL 有新增也有损失。
- SWaT 对比 GDN，多命中 4 件且少 13,376 个误报点。对比 REC，漏掉原来命中的 2、21、25、26、29、30、32、33、35、41 号。减少误报与覆盖更多攻击是不同目标。

## 2　证据边界与统一时间线

本地研究 HEAD 为 {p['git_head']}，公开依据为 {p['source']}。18 项脚本和配置字节一致。已记录启动状态、56 项输入哈希、各单元依赖与代码版本。12 组神经权重全部通过验源，无神经网络补训。正常期岭回归按协议重拟合。详见 [资产逐行决定](tables/asset_inventory.csv)、[模型依据](tables/fn_assets.csv)、[双视角依据](tables/fd_assets.csv)。

1. HAI21 以采集秒和全部 79 个特征核查。test2 原行 118800 和 test3 原行 0–43200 与 train1 完全重合，测试侧先排除 43,202 个原始观测。test3 从原行 43201 重启，首个合法重构端点为 43264，共同端点为 43268。SWaT 保留 51 列、两段 298,837 与 151,082 行，第二段还原工作簿行号偏移 298837。82 秒间隔断开状态。
2. 先划原始 Train、A、B 再建窗。HAI 三文件前缀分别 172800、181440、383040，SWaT 为 396000。各自正常验证 V 前半向下取整作 A，其余作 B。每段从空历史开始，DUAL 从 30、REC 和 STAGE 从 63、GDN 误差从 64 开始，四点后向均值首个完整分数在 67。先按自然端点回放再取共同键，STAGE 前四个合法点照常更新。HAI A/B 自然 STAGE 为 91,971/91,974，B 共同 91,962，测试 358,468 点含 8,947 个异常。SWaT A/B 自然均为 49,437，B 共同 49,433，测试 449,785 点含 54,621 个异常。
3. REC 种子 1 使用 FEAS 通道误差和 STAB 原始 MAE。LSTM-AE 与 USAD 复用完整窗口的 E2 原始测试分数，B 只读前向。GDN 重做冻结前向，以 A 的逐通道中位数和 IQR+0.01 标准化，逐段重建四点累计和。USAD 单独沿用 Train-only MinMax 且不裁剪，其他模型保留原训练尺度。种子 42/43 仅补齐 R0 通道误差，与同键 STAB 均值完全一致。正常状态封存后才作对应测试评分，各批次封存后评价。
4. HAI 训练前缀重建变量表。P1_PCV02D、P2_Emerg、P2_OnOff 识别为常量。SWaT 从原 R0 同源 float32 训练数组重算统计，离散度描述对应模型输入精度。分类和门控只约束 DUAL，所有网络仍用全部过程列。没有以测试期取值删列。详见 [划分](tables/split_audit.csv) 与 [变量差异](tables/target_diff.csv)。

## 3　第三章的分歧信号

{block('ch3')}
{tar}
以 Train 各段前 80% 初拟合、后 20% 检验，随后用完整 Train 重拟合。两路 Ridge 的 α=1，截距不惩罚。同目标自身滞后 1、5、10、20、30，同工段其他非常量变量另含当期。八项能力均为正，再检验 V 两半分歧中位数与 q95 双向比值不超过 2、3。短滞后仅用自身 1、其他 0/1，仍按 A1 从 30 起重新筛选。S1、S2、S3 分别为观测减自身、观测减跨变量、两预测之差的绝对值。A 自然端点分别用中位数和 max(1.4826 MAD, 1e−6) 标准化，截负后跨目标取最大。DUAL 即完整门控 S3。

{jump('ch3_pairs','ALL')}
- HAI21 的 55 个候选中，54 个通过八项和最终筛选，短滞后也保留同批 54 个。S3 相对 S2 提升 AP 0.017364 左右、F1 0.048226，命中多 4 件。仅八项的对照与完整筛选相同，不能从这里断言稳定性条件贡献。全候选 AP 略高于完整门控。
- SWaT 有 25 个候选，八项保留 18 个，稳定性再筛去 FIT301、PIT501、PIT503，最终 15 个。短滞后多保留 FIT301，AP 反而更高，差异同时含重筛效应。完整与仅八项都呈现 S3 对 S2 的排序下降。完整 S3 固定阈值仅命中 3 件，不能用极小的 F1 增量掩盖 AP 下降。
- SWaT 的 S3 在 B 的 495 个达到或超过阈值的端点全部由 FIT601 取得最大值，A 尺度触及 1e−6，下游系统阈值约 219111。HAI S1 的 P1_FCV02D 也触及尺度下限，B 有 188 个并列阈值点。这是最大聚合受单目标影响的具体证据，未删除目标或调整尺度。原始分歧满足两残差差的绝对值与反三角界。更改目标当期值不影响该目标当期 S3，不可推及其他目标、后续时刻或独立校准后的分数。

## 4　第四章的路径、背景与保护

R 为工段所有测点的平均重构绝对误差。D 对每个入选目标取原始分歧超过 A 对齐均值的正部，求和后也除以该工段全部测点数。两条工段序列独立校正。每 16 个合法端点先评分后更新，三块估计背景，五块保护突变幅度，断点清空。R′ 与 R′+D′ 各列在 A 按含并列的加一经验上尾转为负十进制对数，跨列取最大。在同一结构接入 S2 时改用原始跨变量残差并重建全部正常参考。

{block('ch4')}
### 4.1　各自校准，各自按正常 B 定阈

{jump('ch4_pairs','ALL')}
- 无保护跟踪在 HAI21 少报 372 个正常点，代价是净损失 2,075 个异常点。保护相对 LIVE 挽回 2,116 个异常点，后半覆盖增加 29.48 个百分点，多报 487 个正常点。与 STATIC 比，STAGE 仍多 115 个误报点、命中同为 47 件，AP 与 F1 均略低。
- SWaT 无保护跟踪减少 317,316 个误报点，同时少命中 18 件。保护多命中 17、19、23、27、28、36 号，增加 2,563 个误报点。含保护的完整校正比 STATIC 少报 314,753 个正常点，仍少命中 12 件。背景并未无损适应。
- 相对 REC_ONLY，联合路径使 HAI 多命中 2 件，SWaT 新增 19、36 号但失去 33 号。相对 JOINT_ONLY，HAI 挽回 T2-E20 但丢失 T5-E09，SWaT 仅多 26 个 TP，却多出 483 个 FP。增加联合路径与 S3 本身不可替代是两个不同命题。

### 4.2　锁定 STAGE 各列原始报警界限

{locked}
共同界限下逐点验证 LIVE ⊆ STAGE ⊆ STATIC、STAGE = R ∪ J。r_only、j_only、both 互斥。protection 为 STAGE 相对 LIVE 的新增，可能与这三个集合重叠。表中的事件数是各集合独立达到 10% 的次数，不能直接相加或当作净新增。共同界限没有用于 S2。

- HAI21 的独立 R 在 J 之外贡献 139 TP、702 FP，令 T2-E20 达线。J 在 R 之外贡献 1,146 TP、856 FP，令 T2-E06、T2-E10、T2-E16 达线。保护本身新增 2,240 TP、561 FP，仅净新增 T2-E10。这与各自定阈的净增量不同。
- SWaT 的独立 R 额外贡献 26 TP、483 FP，没有新增命中。J 独有 1,559 TP、1,756 FP，令 19、36 号达线。保护新增 36,319 TP、2,563 FP。去 28 后仍新增 4,533 TP、2,563 FP 和 5 件命中。[边界配对](tables/locked_pairs.csv) 与 [事件归因](tables/locked_identity.csv) 区分这些含义。

## 5　事件质量与 28 号影响

![官方事件覆盖](figures/02_event_coverage.png)

原闭区间与共同键相交得到 n 个端点，报警 k 个，n>0 且 10k≥n 才命中。后半从零基 floor(n/2) 开始。10、11 号共一秒，27、28 号相邻，点级计数只用唯一端点。SWaT 点标签保留 A ttack 和 Physical 独有区间，官方事件与 Physical 区间分报。HAI 的 HIGH19 全中，覆盖中位数 0.779468。SWaT 的 35 个 Physical 区间中 STAGE 命中 17 个，覆盖中位数 0.076577。

{pretab}
前窗最多取事件等长的连续正常端点，遇上一攻击或间断停止，缺前窗记 NA。首报延迟从原事件开始计，只对至少响过一次的事件汇总。HAI STAGE 有 10 件跨界持续报警，SWaT 有 9 件。SWaT 的 11、28 号没有正常前窗。零延迟不能直接解释为识别到了新攻击。详见 [全事件明细](tables/events.csv)、[分组](tables/secondary_events.csv)、[固定界限事件](tables/fixed_events.csv)。

### 只剔除 28 号评价端点

28 号占 34,209 个正点，其中 STAGE 命中 31,981 点，占全部 TP 的 {31981/38878:.2%}。仅移除这批评价键，不重置其他状态、阈值和前窗。下表采用种子 1，保留主表和所有关键消融。

{block('swat_no28',seed=1)}
{jump('ch4_pairs','NO28')}
完整方案去 28 后仍比 REC 少 275,685 个误报点，AP 高 0.116067，F1 高约 0.304，但事件少 10 件。保护相对 LIVE 的收益仍在，幅度大幅减少。相对同构 S2 的 AP 差略负、命中名单相同。[去 28 全配对](tables/swat_no28_pairs.csv) 另含三判据、基线和共同界限，其他种子见种子配对。

## 6　同机单端点开销

{eff}
![完整排序版开销](figures/03_efficiency.png)

i5-12400F 单线程，RTX 4060，batch=1。每设备路径独立进程，首个正常 B 段局部 0–66 建历史，预热 100 点，连续计时 1,000 点，重置重复 5 轮。含标准化、状态、块更新、传输、评分、报警与同步。共 26 组、130 轮、130,000 个计时端点。DUAL 为纯 CPU。同一设备路径、相同输入和方法的五次重复结果一致。在线与批量连续分数最大绝对差 0.060901，26 组各 1,000 个 B 端点报警均无差异。该抽样核查不等于全部连续分数逐点同值。

1. STAGE 的神经参数与 REC 一致，少于 LSTM-AE、USAD，多于 GDN。另需保存岭系数与经验参考。排序版包体和 CPU 平均时延在六行中均只优于 USAD。GPU 路径也是如此，DUAL 不参加 GPU 对比。CPU 峰值包含解释器和模型加载，STAGE 高于 REC，明显低于 USAD。GPU 峰值 allocated 与 REC 一致，低于其余三个神经基线，不能据此推断总体内存最小。
2. **仅报警版单列。** 同路由下 A、B、T 每个自然合法端点二值报警与完整路径一致。HAI 包体 6,064,832 → 178,508 字节，SWaT 4,824,256 → 78,156 字节，分别缩小 97.06% 和 98.38%。SWaT GPU 平均时延从 1.267 增至 1.278 毫秒。紧凑版没有 AP。详见 [E6 实测说明](E6.md)、[紧凑报警表](tables/fe_alarm.csv) 与 [130 轮原记录](tables/fe_repetitions.csv)。
3. 本轮没有测量 R1/R2 的同机时延。旧 R1 曾有更好排序，不能据此认定 R0 核长最优。近期方法仅沿用本地历史审计。LatentFlow 曾硬停止，MAD-TCN 官方代码不完整，Park 与 Shim、CCM-TAD 的选参与未来信息等问题仍待审查。没有将它们列入本次统一实测。

## 7　三种子、分歧替代与单因素敏感性

{seed}
差值均为 STAGE 减同构 STAGE_S2。种子 1 复用 P0，42 和 43 仅改变 R0 及其下游正常校准，DUAL 固定。三个种子都没有因 S3 替代 S2 而改变命中名单。HAI 平均 ΔAP 为 +0.006344，ΔF1 为 +0.010397，均三次同向，主要反映误报减少。SWaT 的 AP 三次均略降，平均 ΔAP −0.000254、ΔF1 −0.000174。去 28 后仍无一致的正增量。**不支持 S3 在这两套数据上普遍不可替代。**

{roll}
- HAI 三个种子均比各自 REC 和 REC_ONLY 提高 AP、F1。SWaT 只有种子 1 的 STAGE 排序优于 REC，种子 42 和 43 的差为 −0.142143、−0.552951。SWaT 种子 42 在 B 阈值有 247 个并列点，实际越线 345/49,433。种子 43 的 B 越线率约 1%，测试 FPR 却为 67.06%，30 件命中不能单独解读为进步。
- SWaT 种子 43 的保护相对 LIVE 多 234,026 个误报。去掉 28 号后，AP 和 F1 分别低 0.020475 和 0.030483，与另两个种子方向相反。不能宣称保护在长事件以外总能提高报警质量。三种子只描述自身波动，不和单种子基线作显著性比较。[全部差值](tables/seed_pairs.csv) 与 [差值统计](tables/seed_delta_stats.csv)。

{var}
仅在种子 1 上分别改一项。独立进程中的 W=16 与主版参数、自然分数、共同键和报警一致。W=8 在 SWaT 上的 FP 增至 127,230，显示块长敏感。改变 B 分位没有改变连续排序，q995 在 SWaT 上 F1 略增但少命中两件。保留 W=16、q990 为主设置。

## 8　历史证据 H 与独立资格 I

{h}
核对 STAGE-PAIR 四张原表、GUARD 85 项与 STAGE-PAIR 57 项交付哈希，并引用原有逐点回放和读回凭据。本轮没有重复 H 推理。旧掩码与 A/B 定义不同，历史分数没有作为 F 的达标线。

{hc}
上表只核对 v6 存档。SWaT 为 6 个目标各 2,000 对受控样本，核对供体绑定。CoMuT 为 13 个合成案例。两组中 S2 的中位排序均略高或高于 S3。不得将受控结果替代真实攻击。独立验证仍为 PENDING_INDEPENDENT_DATA，见 [资格与执行清单](independent.md)。

## 9　核验、限制与交付

- 随包 12 项、交付验收 11 项通过。7,641,165 个 DUAL 系列自然分数独立回读，12 组神经产物通过验源。核对 62 个分数文件、62 个 B 阈值、4,840 条事件记录和 99 项配对，计数、键、布尔量、AP 与 AUROC 一致。门控及短滞后名单、同输入 S2 恒等、前缀因果、段首重置、共同界限、阈值并列和分数哈希均留档。
- 首次检查发现 CoMuT 一项历史 AP 比 1 大一个浮点单位，保留原值，改以原评分记录逐项匹配，39 组 AUROC/AP 全同。GDN 的 scaler 指向共享 B1 实现，分别核验模型和尺度来源。随包 locked_effects 返回按工段排列的 J 矩阵，评价端按原函数内部逻辑跨工段取任一，逐点验证其等于 J 独有报警与共同报警的并集。计时诊断 CSV 缺项按空字段回读。以上均保留原始失败记录，没有改变评分或阈值。
- 结果只回答本轮两套数据的固定方案问题。未启动 GUARD-02，未改论文章节、历史文件或正式方法，未作测试调参、点调整或未来平滑。详见 [逐项状态](status.json)、[重放指引](REPLAY.md)、[核验清单](SHA256SUMS.txt)。
"""
    tab(tb/'main_with_costs.csv',ex);tab(tb/'pre_event_summary.csv',pre)
    text(R/'REPORT.md',report)
    print('Report characters',len(report))
if __name__=='__main__':execute(run)
