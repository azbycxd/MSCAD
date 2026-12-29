"""Render the sealed 20261229 evidence. No new scoring or selection."""
from pair_base import *
import re
def out(k,s):
    with (R/k).open('x',encoding='utf8',newline='\n') as f:f.write(s.strip()+'\n')
def render():
    cfg=confirmed();a=js(R/'evaluation.json');rb=js(R/'readback.json')
    assert rb['status']=='PASS' and sha(R/'evaluation.json')==rb['evaluation']
    assert sha(R/'upper_bound.json')==a['upper_file']
    verify_local(a['tables'])
    assert a['datasets']['hai']['stage_reference']['pass_all'] and not a['datasets']['swat']['stage_reference']['pass_all']
    assert a['datasets']['swat']['upper']['conclusion']=='EXCLUDED'
    def t(name):return csvrows(R/(name+'.csv'))
    def ds(q):return {'PURGED64':'HAI21','FULL':'SWaT','EXCLUDE_28':'SWaT 去 28'}[q['mask']]
    def num(q,k):return format(float(q[k]),'.6f')
    def pct(q,k):return format(float(q[k]),'.2%')
    def ids(x):return x.replace(' ','、') or '无'
    def row(*v):return '| '+' | '.join(str(z) for z in v)+' |'
    def rows(lines):return '\n'.join(lines)
    def show(q):
        return row(ds(q),q['method'],q['TP'],q['FP'],num(q,'F1'),num(q,'AP'),pct(q,'recall'),pct(q,'FPR'),q['hits']+'/'+q['events'],pct(q,'avg_coverage'),pct(q,'second_coverage'))
    def diff(q):
        tag={'protection':'保护','joint_path':'联合','protected_extra':'保护新增','joint_only':'联合独有','rec_only':'重构独有'}
        return row(ds(q),tag[q['comparison']],*[format(int(q[k]),'+d') for k in ['delta_TP','delta_FP','delta_second_TP']],format(float(q['delta_second_coverage'])*100,'+.2f'),ids(q['new']),ids(q['lost']))
    def before(q):
        return row('HAI21' if q['dataset']=='hai' else 'SWaT',q['event_id'],q['alarms']+'/'+q['endpoints'],q['second_alarms'],q['pre_normal_n'],q['pre_alarms'],pct(q,'pre_rate') if q['pre_rate']!='NA' else 'NA',*[{'True':'是','False':'否','NA':'NA'}[q[k]] for k in ('pre_last_alarm','already_on','pre_all')])
    merged={}
    for q in t('new_hits'):
        k=(q['dataset'],q['event_id'])
        if k in merged:assert merged[k]==before(q)
        merged[k]=before(q)
    hai=a['datasets']['hai']['stage_reference'];sw=a['datasets']['swat']['stage_reference']
    raw=js(R/'scores_lock.json')
    assert [int(q['TP']) for q in t('metrics')+t('swat_no28')]==[6098,3982,5233,38878,2559,38318,6897,2364,6335]
    assert [int(q['FP']) for q in t('metrics')+t('swat_no28')]==[2777,2284,2633,6895,4331,8732,6895,4331,8732]
    report=f"""# 工段级校正的保护与联合路径消融

**CH4-STAGE-PAIR · RETROSPECTIVE_DIAGNOSTIC · 4/4 新增行完成**

工段保护在两套数据上均提高攻击后半段覆盖，同时带回误报。加入 R+D 联合路径在 HAI21 净增 2 件，在 SWaT 净增 1 件并丢失 33 号。**SWaT 单靠在原 MAIN 与 STAGE 报警间切换，无法达到历史事件要求。** 原 GUARD-01 主方案仍为 MAIN，HAI 通过、SWaT 未通过。STAGE 仅作回顾性对照。

## 1　各自正常期定阈

| 数据 | 方法 | TP | FP | F1 | AP | 召回率 | FPR | 命中 | 等权覆盖 | 后半覆盖 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows(show(q) for q in t('metrics')+t('swat_no28'))}

[主表](metrics.csv)与[去 28 号](swat_no28.csv)均按 A 期各列经验上尾、B 期系统最大证据线性 q99、严格大于阈值计算。仅后者排除 34,209 个评价端点，保留原状态、分数和前窗。命中要求 10 倍报警数至少等于事件有效端点数。事件等权，后半从零基 ⌊n/2⌋ 开始。

**HAI21 PURGED64 达成 4/4。** STAGE 命中 47 > 45，历史 stage_REC 的 45 件全部保留，新增 {ids(hai['new'])}，丢失 {ids(hai['lost'])}。TP 为 6,098 ≥ 5,389，FP 为 2,777 ≤ 4,203。T2-E20 从历史 67/119 降到 16/119，仍超过 12 点门槛，后半仅 1 点。历史 stage_REC 无动态校正，不能与下表的 STAGE_REC_ONLY 互换。

保留的 45 件为 {ids(hai['retained'])}。

**SWaT 2015 达成 1/3。** FP 为 6,895 < 40,929。只保留 S3_constant 的 19/31 件，未新增，丢失 {ids(sw['lost'])}。36 件等权覆盖 43.1594%，低于历史 83.1559%。详见[逐件身份核对](retention.csv)。

## 2　两个条件消融

下表为 STAGE 减各自独立校准的对照。保护对照为 STAGE_LIVE，联合路径对照为 STAGE_REC_ONLY。后半 TP 为事件后半内的攻击标签报警点净差，覆盖差单位为百分点。

| 数据 | 作用 | ΔTP | ΔFP | Δ后半 TP | Δ后半覆盖 | 新命中 | 丢失 |
|---|---|---:|---:|---:|---:|---|---|
{rows(diff(q) for q in t('pairs'))}

- **保护有持续覆盖收益。** SWaT 28 号贡献了 31,786/36,319 个净增 TP（87.52%）。去掉此事后仍增加 4,533 个 TP、2,480 个后半 TP 和 5 件命中，代价为 2,564 个 FP。HAI 后半覆盖增加 29.48 个百分点，但新增命中的 T2-E10 后半报警为零，不能将所有新增命中解释为持续检出。
- **联合路径有增量，也有取舍。** HAI 的 AP 增加 0.076545，FP 增加 144。SWaT 的 AP 增加 0.003140，去 28 号后增加 0.050893。33 号从 STAGE_REC_ONLY 的 45/444 降到 34/444，低于所需的 45 点。该对照只支持引入联合路径的整体增量，不能证明 S3 优于 S2。

[净差和双向变动](pairs.csv) · [逐事件配对](event_pairs.csv) · [各自定阈事件](events.csv)

## 3　固定 STAGE 报警界限

逐点验证无保护报警 ⊆ STAGE ⊆ 不抵扣背景报警，且 R 与 R+D 报警并集精确等于 STAGE。下表分别扣除无保护、仅 R、仅 R+D 的报警。保护与路径贡献可能重叠，不能相加。共同界限下均无事件丢失。

| 数据 | 来源 | 新增 TP | 新增 FP | 新增后半 TP | Δ后半覆盖 | 因此达标 | 丢失 |
|---|---|---:|---:|---:|---:|---|---|
{rows(diff(q) for q in t('fixed_increments'))}

SWaT 同界限下联合路径独有 1,753 个误报。在各自定阈时新增 1,223、撤去 3,060，才得到净减少 1,837。不能把净降误报归因于路径并集本身。HAI 的 T2-E20 由 R 路径保住，R+D 单路为 0/119。

[同界限主表](fixed.csv) · [增量](fixed_increments.csv) · [逐事件](fixed_events.csv)

## 4　新增命中的攻击前报警

按 STAGE 新命中 ID 合并展示各对照及历史核验的新增项。[逐项对应表](new_hits.csv)保留比较来源。前窗取同段紧邻起点、最长与事件等长的连续正常后缀，遇缺口或前一攻击停止。跨起点表示前一点和攻击首点均报警。

| 数据 | 事件 | 报警/长度 | 后半报警 | 前窗长 | 前窗报警 | 前窗率 | 前一点 | 跨起点 | 前窗全响 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
{rows(merged[k] for k in sorted(merged))}

23 号存在跨起点报警，19 号前一点报警但首点未延续。17 号前窗报警率 34.31%。28 号无可用连续正常前窗。以上均保留原命中口径，不把命中直接解释为从攻击起点触发。

## 5　两条既有报警的覆盖上限

任何逐点只选择 MAIN 或 STAGE 现成报警的规则，在每件事件上的报警数都不超过两者的逐点并集。只对同键存档取逻辑或，未作切换或方案选择。SWaT 并集命中 28/36，历史必保事件仅 27/31。1、13、16、21 号的并集报警数分别是 32、0、0、1，达标至少需要 94、24、28、73。等权覆盖上限 **69.6873%**，仍比历史低 13.47 个百分点。两项必要条件均失败，故排除这种选择规则。

[精确分数上限](upper_bound.json) · [逐事件上限](upper_events.csv)

## 6　复现与边界

两套输入沿用 GUARD-01 原有分段、映射及状态。各做一次正常期校准和一次无标签回放，冻结先于 T。STAGE 的原始路径、分数、报警和键全部精确复现。附件合成测试通过，错键被拒绝。独立回读核对 24 行指标、688 条事件记录及前窗。初始适配器的索引读取类型与测试日志解析错误在真实评分前修正，失败记录保留，附件与容差未改。

HAI 去重仍有时间外推和历史特征元数据限制。SWaT 旧 3B 仍为 FAILED_FUSION_REPRODUCTION。本轮无训练、重拟合、新模型推理、测试调参、PA、Oracle 或论文修改。

[冻结协议](protocol.json) · [复现记录](reproduction.json) · [独立回读](readback.json) · [重放命令](REPLAY.md) · [交付清单](delivery_files.json)
"""
    out('REPORT.md',report)
    save('decision.json',dict(task='CH4-STAGE-PAIR',status='COMPLETED',new_rows=4,original_primary='MAIN',original_results={'hai':'PASS','swat':'FAIL'},stage_gates={'hai':hai,'swat':sw},upper_bound=a['datasets']['swat']['upper'],protection='两套数据后半覆盖均有增量，代价为更多误报。去掉 SWaT 28 号后仍有收益。',joint='HAI 净增 2 件，SWaT 净增 1 件但丢失 33 号。独立定阈与同界限效应分开。',switching='EXCLUDED',selected_candidate=None,S3_vs_S2='NOT_TESTED',old_3B='FAILED_FUSION_REPRODUCTION'))
if __name__=='__main__':execute(render)
