# CH4-REF-01　HAI21 共享记录与 SWaT 重构误报复核

**RETROSPECTIVE_DIAGNOSTIC** · [中文报告](REPORT.md) · [研究判断](decision.json) · [原实验检查](integrity.json) · [发布清单](publication_manifest.json)

去除 43,202 个共享输入端点后，HAI21 的真实工段 REC 比全局校准少 2,198 个误报点。S3 单支相对 S2 增加 4 个命中事件，两项融合命中的事件相同。SWaT 中，AIT201 对 24.2167% 的原误报必要。固定限幅让 SWaT 丢失 9 个命中事件，HAI21 丢失 7 个，不建议替换正式评分。

- [重叠区间](overlap.csv) · [掩码计数](mask_counts.csv) · [冻结结果重评](hai_metrics.csv) · [配对差值](hai_pairs.csv) · [时间持续性](hai_persistence.csv)
- [逐项归因](swat_attribution.csv) · [限幅对照](cap_metrics.csv) · [事件变化](cap_event_changes.csv) · [历史复现与限制](checks.csv)

## 发布边界

本目录经后续单独授权发布。原报告和 decision.json 中关于未提交、未上传的说明记录实验封存时的状态。正式论文、方法及本地证据均保持原样。SWaT 旧 3B 融合复现失败的记录保留。

代码和小型结果表保留原始字节。报告调整了本地链接，协议和正常参考隐去本机绝对路径，完整性摘要去除私有输入路径列表。原有交叉哈希指向本地原件，发布清单另列 GitHub 副本哈希。较大明细、原始数据、模型、逐点缓存、日志与本机重放指令仅在原工作区保留。

## 复核

本地原实验[通过 28 项检查](receipts/finaltests.json)。GitHub 副本使用 Python、NumPy、pandas、scikit-learn、pytest 复核合成测试和小型结果，4 项依赖本地资产的测试显式跳过。请在仓库根目录运行以下命令。

```powershell
python -B -m pytest -q -rs -p no:cacheprovider docs/thesis/evidence/thesis_diagnostics/ch4_reference/20261229_010137_ref01/tests
```

完整复核需要原仓库和本地资产。正常期以 normal_exact.py 为准，E3 表序以 persistence_order.py 为准。保留最初校验未通过的两个脚本供追溯。
