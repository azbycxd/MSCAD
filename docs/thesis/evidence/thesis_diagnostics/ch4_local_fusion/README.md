# 第四章逐测点联合异常评分原型

**RETROSPECTIVE_DIAGNOSTIC** · [中文实验报告](20261229_022936_366922/REPORT.md) · [七组完整结果](20261229_022936_366922/metrics_full.csv) · [事件变化](20261229_022936_366922/event_changes.csv) · [误报变化](20261229_022936_366922/alarm_changes.csv)

HAI21 PURGED64 的七组对照已完成。主方案命中 47/50，比旧 REC+S3 多命中 2 件，误报点净少 249。相对工段 REC 丢失 T2-E20，未达到预设联合目标。SWaT 缺少同源正常期三元组，未生成新预测，详见 [存档核查](00_verification/swat_archive_check.json)。

## 复核范围

[原始脚本](../../../../../scripts/thesis/07_local_fusion/) 与运行报告、CSV 均按原始字节发布。报告中关于 Git 操作的说明记录实验封存时的状态。此后经单独授权发布。运行回执隐去了本机绝对路径。[发布清单](publication_manifest.json) 记录原件与公开副本的 SHA-256。

使用 NumPy 1.22 以上版本和 scikit-learn，在仓库根目录进入脚本目录后可运行以下检查。合成缓存测试使用约 2 GB 临时空间，不需要真实数据。

```powershell
Set-Location scripts/thesis/07_local_fusion
python -B -m unittest -v test_fusion
python -B mscad_fusion.py --demo
python -B check_cache_io.py
```

[正式输入索引](00_verification/provenance.json) 和 [回读核验](20261229_022936_366922/verification.json) 记录历史缓存与复核范围。完整重放需要原研究工作区的私有缓存。原始数据、模型、逐点评分、部署参数及压缩包均不发布。
