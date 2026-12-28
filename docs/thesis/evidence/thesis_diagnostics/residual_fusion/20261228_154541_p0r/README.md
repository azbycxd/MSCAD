# P0-R　HAI 正常期 S2 恢复与 SWaT 复现排查

[中文报告](REPORT.md) · [任务书](protocol/MSCAD_P0R_正常期S2恢复与复现排查.md) · [判定](decision.json) · [融合对照](fusion_comparison.csv) · [事件配对](fusion_event_pairs.csv) · [工作点](working_points.csv)

**RETROSPECTIVE_DIAGNOSTIC · 总体 FAILED**

HAI21 使用已有冻结岭回归系数重建正常验证期 S2。固定重构分支后，将 S2 换为 S3，在各自正常 q99 工作点，F1 上升 0.005499，误报点减少 56 个。AP 下降 0.000722，AUROC 下降 0.002048。两套方案命中同样的 45 个事件，共 50 个。

SWaT 的历史融合 AUROC 复现误差超过原容差。未找到同次 3B 运行的原始逐点档案，根因仍待核实。本轮保留[上一轮 P0](../20261228_140015_p0/REPORT.md) 的失败记录和停止条件。

## 发布范围

本目录是诊断结束后单独发布的小型证据。原始报告、任务书、运行日志、审计代码和测试保留原文。报告与本地交付清单中的未上传记录描述封存时的状态。报告内 normal/ 和 hai_normal_only.npz 两个链接指向仅在本地保存的文件。原始数据、预测、逐点分数、模型、依赖缓存和重复源码副本均不收录。

公开版在 input_manifest.json、integrity.json、git_before.json 中隐去个人目录或原研究远端。文档中的交叉哈希仍对应原件。[发布清单](publication_manifest.json) 分列原件及公开副本的 SHA-256，便于核验。

## 复核小型证据

在仓库根目录使用 Python、NumPy、scikit-learn、PyArrow 与 pytest 执行以下命令。

```powershell
python -B -m pytest -q -rs -p no:cacheprovider docs/thesis/evidence/thesis_diagnostics/residual_fusion
```

本地原始环境[通过 56 项检查](snapshots/tests_after.json)。公开版仅在测试收集时定位仓库内脚本，原工作区 Git 索引检查与依赖本地正常数组的检查分别列为跳过。完整正常期重建与逐点核验需要历史工作区和本地资产。
