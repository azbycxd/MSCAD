> 后续排查见 [P0-R](20261228_154541_p0r/README.md)。HAI21 已完成两套融合对照，SWaT 仍未通过历史复现门槛。下文保留首次 P0 记录。

# Residual fusion diagnostics · P0

**RETROSPECTIVE_DIAGNOSTIC · FAILED**

[中文报告](20261228_140015_p0/REPORT.md) · [阶段判定](20261228_140015_p0/decision.json) · [完整指标](20261228_140015_p0/metrics.csv) · [缺件与恢复要求](20261228_140015_p0/missing_inputs.csv)

HAI21 的校准与融合诊断已完成。SWaT 的正式融合 AUROC 超出复现容差，保留独立单支诊断和历史事件核对。两套数据都缺正常期 S2 逐点序列，无法比较 REC 接入 S2 与 S3 的融合增量。

本目录保存 [任务书](../../../../../MSCAD_P0_Residual_Fusion_Codex.md) 对应的本次报告、脚本、测试和小型证据。20261228_135052_p0 仅收录首次停止的日志、两份正常期检查和前置测试记录。20261228_140015_p0 保留本轮 63 份文件的原始字节。完整来源见 [发布清单](publication_manifest.json)。路径、时间和运行限制均沿用研究工作区的原始记录。

在仓库根目录使用下列命令检查人工样例和已归档结果表。需要 Python、NumPy、scikit-learn 和 pytest。目录中的测试启动脚本专供隔离运行，仓库收集测试时会跳过这个入口。

```powershell
python -B -m pytest -q -p no:cacheprovider docs/thesis/evidence/thesis_diagnostics/residual_fusion/20261228_140015_p0/tests
```

完整复核需要本地历史资产和原有目录结构。原始数据、模型、逐点分数、预测数组及依赖缓存均未收录。复核时只将 src 和 tests 复制到新的空白运行目录，按报告的复核说明操作。请保留归档原样。
