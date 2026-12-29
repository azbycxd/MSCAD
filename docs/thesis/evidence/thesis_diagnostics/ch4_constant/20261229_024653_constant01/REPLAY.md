# CH4-CONSTANT-01 复核说明

在 GitHub 仓库根目录运行以下命令。10 项小型合成测试只依赖 Python 和 NumPy，使用仓库内[先前冻结的原型](../../../../../../scripts/thesis/07_local_fusion/mscad_fusion.py)。

```powershell
python -B -m unittest discover -s docs/thesis/evidence/thesis_diagnostics/ch4_constant/20261229_024653_constant01/src -p test_kernel.py -v
```

[原测试回执](receipts/tests.json) · [HAI 评分核对](receipts/hai_scores.json) · [SWaT 评分核对](receipts/swat_scores.json)

## 研究环境重放边界

原运行使用 Python 3.10.19、NumPy 2.2.5 和 scikit-learn 1.7.2。完整重放需要原始工作树、私有缓存、原始协议及索引校验凭据。公开版只支持合成测试与已发布的结果核对。协议内的机器目录已替换为占位符，common.py 按发布目录定位原型并校验该协议副本的摘要。原交付物中的交叉哈希仍对应本地原件。

本地程序顺序为 sources、test_kernel、normal 的 hai 和 swat、normal lock、score_v2 的 ties、hai 和 swat、evaluate_v2 的 hai 和 swat、assemble、report、seal。第一次 NPZ 写入时 file 参数重名，首次历史 CSV 回读时数值为字符串。保留 score.py 和 evaluate.py 供追溯，有效实现分别是 score_v2.py 和 evaluate_v2.py。原异常日志及空文件留在研究工作区。结果复核使用完整精度，未调评分公式或容差。
