# CH4-GUARD-01 公开版复核指南

在本目录中可用 Python 3.10 和 NumPy 执行下列单元测试。测试使用合成输入，不需要工业数据。

~~~powershell
python -B -m unittest discover -s src -p "test_guard.py" -v
~~~

[评分核心](src/guard.py)、[运行入口](src/run_guard.py)和[测试](src/test_guard.py)与封存版本一致。公开版不含数据集、逐点数组、模型、工作树快照或运行日志，无法单独重做真实数据实验。下文为原研究环境记录。真实数据复核需要完整封存原件及同源缓存。

公开版将工作目录写作 <THESIS_ROOT>，解释器写作 python，gbase.py 通过环境变量 MSCAD_GUARD_ZIP 和 MSCAD_GUARD_MD 定位两份原附件。原协议及历史清单中的哈希仍指向封存原件，不能用脱敏副本替换这些原件进行核验。原任务书中的 Git 限制适用于实验阶段，独立发布没有改变研究工作树。

## 研究环境中的原始复核说明

RETROSPECTIVE_DIAGNOSTIC。原目录已封存，禁止原地重放。实验依赖原始工作树及 Git 只读快照、两份输入附件、历史同源缓存。完整版本和 SHA-256 见 inputs.json、protocol.json、attachment.json 和交付清单。指标使用 Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2。历史工作树变化可能阻止复现，不要替换来源哈希。

本次执行参数见 commands.json 和 logs。以下顺序仅供后续在得到授权的新目录中复核。复制 src、attempt02 下有效的 Python 源码和 attachment.json、git_before.json 到独立的同层时间戳目录，建立空的 logs 和 tmp，设置 TMP、TEMP 指向本轮 tmp，设置 PYTHONUTF8=1、PYTHONIOENCODING=utf-8、PYTHONDONTWRITEBYTECODE=1。所有命令使用 python -B。除单元测试外工作目录为论文项目根。只读独立使用随包入口时应把 A、B、T 路径指向相应数据集目录，状态与评分输出必须是新目录。

1. 进入 src 执行 python -B -m unittest -v，标准错误和输出合并为 UTF-8 logs/unit.txt。无须重新执行开发实验。
2. 在项目根依次执行 src/gbase.py、src/adapt.py freeze、src/adapt.py score。各文件均用新运行目录的完整路径。后两步自动调用原 run_guard.py，两套正常期先共同冻结。只运行一次评分。
3. 后续程序依赖本轮 src 与 attempt02 位于模块搜索路径中。按顺序在同一项目根使用 python -B 执行 attempt02/verify_guard_v2.py、attempt02/evaluate_guard.py、attempt02/readback_guard.py、attempt02/report_guard.py。首个 verify_guard.py 为历史失败核验代码，已由第二次核验替代。原始差异诊断存档不用于评分。本轮文稿内的实数说明仅适用于相同数据和已核对的表格。
4. 最后核对根目录 CSV、各数据集 states/state.npz 和 pred 下键、各行、共同界限、块后状态。seal_guard.py 供本次封存，首次失败记录属于本次执行历史，不必在未来复核时伪造。新目录和时间戳会使日志、路径与部分文件哈希不同。

本次没有对真实数据作额外变体或搜索。预设的 RAW、LIVE 同界限、单路与重叠统计只用于解释，没有新的系统阈值。
