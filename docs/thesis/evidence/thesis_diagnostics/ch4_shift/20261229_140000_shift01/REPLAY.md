# CH4-SHIFT-01 公开版复核

在本目录执行合成测试。使用 Python 3.10 和 NumPy 2.2.5 即可。合成输入不会生成真实研究结论。

~~~powershell
python -B -m unittest discover -s package -p "test_*.py" -v
python -B package/check_sizes.py
~~~

[附件评分核心](package/shift01.py)和[无标签入口](package/run_shift01.py)与本地原件相同。研究工作区的原始执行次序见下文。公开版未包含数据集、逐点报警与分数、模型、参考数组、工作区快照、私人研究设计稿或运行缓存，无法单独重做真实数据实验。完整重放依赖原论文项目和同源封存资料，src 程序不能在发布仓库直接执行。公开源码用 MSCAD_SHIFT_ZIP 环境变量指向本地原始压缩包，协议副本隐藏了本机路径，包内文件校验仅覆盖公开子集。历史检查和交付索引中的原始哈希、禁写 Git 的记录均属于未经改动的研究工作区。

## 原研究环境的执行记录



RETROSPECTIVE_DIAGNOSTIC。交付原目录不可直接重跑。完整复核需要原研究工作树、同版本 Git 索引和所有私有缓存、原压缩包及 p310。只在获得复核授权后，于 ch4_shift 下使用同级全新时间戳目录。将本轮 package、src、protocol.json、git_before.json 原样复制，建立空的 logs 和 tmp。不得修改输入哈希绕过校验。执行根目录为 mscad-thesis。使用 Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2，设置 PYTHONUTF8=1、PYTHONIOENCODING=utf-8、PYTHONDONTWRITEBYTECODE=1，TMP 和 TEMP 指向新目录的 tmp。

先在 package 目录运行 python -B -m unittest -v 和 python -B check_sizes.py，合并标准输出及错误流，分别以 UTF-8 保存至新目录 logs/unittest.txt 和 logs/sizes.txt。每一步必须正常退出。再回项目根目录，依次用 python -B 启动新目录下的文件。

1. src/bridge.py 核对输入。输入清单将 C 与 F、K、Q、V、U 对应到封存的 SHA-256。
2. src/build.py freeze 输出 A.npz、B.npz 和各方法 frozen/*.npz。所有行在两套数据正常期统一锁定。
3. src/build.py score 构造无标签 T.npz。用 C 的静态核复核后写入各行 scores/*.npz。以 scores/keys.npz 的 seg、row、sec 为准，按文件和原始位置保序。
4. src/review.py 复核严格判定、共同边界、截断未来不变性和逐工段完整块接纳差异。
5. src/evaluate_shift.py 此时才解封原标签和事件做评价。主表和共同边界分别导出。
6. src/readback.py 检查表、逐点文件、事件分母、配对差、判定与原指标之间的关系。
7. src/report.py 输出本轮已审核数值的报告，解释段仅适用于该组封存输入。src/seal.py 复核文件哈希和 Git 快照并生成交付清单。

哈希与键核对以当前交付原件为准。新运行可能产生不同时间、日志或文件级摘要。若任一核对失败，停止受影响项并保留失败证据。禁止在当前交付目录覆盖。本文档及报告、CSV、评分状态与标签核验记录统一归属本轮回顾性诊断。
