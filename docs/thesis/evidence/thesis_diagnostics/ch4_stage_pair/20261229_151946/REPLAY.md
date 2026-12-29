# 公开版复核范围

在本目录执行下列命令可运行两套合成缓存测试，包含故意篡改合成端点键后的拒绝检查。建议使用 Python 3.10 和 NumPy 2.2.5。

~~~powershell
python -B src/test_pair.py
~~~

[消融程序](src/stage_pair.py)直接使用[原评分核心](src/guard.py)和[原入口](src/run_guard.py)。公开包不含数据集、模型、逐点分数、报警数组、缓存或日志。真实数据重放依赖受控研究工作树、原始附件和历史封存输入。下文保留本地复核记录，不能直接在发布仓库执行。公开副本隐藏了本机路径，保留原协议中的哈希和 Git 限制。原件核验须使用本地封存版本。初版 run_pair.py 保留作审计记录，修正了测试进度行解析的版本为 run_pair_v2.py。

## 原研究环境的重放说明

RETROSPECTIVE_DIAGNOSTIC。本次运行已结束。以下命令仅供日后另获授权时复核，不在原目录内重放。环境为原论文 Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2。需要完整、同源的 GUARD、SHIFT、CONSTANT 与其历史评价依赖，以及原项目 HEAD、索引与 Git 状态。历史程序会对来源实行校验。

## 原执行顺序

1. 只读核对工作树，校验原压缩包及 SHA256SUMS，登记 intake.json 并冻结 protocol.json。两份 GUARD 源码逐字节相同。
2. 在 src 内执行 python -B test_pair.py，使用隔离临时目录。两套合成输入和错键拒绝均通过。正常 A/B 先共同完成，每个数据集只调用一次 stage_pair.fit。两个 freeze.npz 的哈希全部记录在 normal_lock.json 后才读取 T。每个数据集只调用一次 stage_pair.evaluate_blind。在 scores_lock.json 固化后方可接入历史标签。
3. 评价入口只导入旧库函数，不启动旧写入入口。evaluate_pair.py 调用 GUARD 的 events、原 get_ground_truth 和 he.rates、ranking、delta、mean_e，按原端点和分段核对历史表。readback.py 从现有数组读取报警、标签与索引，独立验证。report_pair.py 的文字仅适用于已核对的原结果。所有表和检查均保留全精度。
4. [复现记录](reproduction.json)保留时间、原命令、哈希与故障。第一次 Git 索引读取和合成日志解析失败发生在正式评分前。首次脚本和日志保留在 logs。重放使用修正后的 run_pair_v2.py，不需要复刻错误。

## 复核命令

在论文项目根目录执行。先在 outputs/thesis_diagnostics/ch4_stage_pair 下创建全新时间戳目录，在其中只放本包 src、原 intake.json 和本次根目录的 Python 文件，建立空 logs、tmp。保留原 intake 以便对照 Git 摘要和附件哈希。请将 NEW_TIMESTAMP 换成新目录名。所有文件以独占方式创建，旧输出不能复用为新目的地。

~~~powershell
$ErrorActionPreference = 'Stop'
$env:GIT_OPTIONAL_LOCKS = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'python'
$q = (Resolve-Path 'outputs/thesis_diagnostics/ch4_stage_pair/NEW_TIMESTAMP').Path
$env:TEMP = "$q\tmp"
$env:TMP = "$q\tmp"
$env:TMPDIR = "$q\tmp"
function Invoke-StagePairCheck([string]$FileName, [string[]]$StepArgs) {
    & $py -B "$q\$FileName" @StepArgs
    if ($LASTEXITCODE -ne 0) { throw $FileName }
}
Invoke-StagePairCheck 'run_pair_v2.py' @('protocol')
Invoke-StagePairCheck 'run_pair_v2.py' @('synthetic')
Invoke-StagePairCheck 'run_pair_v2.py' @('freeze')
Invoke-StagePairCheck 'run_pair_v2.py' @('blind')
Invoke-StagePairCheck 'evaluate_pair.py' @()
Invoke-StagePairCheck 'readback.py' @()
Invoke-StagePairCheck 'report_pair.py' @()
Invoke-StagePairCheck 'seal_pair.py' @()
~~~

历史观测、模型、评分逻辑和论文均不属于可写范围。原工作树及封存依赖若发生变化，应保留差异并按任务书停止依赖项，不可替换原始哈希或放宽门槛。
