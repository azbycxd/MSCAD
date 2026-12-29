# FORMAL-01 复核与数值重放

运行 20261229_162639，主协议哈希 b19623b2c0ecc81f923614d29bb4e623d45e12e2f4a348fb0e8b4a240fc7686c。实验目录位于项目根目录下的 outputs/thesis_formal/formal_01/20261229_162639。全部 CSV 在 tables，下游表用 dataset、method、seed、mask、score_sha256 关联。只读审阅包不含数据、系数、模型或逐点分数。包内用 REVIEW_SHA256SUMS.txt，下面的全目录命令只适用于本地项目。

## 只读验证

在 D:/workspace/python/mscad-thesis 根目录使用已有 p310 环境。在 PowerShell 中执行以下命令。无参数时只校验文件，不执行模型。

~~~powershell
$python = 'D:/soft/anaconda3/envs/p310/python.exe'
$run = 'outputs/thesis_formal/formal_01/20261229_162639'
& $python -B "$run/src/replay.py"
~~~

SHA256SUMS.txt 覆盖本次目录下协议、报告、状态、日志、脚本、测试、全部表、模型包、评分、缓存、图和审阅 ZIP。排除清单自身与 tmp。单独的原始输入指纹在 protocol.json、manifests/*、tables/fn_assets.csv 和 tables/asset_inventory.csv。CHECKS 与 START 保持在原附件目录。控制台日志和中途报错保留在 logs。tests/test_delivery.py 会写独立的时间戳验收日志，非只读核验入口。

## 依赖与重放次序

使用现有 p310，Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2、PyTorch 2.12.1+cu126。运行设备、同步、线程、首段取样和定义见 E6.md。需要本地原始授权数据、历史输出、只读 mscad-github 依据快照、v6 的 _deps、既有基线依赖和微软雅黑字体。即使同名文件也须先验证哈希。独立数据不在重放范围。

仅在后续明确批准另一次数值重放时，可在上述命令末尾追加 --fresh 和未使用的 YYYYMMDD_HHMMSS。它仅在同一 formal_01 父目录创建新目录，验证输入，复制本次必要源码，重建起始记录及隔离环境，执行原包 audit_history.py .、test_formal.py .，然后按以下依赖顺序运行，再执行 tests/test_delivery.py。默认不会重跑。这个新目录入口本轮未再次执行，已实际运行并核验的是下列单元。本轮部分独立单元并行，清单按依赖串列。新运行不会复制本次报告和结论。若环境、版本、权限或结果有差异，应隔离原因后再判断。

~~~text
fm.py init
fh.py history
fh_controls.py controls
fd_data.py swat hai merge
fh.py keys
fd_fit.py swat hai merge
fd_score.py swat:normal hai:normal swat:test hai:test merge
fd_readback.py
fn_rec.py swat
fn_rec.py hai
fn_baselines.py swat LSTM-AE
fn_baselines.py hai LSTM-AE
fn_baselines.py swat USAD
fn_baselines.py hai USAD
fn_gdn.py swat GDN
fn_gdn.py hai GDN
fs.py swat 1
fs.py hai 1
f_eval_v2.py P0
fe_test.py
fe_pack.py hai REC
fe_pack.py hai LSTM-AE
fe_pack.py hai USAD
fe_pack.py hai GDN
fe_pack.py hai DUAL
fe_pack.py hai STAGE
fe_pack.py hai STAGE_ALARM
fe_pack.py swat REC
fe_pack.py swat LSTM-AE
fe_pack.py swat USAD
fe_pack.py swat GDN
fe_pack.py swat DUAL
fe_pack.py swat STAGE
fe_pack.py swat STAGE_ALARM
fe_run.py all
fe_collect_v2.py
fe_note.py
fp.py unlock
fs.py prepare_iso
fp.py quant
fn_assets.py
fn_p1.py swat 42
fn_p1.py hai 42
fn_p1.py swat 43
fn_p1.py hai 43
fn_accept.py
fs.py swat 1 16
fs.py hai 1 16
fs.py swat 1 8
fs.py hai 1 8
fs.py swat 1 32
fs.py hai 1 32
fs.py swat 42
fs.py hai 42
fs.py swat 43
fs.py hai 43
f_eval_v2.py P1
fp.py collect
inventory.py
check_results.py
fig.py events
fig.py resource
fig.py pr
pr_steps.py
~~~

fd_* 正常求解和回读线程数 2，资源子进程 1。均从项目根以 python -B 调用对应 src 下文件。任务原输入保留在 MSCAD_FORMAL_01。严禁直接启动写死历史输出路径的旧入口。恢复时以单元正常锁、评分凭证、键及输入哈希为准，不能将失败单元的部分文件当作成功。这里没有神经补训和中断中的训练状态。E6 每次测试真实计时会受系统负载影响，核对时保留五轮分布。

## 表与图

- H 的原始口径在 history_H 和 H_*，I 仅 independent_inventory。F 主表是 main，ch3、ch4 复用同一结果和哈希。seed_stats、seed_delta_stats 给出样本标准差与范围。去 28 的其余种子配对在 seed_pairs，过滤 mask 为 NO28。
- 每个固定路径的前窗和首次报警保留于 fixed_events，其余在 events。非零延迟与攻击前报警须结合解释。NO28 只剔除评价端点，不重新计算时间状态。
- P0_blind 和 P1_blind 是两批评分封存凭据。src/check_results.py 对分数、A/B 校准、原始键、报警、真实标签、事件及成对差值进行交叉复核，结果在 manifests/readback.json。W 的最小源码差异在 manifests/guard_w*.diff。修复见 tables/repair_log.csv。
- 正式 PR 图采用 01_precision_recall_steps 反映并列分数的跳跃。首次连线稿仅留本地。图按召回率分组保留首尾和极值，全精度 PR 数组保存在 figures/pr_raw.npz，所有 AP 用完整端点计算。另两组为事件覆盖和开销。制图数据为 figures 下三个 CSV，正式图均提供 PNG、SVG、PDF。
