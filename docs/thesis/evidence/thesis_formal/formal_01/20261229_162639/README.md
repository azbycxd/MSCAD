# FORMAL-01　双视角与工段级双路径异常检测

**RETROSPECTIVE_FIXED_PROTOCOL · P0 与 P1 已完成 · 独立验证待数据**

[中文报告](REPORT.md) · [统一主表](tables/main.csv) · [三种子](tables/seeds.csv) · [逐事件](tables/events.csv) · [消融](tables/ch4_pairs.csv) · [效率](E6.md) · [执行状态](status.json)

| STAGE，种子 1 | AP | 正常 B 期 q99 下的 F1 | 误报点 | 事件命中 |
|---|---:|---:|---:|---:|
| HAI21 | 0.643122 | 0.684284 | 2,778 | 47/50 |
| SWaT 2015 | 0.757237 | 0.774532 | 6,892 | 19/36 |

HAI21 中，用 S3 替代同构 S2 后，三个种子的 AP 和 F1 均小幅提高。SWaT 未显示一致增益，种子 43 出现 265,004 个误报点。两套数据的命中事件名单都没有因替换 S2 而改变。数据已用于方法开发，独立验证资格见[核查清单](independent.md)。

## 版本与复核

研究封存后另行授权发布。此处按研究目录结构收录 [原任务包](MSCAD_FORMAL_01/)、[程序](src/)、[专项测试](tests/)和审阅证据。全量研究文件仍保存在本地。历史 SWaT 3B 的 FAILED_FUSION_REPRODUCTION 结论保持不变。

在本目录下可用以下命令核对历史表与运行随包合成测试。参数指向 GitHub 项目根目录，使用已收录的历史评分核心。

~~~powershell
python -B MSCAD_FORMAL_01/audit_history.py ../../../../../..
python -B MSCAD_FORMAL_01/test_formal.py ../../../../../..
~~~

[原始重放说明](REPLAY.md)与本地交付测试依赖研究工作区、授权数据、冻结模型和逐点缓存，不能只凭公开副本重做全部实验。归档测试须按相应入口单独执行。原始日志中的计时表回读修复记录收录于 [fe_collection_readback.json](manifests/fe_collection_readback.json)。

[发布清单](publication_manifest.json)记录源文件位置和逐项哈希。[SHA256SUMS.txt](SHA256SUMS.txt)供校验公开目录中除清单自身以外的文件。[REVIEW_SHA256SUMS.txt](REVIEW_SHA256SUMS.txt)仅覆盖原审阅包的 74 项内容。原研究目录的 720 项全量清单哈希见发布清单。
