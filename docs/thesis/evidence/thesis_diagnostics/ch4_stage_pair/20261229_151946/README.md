# CH4-STAGE-PAIR　工段级校正消融

**RETROSPECTIVE_DIAGNOSTIC · 4/4 新增行完成**

[完整报告](REPORT.md) · [主指标](metrics.csv) · [同界限增量](fixed_increments.csv) · [逐事件配对](event_pairs.csv) · [报警并集上限](upper_bound.json) · [复核指南](REPLAY.md)

本轮只增加 STAGE_LIVE 和 STAGE_REC_ONLY，分别去掉突变保护和联合路径。两套数据的原 STAGE 路径、分数、报警及端点键均精确复现。

| STAGE | 事件命中 | 误报点 | 保留历史事件 | 达成目标 |
|---|---:|---:|---:|---:|
| HAI21 PURGED64 | 47/50 | 2,777 | stage_REC 45/45 | 4/4 |
| SWaT 2015 | 19/36 | 6,895 | S3_constant 19/31 | 1/3 |

工段保护提高了两套数据的后半段覆盖率，也增加了误报。加入联合路径后，HAI21 净增 2 件命中，SWaT 净增 1 件且丢失 33 号。SWaT 上即使取原 MAIN 与 STAGE 的逐点并集，也只能保留 27/31 件历史事件。原 GUARD-01 主方案和研究结论保持不变。

本次发布在研究封存后单独授权。[原交付索引](delivery_files.json)和历史校验字段对应本地原件。[发布清单](publication_manifest.json)逐项记录原件与公开副本哈希。报告、结果表、评分核心和合成测试保持原样。
