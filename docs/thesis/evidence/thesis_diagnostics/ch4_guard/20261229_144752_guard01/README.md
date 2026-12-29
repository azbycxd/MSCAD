# CH4-GUARD-01　逐测点背景校正与持续突变保护

**RETROSPECTIVE_DIAGNOSTIC · COMPLETED · 8/8 行**

[完整报告](REPORT.md) · [研究判定](decision.json) · [主指标](metrics.csv) · [逐事件](events.csv) · [配对差值](pairs.csv) · [共同报警边界](locked.csv) · [复核指南](REPLAY.md)

| MAIN | 事件命中 | 误报点 | 目标达成 |
| --- | ---: | ---: | ---: |
| HAI21 PURGED64 | 47/50 | 2,636 | 4/4 |
| SWaT 2015 | 28/36 | 200,094 | 0/3 |

HAI21 保留了工段 REC 命中的全部 45 件攻击，新增 T2-E06 和 T2-E16。SWaT 相对静态 S3 新增事件 2，丢失 1、13、16、21。按 MAIN 共同报警界限计，突变保护在 SWaT 多保住 44,463 个攻击点，同时带回 187,573 个误报点。现有证据不支持将完整方案作为第四章正式候选。

本次为封存后单独授权的发布。原报告、指标、事件表、评分核心与研究判定均按原件保留。首次前缀检查产生的浮点差异见[差异记录](attempt02/prefix_diagnosis.json)，修正核验方式后的结果见[核验记录](attempt02/checks.json)。原始文件以[本地封存索引](delivery_files.json)为准，公开副本以[发布清单](publication_manifest.json)为准。
