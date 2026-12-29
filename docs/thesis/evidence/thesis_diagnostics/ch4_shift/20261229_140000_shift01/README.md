# CH4-SHIFT-01　工段背景更新与持续异常保护

**RETROSPECTIVE_DIAGNOSTIC · COMPLETED · 15/15**

[完整报告](REPORT.md) · [主表](metrics.csv) · [逐事件](events.csv) · [配对差值](pairs.csv) · [共同边界](locked_comparison.csv) · [研究判定](decision.json)

主方案 S3_joint 在 SWaT 上将误报点从 317,803 减到 47,417，同时丢失静态 S3 命中的 11 件攻击。HAI21 PURGED64 命中 47/50，未能保留工段 REC 命中的 T2-E20。两套数据的联合目标均未达成。研究结论为暂不推荐该方案作为第四章正式候选。

本次发布经实验封存后单独授权。报告只将逐点变更链接替换为汇总表，全部历史指标、事件对照、研究判定及附件的五份 Python 代码保留原值。原件哈希见[本地交付索引](delivery_files.json)，公开副本哈希及差异见[发布清单](publication_manifest.json)。[复核说明](REPLAY.md)列出公开版可执行的合成测试及本地重放限制。
