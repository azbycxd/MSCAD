# CH4-CONSTANT-01　固定均值对照与 SWaT 验证

**RETROSPECTIVE_DIAGNOSTIC · 5/5 项核心工作完成**

[中文报告](REPORT.md) · [指标](metrics.csv) · [配对差值](pairs.csv) · [事件明细](events.csv) · [执行判定](decision.json) · [发布版检查](REPLAY.md)

在 HAI21 PURGED64 上，固定均值 S3 相对固定均值 S2 多检出 81 个攻击点，少误报 87 个正常点。两行命中相同的 47/50 个事件，均丢失工段 REC 已命中的 T2-E20，未达到原预设目标。SWaT 两行 S3 相对工段 REC 均减少误报点，也都丢失事件 2、3 和 14。可选的 SWaT S2 行缺少同源正常期输入，指标留空。

[完整性记录](integrity.json) 与 [原交付清单](delivery_files.json) 对应研究工作区封存时的原件。该阶段未提交，随后由用户单独授权发布。报告、结果表与评分核保留原始字节。[公开版清单](publication_manifest.json) 记录本目录文件及其原件的哈希。研究数据、模型、逐点分数、参考数组、私人工作区快照和日志未上传。
