# 原始评测记录 · 2026-12-26

[证据总览](../README.md) · [OSWorld 报告](../2026-12-26-osworld-static20/README.md) · [历史摘要包](miniskydive-evidence-20261226-7b60b5e.zip) · [公开文件校验清单](SHA256SUMS)

本次补充已有记录，没有重跑评测。历史 ZIP 固定在提交 `7b60b5e`，不含本目录后来补充的原始记录。完整的本地归档保持不变。

## OSWorld-Verified

- [正式作答](osworld/base/)有 20 份原始 JSON，[空操作对照](osworld/dry/)有 6 份。按[逐题数据](../2026-12-26-osworld-static20/summary.csv)中的编号查找，例如[第 3 题](osworld/base/03/result.json)。记录包含动作、坐标、时间与模型用量。输入文字的动作只记字符数，未保留输入正文或模型完整回复。
- [第 8 题原始记录](osworld/base/08/result.json)保留 SQLite 评分异常。最终成绩取自[同一份导出数据库的独立补判](../2026-12-26-osworld-static20/regrade.json)，没有重复作答。只凭公开文件可以复算汇总分，但不能替代对数据库本身的判分。
- [执行日志](osworld/logs/)中 first、rest、control、summary.log、verify.log 与原件一致。tests.redacted.txt 仅用 `<workspace>/` 替换了两处宿主机路径。
- [52 张首尾截图的 SHA-256](osworld/screenshots.sha256)按原始 JPEG 文件计算，供持有本地归档的人核对。result.json 中的 initial 和 final 指纹来自保存 JPEG 前的原始截图字节，二者用途不同。

### 来源核验

抽取的 20 题来自 [XLANG 的 360 题清单](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/evaluation_examples/test_nogdrive.json)。核对了清单和 20 份场景配置，均与上游固定提交的文件逐字节一致。任务指令沿用原文，模型额外收到统一的 GUI 权限与步数说明。[来源及配置指纹](osworld/provenance.json)

[素材记录](osworld/assets.jsonl)每行依次为缓存路径、字节数和 SHA-256。34 条记录对应 29 个不同的 [XLANG 官方缓存](https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache)链接，重新核对的大小和指纹全部匹配。[Ubuntu 压缩包指纹](osworld/image.sha256)与[上游发布值](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/docs/guest-image-status.md)一致。

模型运行在隔离来宾提供的桌面画面上。第 8、18 题使用相同的官方 Thunderbird 样例配置。样例邮箱、参考文档作者字段与测试人的账户应分开看待。没有发现测试人的私人工作文件或邮箱被加入题面。仅在宿主端调用服务时使用测试凭据，未将其写入公开记录。

## Skydive-Arena

以下文件保留原始内容和有效性标记。包含失败、未结算、作废及单列的诊断记录，不能把文件数当作有效通过数。

| 批次 | 记录 | 说明 |
| --- | ---: | --- |
| [中文回归](arena/gcp-clean-l4-20261226/attempts/) | 13 | 逐题 JSONL |
| [第一批优化](arena/gcp-l4-opt10-20261226/) | 32 | 按方案划分 |
| [第二批优化](arena/gcp-en-l4-cycle2-20261226/) | 34 | 按轮次划分 |
| [Live 对照](arena/gcp-live-l4-20261226/) | 26 | 24 次正式尝试、2 次诊断 |
| [Windows C2](arena/windows/) | 14 | 已导出的 official.json，未覆盖无结算尝试 |

## 公开范围与校验

只发布逐项核过的材料。未公开原图、录屏、样例邮件索引、文档与原始素材缓存、来宾磁盘或含本地路径的日志原件。原始归档位置和总清单指纹见[归档说明](../README.md#私有原件与校验)。

在本目录执行 `sha256sum -c SHA256SUMS` 校验公开文件。运行 `python3 verify.py` 可在不调用模型的情况下，核对正式作答与空操作记录、配置指纹、补判关联、得分和请求数。此处采用的是 [OSWorld](https://github.com/xlang-ai/OSWorld) 的英文任务说明，项目采用 [Apache-2.0](osworld/LICENSE) 许可。
