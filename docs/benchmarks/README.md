# 测试收尾与证据索引

2026-12-26 · **测试已暂停。** 以纯 Helium HTTP 的 OSWorld-Verified 20 题作为静态桌面基线。未启动 117 题办公专项或 360 题全套。保留现有产品默认设置。历史实验与扩测设想均不自动执行。

**[公开原始记录与来源核验](evidence/README.md)** · [20 份作答](evidence/osworld/base/) · [6 份空操作对照](evidence/osworld/dry/) · [Arena 逐局数据](evidence/arena/)

## 静态桌面基线

| 查阅内容 | 证据 |
| --- | --- |
| 成绩与限制 | [20 题报告](2026-12-26-osworld-static20/README.md) · [逐题 CSV](2026-12-26-osworld-static20/summary.csv) · [运行协议](2026-12-26-osworld-static20/protocol.md) |
| 总分与费用 | [逐次审计](2026-12-26-osworld-static20/audit.json) · [独立复核及 6 次空操作对照](2026-12-26-osworld-static20/verified.json) |
| 未满分与评分异常 | [第 6 题文档遗漏](2026-12-26-osworld-static20/docx_check.json) · [第 15 题 PDF 空白差异](2026-12-26-osworld-static20/pdf_check.json) · [第 8 题 SQLite 原样补判](2026-12-26-osworld-static20/regrade.json) |
| 配置与决策 | [冻结题单](../../scripts/osworld_static/manifest.json) · [执行器及复核工具](../../scripts/osworld_static/README.md) · [ADR 006](../adr/006-static-desktop.md) |

正式样本每题只作答一次。18 题满分，1 题部分得分，1 题零分，严格成功率 90%，平均任务分 94.99%。6 次空操作均为 0 分。模型 152 次请求均有用量，估算 0.520686 美元。结果仅适用于选定的 20 题。执行器提交为 `98d35a0`，原始报告提交为 `6b9a015`，被测 HTTP 源码为 `6a50d42`。

### 已测范围与此前的扩测讨论

按[冻结的官方清单](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/evaluation_examples/test_nogdrive.json)核对任务 ID。已测题数表示基线中与各集合重叠的数量。三行互不重叠。

| 任务集合 | 总数 | 已测 | 未测 |
| --- | ---: | ---: | ---: |
| LibreOffice 单应用，Calc 47、Impress 47、Writer 23 | 117 | 6 | 111 |
| 跨应用 | 93 | 2 | 91 |
| 其他单应用与系统操作 | 150 | 12 | 138 |
| 合计 | 360 | 20 | 340 |

[上游论文表 8](https://arxiv.org/pdf/2612.35593#page=16)给出各应用的平均分。按上述题数计算 `(47 × Calc + 47 × Impress + 23 × Writer) / 117`，得到下列参考值。原论文分项已舍入，推算值不是官方单独发布的 117 题成绩，也不能当作本项目的实测成功率。

| 上游方案 | Calc | Impress | Writer | 按题数加权估算 |
| --- | ---: | ---: | ---: | ---: |
| MiniSkydive | 29.8% | 46.6% | 52.2% | 40.95% |
| MiniSkydive 关闭快速模式 | 48.9% | 50.9% | 60.9% | 52.06% |
| Baseline CUA | 44.7% | 44.5% | 52.2% | 46.09% |
| Freefall | 8.5% | 19.1% | 13.0% | 13.64% |
| Open-Skydive | 4.3% | 8.4% | 13.0% | 7.66% |

## 历史实验

- [中文基线、两批优化和 Windows Live 摘要](2026-12-26-history/README.md) · [中文 L4](2026-12-26-l4/README.md) · [英文 L4](2026-12-26-en-l4/README.md)
- [Helium 与 Live 八题对照](2026-12-26-live-l4/README.md) · [ADR 005](../adr/005-live-vs-helium.md)

## 私有原件与校验

Git 保存报告、题单、工具及通过复核的原始记录。完整私有归档仍单独保管。开发机原始档案位于本次检出同级的 `results/`。下列路径以该目录为根。

- `osworld-static20-20261226/` 保存桌面基线。按 `summary.csv` 中的 idx 找到 `runs/base/01/` 至 `runs/base/20/`。每题含 `result.json`、`initial.jpg`、`final.jpg`。对照在 `runs/dry/`。第 8 题原始异常保留在 `runs/base/08/result.json`，补判记录在 `regrade.json`。私有文档和 SQLite 文件在 `cache/`。
- `gcp-live-l4-20261226/`、`gcp-en-l4-cycle2-20261226/`、`gcp-l4-opt10-20261226/`、`gcp-clean-l4-20261226/` 分别为 Live 对照、英文优化、中文优化、中文基线。更早的初测与诊断也已列入[清单指纹](archives.sha256)。
- 云端保留停机的 OSWorld 测试机及 100 GB 盘。OSWorld 归档副本在测试机用户目录下的 `osworld-static20-20261226/`，归档时两份清单的 SHA-256 相同。旧 Arena 实例和 50 GB 盘已删除，保留恢复快照。收尾时未开机或重跑测试。

[archives.sha256](archives.sha256) 固定了七份原始清单的指纹。下列只读命令在本次检出根目录运行，无需模型或云端。第一步核对清单，第二步核对 OSWorld 原件。

```sh
index="$PWD/docs/benchmarks/archives.sha256"
(cd ../results && sha256sum --check "$index")
(cd ../results/osworld-static20-20261226 && sha256sum --check --quiet SHA256SUMS)
```
