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

2026-12-26 已封存至私有归档 **`2026-12-26-miniskydive`**。共 2,380 个数据文件、102,231,342 字节。包括原有 2,360 份文件和从测试盘补回的 20 份评分产物（15 份正式任务、5 份空操作对照）。补回文件没有改变任何成绩。原文件未重新压缩，完整清单与恢复说明由归档目录保管。

- 归档根目录 `MANIFEST.sha256` 的 SHA-256 为 `a2033e312b00f730ce7ded617aacdee1cd2f938b85b0d2c795da2d3ad962d76f`。持有归档副本时，先核对清单自身的指纹，再在归档根目录执行 `sha256sum -c --quiet MANIFEST.sha256`。
- 本地和异地备份分别恢复到空目录，逐一核对了 2,380 个数据文件和 4 个说明及清单文件。两份归档目录登记记录也已恢复验证。Git 仅公开经审查的材料与批次指纹。
- 两份恢复验证通过后，已删除本次测试在 GCP 使用的实例、系统盘、临时恢复盘、Arena 快照、专用防火墙规则、子网和 VPC。测试保持暂停，没有重新执行模型评测。

以下实验路径相对于私有归档内的 `results/`。新增的 `cloud-outputs/` 与 `results/` 并列。

- `osworld-static20-20261226/` 保存桌面基线。按 `summary.csv` 中的 idx 找到 `runs/base/01/` 至 `runs/base/20/`。每题含 `result.json`、`initial.jpg`、`final.jpg`。对照在 `runs/dry/`。第 8 题原始异常保留在 `runs/base/08/result.json`，补判记录在 `regrade.json`。私有文档和 SQLite 文件在 `cache/`。
- `gcp-live-l4-20261226/`、`gcp-en-l4-cycle2-20261226/`、`gcp-l4-opt10-20261226/`、`gcp-clean-l4-20261226/` 分别为 Live 对照、英文优化、中文优化、中文基线。更早的初测与诊断也已列入[清单指纹](archives.sha256)。
- `cloud-outputs/cache/` 与 `cloud-outputs/control/cache/` 分别保存正式作答和空操作的补充产物。Windows 实机证据在归档下的 `work-*/data*` 子目录，早期 A1 记录在 `Arena-A1/`。

[archives.sha256](archives.sha256) 固定了七份原始清单的指纹。下列只读命令适用于本次开发机原目录布局。若使用私有归档副本，将两处 `../results` 换成该副本的 `results` 路径。无需模型或云端。第一步核对清单，第二步核对 OSWorld 原件。

```sh
index="$PWD/docs/benchmarks/archives.sha256"
(cd ../results && sha256sum --check "$index")
(cd ../results/osworld-static20-20261226 && sha256sum --check --quiet SHA256SUMS)
```
