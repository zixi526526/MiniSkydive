# Gemini HTTP 架构与需求

本页是 MiniSkydive Fork 的 Gemini HTTP 文档入口。Gemini HTTP 的实现版本为 `8fe0711`。2026-12-26 的正式回归使用 `ef5e9f7`，两者的 Agent 与题库源码一致。适用范围是通过 HTTP 驱动桌面任务的 Agent。Gemini Live 的实时音视频会话单独维护。

**下一阶段优先优化纯 `gemini-helium`。** 快速执行和反思继续分工，两者先使用同一模型。保留 Flash 快速执行作为低延迟对照。旧称“省配额版”的双模型方案在本文档中按配置称为 **A-900**。目前没有证据表明它消耗的 API 配额更少或账单更低。

| 想了解的问题 | 阅读入口 |
| --- | --- |
| 为什么优先做单模型，调价后如何比较？ | [ADR 002 · 模型选型](adr/002-single-vs-dual-model.md) |
| L4 成绩、API 用量与 Windows 历史数据在哪里？ | [实机基准与计费口径](BENCHMARK.md) |
| 怎样复测 13 题并区分环境故障与真实零分？ | [GCP L4 环境与复测步骤](benchmarks/2026-12-26-l4/README.md) |
| 下一步做什么，何时重新选型？ | [研发路线](ROADMAP.md) |
| 如何接入 Gemini 并隔离凭据？ | [ADR 001 · 原生 REST](adr/001-gemini-native-rest.md) |
| 截图缓存和 API 输入折扣有什么区别？ | [ADR 003 · 上下文缓存](adr/003-context-caching.md) |
| 为什么延后发送第二个请求不保证节省配额？ | [ADR 004 · 请求对冲](adr/004-request-hedging.md) |

## 需求与验收

| 需求 | 观察或验证方式 |
| --- | --- |
| 操作正确，保留同伴改动，允许用户接管 | 同时记录完成率、失误、过时操作、接管干预和同伴改动保留情况。失败与超时也进入统计。 |
| 用户能及时看到响应 | 分开报告首个可见文本的等待时间（TTFT）、动作落地耗时和整局时间。 |
| 费用和限流风险可解释 | 按成功任务核算总费用，另报实际请求数、各模型 token 用量和 429。用量缺失要标明。 |
| 不影响其他协议和会话 | 验证切换服务商时凭据隔离，显式设置优先，切出 Gemini HTTP 后恢复原配置。 |

## 一轮桌面操作如何执行

1. [运行时](../src/skydive_agent/agent/runtime.py) 取得画面和任务状态，组装[快速执行提示词](../src/skydive_agent/agent/prompts.py)。当前预设使用 0–1000 归一化坐标，截图按最长边 640 px、WebP 质量 55 处理。
2. [客户端](../src/skydive_agent/llm/client.py) 选择快速执行模型，[原生传输层](../src/skydive_agent/llm/gemini_native.py) 构造精简上下文并读取流式响应。若首段文本迟迟未到，传输层可向同一模型再发一次请求。
3. 运行时每批最多执行两个 GUI 动作。执行中检查局部与全屏变化，画面变化过大时中止剩余动作。完成前重新观察画面，避免把点击成功当成任务完成。
4. 运行时自适应等待界面稳定，按异常触发[反思](../src/skydive_agent/agent/reflector.py)。反思使用独立提示词和结构化结果，可要求调整计划或继续观察。

## 模型与配置边界

在桌面设置中选 Gemini HTTP 后，[配置预设](../src/skydive_agent/config.py) 使用原生 REST、`stateless_compact`、快速阶段 MEDIUM 图像分辨率和 900 ms 快速请求对冲延迟。历史测试的 LOW、50 ms 属于实验参数。

**测试配置与桌面预设有差异。** [L4 基线](BENCHMARK.md)显式关闭对冲，每题启用独立的音频回采，只有快速请求附带有声片段。音频桥接与成绩导出由外部 v3 运行器完成。选用桌面预设不会自动启用这套测试流程。

下表只列出 Gemini HTTP 下的 `[llm]` 模型字段。[快速模型选择逻辑](../src/skydive_agent/llm/gemini_http.py) 在 `fast_model` 为空时沿用 `model`。对冲开关与模型选择相互独立。

| 用途 | `model`（反思） | `fast_model`（执行） |
| --- | --- | --- |
| 下一阶段主线 | `gemini-helium` | `""` |
| 仅替换执行模型的受控对照 | `gemini-helium` | `gemini-3.6-flash` |
| 复现历史 A 组 | `gemini-4-helium` | `gemini-3.6-flash` |

## 维护方式

新结果追加到基准文档，注明代码版本与测试条件。路线变化时新增或修订 ADR，保留旧结论的适用日期和替代理由，同步更新本页与路线图。早期实现和上游拆分计划见 [Fork Issue #1](https://github.com/zixi526526/MiniSkydive/issues/1)。
