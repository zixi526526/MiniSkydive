# OSWorld-Verified · 相对静态桌面 20 题协议

## 基线范围

- 固定 [OSWorld 源码 61d031b](https://github.com/xlang-ai/OSWorld/tree/61d031b59b60e8fa350181fbcb522d116552a789) 及其 Ubuntu [test_nogdrive.json](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/evaluation_examples/test_nogdrive.json)。从 360 题中事先人工选取十类各两题，使用原始英文说明。选择环境变化风险低、无需个人账号或外部代理、能从最终状态判定的操作。保留两项跨应用任务。未按结果选题，没有随机代表性。
- [MiniSkydive 论文](https://arxiv.org/pdf/2612.35593)的 OSWorld-Verified 条件为 Ubuntu、1920×1080、最多 30 步，360 题平均任务分 47.5%、严格成功率 47.2%。本轮采用相同分辨率和步数上限，模型、样本、执行器和输入约束不同。不能用子集成绩宣称超过论文。
- 主指标为 OSWorld 原评分函数返回 1 的题数除以 20。平均任务分保留部分分，按 20 个原始评分等权计算。基础设施未解决时只报告有效题数和原始结果，不补零。每题一次模型尝试。不得因模型失败换题、改配置或用重试覆盖。另作空操作对照，不计入分母。

## 环境与硬件

- GCP us-central1-a，C3 Standard 8 Spot，8 vCPU、32 GiB、100 GB pd-balanced，Intel Xeon Platinum 8481C，嵌套虚拟化。宿主 Debian 12，Docker 20.10.24。每个任务独立启用 Docker、QEMU、KVM 和全新的 Ubuntu 来宾，使用只读基盘和临时写入层。实际进程检查 -smp 4、-m 8G 和 KVM。最多两个来宾并行，每批等待两题完全退出再开始下批。端口只绑定 127.0.0.1。
- 上游论文没有指定桌面宿主的 CPU 和内存。H800 用于语音识别或本地模型。上游 [Docker 默认](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/desktop_env/providers/docker/provider.py)为每个来宾 4 vCPU 和 4 GiB。[AWS 配置](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/desktop_env/providers/aws/manager.py)为 t3.xlarge，不能据此反推论文硬件。本次每个来宾提高到 8 GiB。处理器并非独占，网络与共享负载仍会影响耗时。
- [官方 Ubuntu 镜像](https://github.com/xlang-ai/OSWorld/blob/61d031b59b60e8fa350181fbcb522d116552a789/docs/guest-image-status.md)的压缩包 SHA-256 为 `b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712`。Docker 镜像 ID 为 `sha256:fe8d9a5e5ad6c593d059887ea2c790481b3f32dd42fa961f2441cdbbe2c70cf4`。启用官方 server_update=auto 和 suppress_update_popups，预载所选题的输入及评分参考文件。参考文件仅供评分器使用。

## 模型和权限

- [纯 Helium HTTP 冻结源码](../../adr/006-static-desktop.md)的 Git 提交为 `6a50d4254ae1365c93594af739696dddc5a9421f`。只调用 gemini-helium，Gemini native REST，无对冲，stateless_compact。快速执行与智能反思共用同一个模型。请求超时 30 秒，仅允许尚未输出的传输错误或空响应补试一次。每题上限 70 个实际调用、420 秒 Agent 时间。无跨题记忆。
- 本轮针对桌面小字保留 1920 像素长边，截图 JPEG 93，线上 WebP 80，HIGH。每次只允许一个 GUI 动作，等待也计步。运行时决策上限 30，实际传入 env.step 的输入也不超过 30。动作执行后先等 0.2 秒，Agent 侧固定等待 450 毫秒。与此前 640 像素、两动作批量的 Arena 预设分开记录。
- 模型仅接收屏幕、原始指令、通用权限说明和自身的操作反馈。停用终端、访问辅助树、音频、Shell、外部服务以及自动化专用解题动作。通过白名单将单条动作翻译为固定的 PyAutoGUI 调用。无任意 Python 输入。官方初始化与验收脚本可读写来宾系统。模型不接收参考答案、内部状态或评分。
- 结束时由官方 DesktopEnv.evaluate 执行 postconfig 和判分。部分题会由官方脚本完成最后的保存或关闭窗口。获得满分只表示通过该题判据，不保证模型独立保存、没有副作用或完成了真实办公交付。
- 费用为返回的用量按 [Gemini Helium 标准价格](https://aistudio.google.com/docs/pricing#gemini-helium) 估算。每百万 token 普通输入 1.50 美元、显式缓存读取 0.075 美元、输出和思考 7.50 美元。未核对账单，不含代理订阅、网络、税费、长期保留或抵扣。

## 费用边界与恢复

- 两路并行从首题启动到末题评分历时 797 秒。按本轮 [C3 Spot](https://cloud.google.com/spot-vms/pricing) 的 c3-standard-8 每小时 0.128976 美元、[100 GiB 平衡盘](https://cloud.google.com/compute/disks-image-pricing) 每小时约 0.0137 美元和 [Spot 外部 IPv4](https://cloud.google.com/vpc/network-pricing) 每小时 0.0025 美元，正式计分期的主机、盘和地址合计约 0.032 美元。计入正式模型请求约 0.553 美元。额外准备、升配、诊断、归档和停机时间另计，最终以账单为准。
- 测试后曾保留预装环境。2026-12-26 完成[原件归档与两份独立恢复验证](../README.md#私有原件与校验)后，已释放测试实例、100 GB 测试盘和旧 Arena 恢复快照。复测需重新创建环境。
- 原始归档包含首尾截图、每局输入类型和坐标、请求元数据、只读 SQLite 判分证据、脱敏报告和已锁定的源码。可在归档副本中执行 `python3 -B summarize.py` 与 `python3 -B replay.py` 重新聚合，使用 `sha256sum --check --quiet SHA256SUMS` 验证文件。复测时从独立的干净工作目录开始，不覆写本次样本。
