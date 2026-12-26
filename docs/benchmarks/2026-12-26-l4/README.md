# 2026-12-26 · 纯 Helium L4 测试环境

[逐题结果与费用](../../BENCHMARK.md) · [测量数据 CSV](summary.csv) · [原始协议 JSON](protocol.json) · [架构与需求](../../ARD.md)

本协议固定一次回归测试的输入、运行器与判分方式。每次比较保留同一组题目和难度，只改变待验证的因素。修改浏览器、音频、历史帧或动作权限时，另建批次并记录差异。

## 版本和资源

| 项目 | 实测配置 |
| --- | --- |
| 代码 | [MiniSkydive Fork `ef5e9f7`](https://github.com/zixi526526/MiniSkydive/tree/ef5e9f7cb0c168e3f12508328ff8eb1b88286414)，运行器 v3 |
| 主机 | GCP Compute Engine，`us-central1-a`，Spot `c3-highcpu-4`，4 vCPU、8 GiB，Debian 12 x86_64 |
| 磁盘与回收 | 50 GB 分区级 `pd-balanced`，不随实例删除，Spot 回收动作 STOP，120 秒预通知。停机后磁盘仍计费 |
| 进程隔离 | 串行执行，每题独立 Docker 容器、Chromium、Xvfb、PulseAudio 和临时目录。非 root，根文件系统只读，移除全部 capabilities，禁止提权，无端口发布 |
| 容器预算 | 6 GiB 内存，无额外交换额度，共享内存 1 GiB，临时目录 1,700 MiB，PID 上限 512。实测最高内存峰值 784.2 MiB |
| 软件 | Python 3.12.16、Playwright 1.66.1、Chromium 156.0.8078.159、httpx 0.29.0、mss 10.2.0、Pillow 13.0.0、NumPy 2.5.5 |
| 画面 | Xvfb 1600×1000×24，浏览器窗口 1460×946，页面视口 1366×768，缩放 1，视口原点 (0, 88) |
| 渲染 | 所有题统一使用 ANGLE、Mesa llvmpipe、`--disable-gpu-compositing`。保留 E4 的 WebGL 2 与 MuJoCo WASM，未挂载 GPU |
| 网络 | 题库使用本地文件和离线浏览器上下文。断网预检使用 `--network=none`，模型测试容器保留 Gemini API 出口 |

[协议清单](protocol.json)保存完整提交、源码树、题库树、Docker 镜像 ID、运行器文件 SHA-256 和运行顺序。清单自身的 SHA-256 为 `7ca147aa29fcb1e3e1304c8f12be3f6aa64d7193f53b3b48398462f56b16c599`。镜像 ID 标识本次使用的本地镜像。复测需要另备归档的 v3 运行器和镜像。清单只用于校验，仓库没有发布镜像、运行器或云端登录配置。

### 进程参数

- 容器使用 `python:3.12-slim-bookworm` 构建。`LANG=C.UTF-8`，`XDG_SESSION_TYPE=x11`，`LIBGL_ALWAYS_SOFTWARE=1`，`LP_NUM_THREADS=3`，`OPENBLAS_NUM_THREADS=1`，`OMP_NUM_THREADS=1`。
- Chromium 以有头模式运行，使用 `--use-gl=angle`、`--use-angle=gl`、`--ignore-gpu-blocklist`、`--disable-gpu-compositing`、`--autoplay-policy=no-user-gesture-required`、`--disable-background-networking`、`--window-position=0,0` 和 `--window-size=1460,946`。容器重建时上游软件包可能变化，不能仅凭基础镜像标签确认环境相同。
- PulseAudio 虚拟输出为 48 kHz 双声道，监听源 `arena.monitor`。Xvfb 禁止 TCP 监听。运行器先从 X11 视口抓取 JPEG（质量 83），再按模型请求参数编码为 WebP。

## 统一评测配置

| 项目 | 固定值 |
| --- | --- |
| 游戏 | 中文、模型角色、官方种子、L4，每题一次。A1 以外的题用 `single` 和 `live-01` |
| 版本 | B1、B2、B3、D1、D2、E1、E2 选择 `advanced`，E4 为 `mujoco-wasm`，其余常规题为 `classic` |
| A1 | 独立页面 `drill`，显式选择 L4、`A1-official-v1`、5 轮，每轮满分 120，合计 600 |
| 模型与传输 | 执行、反思均为 `gemini-helium`，Gemini 原生 REST，`stateless_compact`，关闭并发对冲，网络超时 20 秒 |
| 感知与执行 | 快速阶段 `MEDIA_RESOLUTION_MEDIUM`，反思阶段 `MEDIA_RESOLUTION_HIGH`，WebP 最长边 640 px、质量 55，归一化坐标 0–1000，执行器为 LinuxExecutor，最多两个 GUI 动作一批 |
| 反思与记忆 | `smart`、`on_anomaly`，快速阶段连续步数上限 16，单题最多 128 步。无持久桌面记忆、跨局历史恢复或主动看屏 |
| 保护上限 | 提交提示词后最多等 40 秒启动，离开开始页后另计 300 秒。每题 180 次请求，整批 800 次，启动下一题前检查剩余额度是否够容纳整题 |

运行器校准窗口，设置题目、获取页面提供的标准提示词并下载成绩。开局和操作由模型决定。模型只接收提示词、实际画面、真实音频和操作反馈。禁止用题库源码、DOM 状态或导出事件指导动作。所有题共用相同的文本、左右键、滚轮、拖拽、单键和有限的页内编辑快捷键权限。禁止启动外部应用、执行 shell 或通过快捷键导航浏览器。

音频来自 PulseAudio 虚拟输出的监听源，16 kHz 单声道。采集线程在推理时持续读取。只有快速请求携带 WAV，前后窗口最多重叠 0.75 秒。全静音可跳过，有声窗口收到 HTTP 200 响应头才推进读取位置。反思不消耗音频。这样避免旧版按 7 秒窗口硬裁切，但声音仍随请求逐段送达，模型等待响应时不会自动补发所有历史画面。

## 复测与验收

1. **核对版本。** 比对清单与镜像、运行器和测量对象。原批次核对了题库与 Agent 的 97 个文件。复测新提交时登记新哈希并注明唯一计划变量。
2. **断网预检。** 在已部署的 v3 运行器目录分别执行 `./run test`、`./run smoke`、`./run inputs`、`./run render`。本批通过 138 段音频校验及 13 题离线检查。另以 `./run fixture` 验证导出格式时，本批使用的是正式 L4 定版前的 L1 样例，正式计分另行核对 L4 的满分与种子。浏览器收到 18 组按键与 12 个点击或拖动端点，最大偏差 0.5 像素。首次滚轮探针在刚注册监听时漏收事件，等待浏览器提交监听后连续三次送达。该等待只用于探针。
3. **校验开局。** 逐题核对提示词哈希、角色、难度、版本、种子、焦点、音轨信号和回调间隔。L4 预检中 12 道二维题的目标为至少 55 Hz、P95 间隔不高于 22 ms。E4 单独检查 WebGL 上下文与仿真时钟。预检与模拟输入不计分。
4. **按顺序执行。** 在已授权环境用标准输入管道向 `./run <题号>` 传递测试凭据。不得写入命令参数、配置、日志或镜像。先跑 A1、D2、B1，核对正式导出和声音送达后，这三局原样计入。随后依次跑 A2、B2、B3、C1、C2、D1、E1、E2、E3、E4。每题落盘，鉴权或限流错误暂停新题。Spot 中断时保留既有记录，单独标记未完成尝试。
5. **按导出验收。** A1 核对角色、种子、5 轮逐轮得分和作废标记。其他题核对 `id`、`edition`、`lang`、`role`、`mode`、`level`、`seed`、`score`、`pass` 与 `voided`。只统计有效结算，不用分数阈值猜测通过。脚本截断、失焦、错误、无效和缺失导出单列，游戏自身判定超时仍可产生有效分数。不得用重跑高分替换首轮结果。

本轮预检中，二维题为 60.0–60.4 Hz，P95 间隔 17–18 ms。E4 为 24.6 Hz，P95 间隔 43 ms，未发生 WebGL 上下文丢失。这组数据取自无模型预检，正式局采样见[逐题成绩](../../BENCHMARK.md)。

本轮未观察到脚本截断、失焦、浏览器异常、非结算阶段输入拦截或反思携带音频。记录的缓冲主动裁切为 0 ms。每局结束时仍可能有未传输的尾段，不能据此认定全程音画同步。云端缓存、网络和采样有波动，回归时应保留逐局数据。

## 如何读逐题数据

[summary.csv](summary.csv) 每题一行。空值表示未提供或不适用。原始事件、逐请求记录、录音和截图不随此文档发布。

- `score`、`maximum`、`passed`、`task_metrics` 为题库结果。A1 的 `passed` 留空。不要把它直接混入千分制平均分。
- `seconds` 和 `launch_s` 分别是开局至结算、提交提示词至开局的秒数。`first` 和 `p95` 是快速请求首段延迟（ms），`first_count` 是样本数。`raf` 为回调频率（Hz），`mem` 为容器峰值内存（MiB）。
- `req` 为请求总数，`reflect` 为其中的反思请求数。`usage` 为有用量的请求数，`no_response` 表示缺少响应头。`harness_stopped` 表示结算后运行器停止了尚在进行的模型任务，需结合 `status` 判断。
- `input` 包含 `audio` 与 `cache` 对应的输入 token，`cache_fields` 是返回缓存计数的响应数。`output` 与 `thinking` 分开记录。`usd` 只估算已报告的用量，汇总时从原始 token 重新计算。
- `inter_action_ms` 包括同批操作及等待间隔。`audio_drop_ms` 表示采集缓冲主动截断时长，`tail_ms` 为结束时未送出的尾段，`audio_gap_s` 为采集线程相邻读取的最大时间间隔。
