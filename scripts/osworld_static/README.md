# OSWorld 静态 20 题实验入口

这是独立实验工具。不会修改桌面应用的产品预设。正式快照使用 [20 题固定清单](manifest.json)，保留[评测协议](../../docs/benchmarks/2026-12-26-osworld-static20/protocol.md)。工具只适用于专用实验机器和可销毁的 Ubuntu 来宾，不能连接个人桌面。

## 复测条件

1. 在独立工作目录放置这里的文件。将 OSWorld 提交 `61d031b59b60e8fa350181fbcb522d116552a789` 的检出放在 `upstream/`，将本项目提交 `6a50d4254ae1365c93594af739696dddc5a9421f` 的 `src/` 放在工作目录根下。保留这两份版本，避免污染日常开发工作树。评测器无需任何手工改动。
2. 复用协议指定的 Ubuntu.qcow2、Docker 镜像和 KVM。注册表标签可能更新，核对 Docker image ID。网络端口只绑定宿主回环地址。Python 3.12 环境用 `wheels.txt` 记录的版本，torch 与 torchvision 为 CPU 构建。系统需安装 Docker、ffmpeg、libGL、libportaudio、unzip。运行用户需有 Docker 使用权限。不要将个人账号或 API 凭据装进来宾。
3. 在该工作目录执行以下检查。素材按官方配置下载到单独缓存。每个索引对应题单的一行，从 1 起算。复测使用新的运行目录，避免覆盖既有记录。

```sh
export PYTHONPATH="$PWD/src:$PWD/upstream:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NO_PROXY=localhost,127.0.0.1
umask 077
sha256sum -c frozen.sha256
python -B preload.py > assets.jsonl
python -B test_agent.py
python -B envkit.py
```

4. `python -B run_task.py 1 base` 将从标准输入读取一行有效的测试密钥。通过受控凭据服务的匿名管道输入，禁止交互回显，勿写在命令行、文件、日志或来宾环境中。调用会产生 API 费用。按清单执行 1 至 20，每次新进程，最多两路并行。不要以模型输出修改来宾管理程序。每次尝试输出到独立目录，日志不包含原始键入文本或模型回复。
5. `python -B run_task.py 1 dry` 是无模型的环境对照，仍会启动 VM、进行题目初始化并执行官方判分。与正式尝试使用分开的空白工作目录和独立素材缓存，避免复用输出。原始基线的六次对照单独保存在 `runs/dry/`。
6. 在原始归档的副本内运行 `python -B summarize.py` 和 `python -B replay.py` 可独立核对题单、聚合指标和原始成绩，不需联网。新跑批若没有已知的 SQLite 异常，不要复制旧的 `regrade.json`。第 8 题补判工具 `regrade.py` 只处理本批特定评分异常，要求原始数据库、配置和评分函数。使用系统 Python 3.11.2 与 SQLite 3.40.1。未经命中上述异常不得触发补判。`check_files.py` 是第 6 题结算后对照两份文档的离线检查，绝不参与决策。

原始截图、SQLite、文档、任务输入和私有运行日志不进 Git。本批经逐项检查的 JSON、运行统计和文件指纹另见[公开证据目录](../../docs/benchmarks/evidence/README.md)。不要在未授权的机器上运行任何从网上下载的虚拟机。
