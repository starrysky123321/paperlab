# ReAct 离线依赖环境

支持本机 Linux Docker 和可通过 PYTHONPATH 导入的 Python wheel。调用方需提供可信镜像 ID、独立缓存目录、受控 wheel 目录和完整锁定清单（含传递依赖）。这些路径与哈希由后端提供，不能由模型或仓库直接指定。任务目录与两个存储目录应彼此隔离。

```python
from module_agent.react.adapters.environment import EnvironmentManager

manager = EnvironmentManager(cache_dir, wheel_dir, image_id)
prepared = await manager.prepare(wheel_sha256_by_filename)
runner = prepared.runner(task_dir)
result = await runner.run("python task.py", timeout_seconds=20)
```

每次 prepare 用镜像 ID、安装命令和排序后的清单生成环境 ID。同一环境用 Linux 文件锁串行构建。首次安装时将 wheel 复制到临时目录并核对 SHA-256，在断网容器内运行 pip。成功后将目录改名发布。缓存命中时重新计算已安装文件的摘要，损坏时重建。每次 run 使用全新容器，依赖目录只读，工作目录可写。环境不会保留 shell 状态。当前没有自动清退策略，生产接入前需设置容量管理。API 可按下文配置启用，默认关闭。

## 本地验证

在 V2 根目录使用已安装项目的虚拟环境，准备本地 python:3.11 镜像及 Linux x86_64 CPython 3.11 的四个 wheel。脚本内记录文件名和预期 SHA-256。已有对应文件时跳过下载。

```bash
python3 -m pip download --index-url https://pypi.org/simple --only-binary=:all: --python-version 311 -d workspaces/offline/wheels networkx==3.4.2 Whoosh==2.7.4 rank-bm25==0.2.2 numpy==1.26.4
.venv/bin/python scripts/check_react_environments.py workspaces/offline/wheels
.venv/bin/python -m pytest tests/react -q
```

脚本使用临时缓存和独立的工作目录，结束后清理。prepare 的计时不含下载、拉取镜像或执行任务。run 的计时含容器启动、任务执行和退出。样例仅验证图计算、全文检索与排序的执行环境，不测论文复现率。

## ReAct 工具接入

在本机 Docker 可用的服务进程中配置 REACT_ENVIRONMENT_ROOT 为可信目录的绝对路径。目录内的 catalog.json 记录 image_id（本地不可变 Docker ID）、python_version（由管理员标注）和 wheels（文件名到 SHA-256 的映射）。每个包版本只允许一个适配该镜像的 wheel。目录下的 wheels/ 存放包，cache/ 由管理器创建。禁止用仓库中的清单充当管理员配置。运行服务、缓存和 Docker 需使用相同的主机路径。

配置后，断网 Docker 任务使用清单指定的镜像，每次任务独立选择依赖。local 和 bridge 任务沿用原有工具。inspect_environment 列出可选的精确版本和当前任务已选的包，不枚举基础镜像中的预装库。prepare_environment 替换所选集合，install_dependencies 追加或更新。两者都只接受 packages 字符串数组，例如 `{"packages":["numpy==1.26.4","rank-bm25==0.2.2"]}`。必须显式提供传递依赖。安装失败保留上次成功的环境。

run_in_sandbox 和 run_acceptance 使用当前任务选中的同一套依赖，各自启动新容器。实际切换环境会撤销旧验收证据，重新记录目标产物的初始状态。检查点记录镜像、环境 ID、包列表和资源限制，尚未提供自动恢复。验收仍使用任务工作目录，完整的独立工作目录验收另行实现。

### 离线回放

在上节的四个 wheel 到位后，从 V2 根目录运行：

```bash
.venv/bin/python scripts/check_react_environment_tools.py workspaces/offline
```

脚本在实验目录生成 catalog.json，保留缓存，不修改服务配置。使用预设决策驱动 ReAct 引擎及真实容器，保存各步观察值到标准输出。BM25 用例先尝试缺少 NumPy 的清单，再准备 NumPy 并追加 rank-bm25。该回放仅衡量执行工具的行为。

## 可选的 PyPI 解析模式

为在线解析单独设置一个 REACT_ENVIRONMENT_ROOT，使用可信的本地镜像 ID 和与其匹配的 Python 版本。该模式的 catalog.json 示例为

```json
{
  "image_id": "sha256:<本地镜像的64位十六进制摘要>",
  "python_version": "3.11",
  "resolve_pypi": true,
  "wheels": {}
}
```

resolve_pypi 默认关闭。开启后由运行后端的主机调用 uv pip compile（实测 uv 0.13.9），目标为 CPython、Linux x86_64、manylinux_2_17。使用固定 PyPI 索引，仅接受包名、精确版本或简单版本范围，不接收仓库提供的 URL、源码构建、本地路径、索引参数、extras 或环境标记。模型提交直接需求，例如 `{"packages":["levenshtein==0.27.1"]}`。追加包时重新解析全部直接需求，间接依赖版本可随之变化。解析或安装出错后仍使用原环境。

每份锁最多 32 个包，所选 wheel 合计最多 32 MiB。上限针对解析后的 wheel，不包括 uv 解析索引的流量和缓存。下载器仅接受 files.pythonhosted.org 的 HTTPS wheel 地址，拒绝重定向，校验文件长度和 SHA-256 后发布。项目代码始终在断网容器中执行。哈希用于验证和重放已锁定的文件，不能证明第三方包的代码可信。

locks/ 按目标平台、Python 版本和直接需求集合保存 pylock 格式的 TOML。相同请求复用已有锁，不自动刷新范围内的新版本。若需要重新解析，可用新的存储目录。wheels/ 按文件名复用下载，cache/ 按镜像和锁定文件信息复用环境。uv-cache/ 是 uv 自己的解析缓存。存储目录仅应由可信后端管理，当前没有跨主机并发协调、自动清退或自动修复损坏锁文件的机制。

### 轻量实验记录

以 Levenshtein 仓库 v0.27.1 的 README 为上下文，固定发布版本，要求模型写脚本，计算三组字符串的编辑距离并输出 JSON。模型调用上限每轮 8 步。加载的是发布版 wheel，没有编译仓库源码。第一轮算出预期值但超出步骤预算。调整提示与无效回复反馈后，在空缓存下第二轮完成，工具只收到一个直接需求，解析得到 Levenshtein 0.27.1 和 RapidFuzz 3.13.0。后续在两个空工作目录中分别复用已装环境和从锁文件及 wheel 重建，都得到 [3, 2, 0]。该实验检验工具调用、环境准备与数值结果，不代表论文复现成功率。

## L3 独立算法验收

在支持受管环境的 ReAct 服务上，向 POST /api/v1/react/reproduce 显式传入以下字段。省略 experiment_protocol 时沿用原流程。将 Levenshtein v0.27.1 源码放入服务端 `workspaces/inputs/<账号 ID>/levenshtein-source/`，请求中填写该账号输入目录下的相对路径，管理员提供的环境应能准备对应 Python 包及依赖。

```json
{
  "paper_title": "Levenshtein",
  "objective": "Verify unit-cost Levenshtein edit distance on pairs of strings",
  "workspace_path": "levenshtein-source",
  "experiment_protocol": "levenshtein-distance-v1",
  "sandbox_mode": "docker",
  "network_mode": "none",
  "cpu_limit": 0.5,
  "memory_limit_mb": 256,
  "command_timeout_seconds": 15,
  "max_steps": 8
}
```

请使用可写的独立仓库副本。执行 Agent 可以在任务目录中创建或修改文件。协议自行指定验收命令及输出格式，与 acceptance_command、expected_artifacts 和外部校验回调互斥。

1. 规划阶段额外调用一次模型，输入目标和 README.md 前 8000 字符，要求返回支持目标的行号及公开样例。服务端按行取原文并校验，保存来源文件摘要。仅支持当前已审核的编辑距离协议。引用缺失或目标不适用时终止，不降级为普通验证。
2. 后端在执行前生成随机种子并固定 32 组输入的摘要。6 组边界用例和 26 组随机输入用于独立重跑。执行 Agent 获得公开样例、标准输入输出格式和包版本要求，不能提交评分程序或阈值。
3. run_acceptance 在调试目录运行公开样例，仅提供执行证据。finish 时重新检查依赖锁和环境指纹，在新目录中准备 reproduce.py 的副本及输入文件，再以只读方式挂载。容器关闭网络，沿用任务资源上限，重跑超时最多 30 秒。只允许一个最大 64 KiB 的普通脚本。其他调试文件不会被复制。
4. 宿主端使用独立动态规划算法计算参考值。标准输出须为长度 32 的整数 JSON 数组，全部相等才通过。working_memory_snapshot.experiment 保存证据，含源码引用、输入摘要、脚本摘要、环境及 wheel 锁、评分和失败原因。重跑结束后才记录种子。任务的最终结论还须查看 verification.objective_verified。
5. 结果仅针对被测输入上的算法行为。包已安装并不能证明程序一定调用了指定实现。该协议不验收编译来源、论文指标或统计结论，paper_reproduced 固定为 false。

### 离线对照

使用已导出的 l3-live.json、l3-submission.py 和对应本地缓存，可在 V2 目录运行以下命令。脚本禁用重新解析及网络下载，核对脚本和输入的 SHA-256，在同一批输入上比较真实提交和五种反例。脚本不会调用模型。

```bash
.venv/bin/python scripts/check_independent_replay.py workspaces/offline workspaces/offline/lev-second-env
```
