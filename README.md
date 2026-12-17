# Module Agent

面向科研人员的多用户 AI 科研助手：集 **个性化科研日报**、**长短期记忆**、**官方代码证据归因**、**ReAct 自主复现（Docker 隔离沙箱）** 与 **零中间件 stdio MCP 服务** 于一体。

**技术栈**：Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2 · Alembic · PostgreSQL · Redis · RabbitMQ · Docker · Qwen · MCP

## 系统架构

```mermaid
flowchart LR
    U["用户浏览器<br/>/login · /"] --> AUTH["Auth & Onboarding<br/>scrypt + HS256 JWT"]
    AUTH --> UI["统一工作台<br/>今日科研日报 · 论文检索 · 复现工作台"]
    UI -->|"手动 / digest-worker 定时"| DIG["个性化科研日报<br/>arXiv + OpenAlex"]
    UI -->|"搜索 / 选文 / 忽略反馈"| MEM["长短期记忆<br/>Working · Profile · Episodic"]
    DIG <--> MEM
    UI -->|"自动克隆仓库 / 从零建工作区"| REACT["ReAct 自主复现引擎<br/>9 工具 · 取消任务 · 清理工作区"]
    REACT <--> MEM
    REACT --> DOCK["Docker 断网只读沙箱<br/>tests/ 只读防作弊 · 配额可调"]
    UI -.->|"异步编排 & MCP"| WF["PG Outbox/Inbox + RabbitMQ<br/>官方代码归因 · stdio MCP"]
```

## 核心特性

- **账号引导与长短期记忆**：`scrypt` + HS256 JWT 鉴权；`WorkingMemory`（滑动窗口 + Token 压缩 + 置顶事实）、`UserResearchProfile`（行为反馈幂等学习）与 `EpisodicMemory`（词法 + 向量混合召回复现经验）。
- **主动个性化科研日报**：聚合 arXiv / OpenAlex 论文并抽取 GitHub 链接；弹窗支持动态增删方向、配置每方向篇数、屏蔽词与“仅看带源码”，`digest-worker` 每日定时推送。
- **ReAct 自主复现与安全沙箱**：9 大工具（目录浏览、文件读写、代码搜索、编辑/新建、沙箱执行、受信任验收与记忆召回/置顶），有仓库自动浅克隆、无仓库自动生成 `PAPER_CONTEXT.md` 从零复现；`DockerSandboxRunner` 强制断网只读、`--cap-drop=ALL`、`tests/` 只读挂载防改断言，支持页面实时轮询、一键取消与清理工作区。
- **可靠编排与独立 MCP 服务**：纯 Python 异步状态机 + PostgreSQL Outbox/Inbox + RabbitMQ 仲裁队列；官方代码多源证据归因引擎同时复用为零中间件 `stdio` MCP Server。

## 实测指标

| 维度 | 场景 | 结果 |
| --- | --- | --- |
| **沙箱复现修复** | 22 题真实 Docker 沙箱评测 | 通过率 **18.2% → 90.9%**，环境故障 **0 无效调用** |
| **官方代码归因** | 16 正样本 + 15 高星第三方负样本 | 准确率 **100%**，**0 误归因**，在线 P95 **35.6s → 19.4s** |
| **状态机编排** | Mock 基准对比 LangGraph | **641.5 runs/s**（**14.95×** 提速），内存 **-76%** |
| **并发与恢复** | 真实 PG + RabbitMQ 故障恢复压测 + 14 故障注入 | 20 并发 **20/20 完成**（P95 **9.30s**）；故障恢复 **14/14 通过**、**0 重复副作用**（[记录](docs/evidence/workflow-recovery.md)） |
| **扩展归因压测** | 28 压力集 + 12 独立终验集 | Top-Star `1/28` / `0/12` → 评分器 **28/28** / **12/12**（[记录](docs/evidence/repository-matching.md)） |
| **长短期记忆** | 19 条长程召回 + 7 组预算压缩 | 长程 `Hit@1=13/13`、`Recall@5=1.0`、`neg_false=0/6`；短程 `7/7` 零超预算 |
| **真实验证沙箱** | ReAct 20 防作弊场景 + GPU M5 两轮复跑 | 拦截 **18/18** 伪通过与投毒；RTX 5060 GPU M5 2 epoch **98.84%**（SHA-256 一致） |

## 快速启动

依赖：Docker、Docker Compose、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/starrysky123321/module-agent-v2.git
cd module-agent-v2
cp .env.example .env
uv sync
docker compose up -d --build
```

- **研究工作台**：`http://127.0.0.1:8000/`（含登录与首次引导）
- **OpenAPI 文档**：`http://127.0.0.1:8000/docs`
- **独立 MCP Server**：`uv run python -m module_agent.cli.run_mcp_server`
- **手动触发日报**：`uv run python -m module_agent.cli.run_daily_digest <USER_ID>`

## 项目结构

```text
src/module_agent/
├── auth/          # 注册、登录、JWT 与首次引导
├── memory/        # 短期工作记忆、长期用户画像、情景经验记忆
├── digest/        # arXiv/OpenAlex 召回、个性化排序与定时日报
├── react/         # ReAct 9 工具循环、Docker 安全沙箱、轨迹与工作区管理
├── literature/    # 文献检索、去重、人工选文与 Outbox/RabbitMQ Worker
├── code/          # 官方代码多源证据归因、安全浅克隆与降级复现
├── validation/    # 静态检查、Docker 隔离验证与有界修复闭环
├── workflow/      # 纯 Python 持久化状态机（PG JSONB + Advisory Lock）
├── mcp/           # 零中间件 stdio MCP Server
└── api/           # FastAPI 路由与 Vue 3 风格统一工作台静态资源
```

## 验证与文档

```bash
uv run pytest -q
uv run ruff check src tests
```

- 验收与压测证据：[工作流恢复记录](docs/evidence/workflow-recovery.md) · [仓库归因记录](docs/evidence/repository-matching.md) · [评测基准](docs/evidence/eval-benchmark.md) · [典型成功/失败案例](docs/evidence/demo-cases.md)
