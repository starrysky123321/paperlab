<div align="center">

# ModuleAgent

**科研论文推荐与自动化复现 Agent**

面向科研人员的个性化论文日报与端到端代码复现工作台 · 支持仓库归属核验、Docker 沙箱执行与防虚假通过分级验收

<p align="center">
  <a href="https://github.com/starrysky123321/module-agent-v2/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/starrysky123321/module-agent-v2/ci.yml?branch=master&style=flat-square&label=CI" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B%20%7C%20FastAPI-2563EB?style=flat-square" alt="Python" />
  <img src="https://img.shields.io/badge/Agent-ReAct%20%7C%20Qwen%20%7C%20MCP-0F766E?style=flat-square" alt="Agent" />
  <img src="https://img.shields.io/badge/Infra-Docker%20%7C%20PostgreSQL%20%7C%20RabbitMQ-334155?style=flat-square" alt="Infra" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="License: MIT" /></a>
</p>

[核心能力](#核心能力) · [模块组成](#模块组成) · [评测与验证](#评测与验证) · [快速开始](#快速开始) · [开发与测试](#开发与测试)

<br />

<img src="docs/evidence/workbench-home.png" alt="Module Agent 工作台主页：今日科研日报、论文检索与复现入口（示例账号与演示数据）" width="100%" />

</div>

<details>
<summary>查看工作台选文与复现追踪界面</summary>
<br />
<img src="docs/evidence/workbench-selection.png" alt="论文检索与人工选文界面" width="100%" />
<br />
<img src="docs/evidence/workbench-dropedge.png" alt="代码复现执行与过程追踪界面" width="100%" />
</details>

---

## 核心能力

| 能力维度 | 设计亮点 |
| --- | --- |
| **仓库归属识别** | Repository Agent 自主检索 GitHub 仓库，结合论文原文链接、作者主页与 README 交叉验证仓库归属，证据不足时主动放弃推荐。 |
| **Docker 沙箱执行** | 基于 ReAct 驱动 Agent 自主探索仓库、分析依赖、运行实验并根据日志迭代修复；通过 Docker 实现网络与资源隔离，支持依赖锁定与环境缓存复用。 |
| **分级结果验收** | 严格区分「命令执行成功」「仓库测试通过」与「实验目标达成」；通过只读挂载、代码指纹校验与独立容器盲测防止 Agent 篡改测试造成的虚假通过。 |
| **长短期记忆** | 基于 Token 预算与滑动窗口压缩工具调用历史；结合搜索、点赞、选文与实验反馈构建带时间衰减的长期兴趣画像，并按用户隔离沉淀已验证的报错修复经验。 |
| **可靠异步编排** | 基于 PostgreSQL 持久化异步状态机支持跨会话恢复；通过 RabbitMQ + Outbox / Inbox 去重与执行轮次校验，保障消息可靠投递并防止旧结果覆盖。 |

---

## 模块组成

| 模块 | 路径 | 核心职责 |
| --- | --- | --- |
| **论文日报与记忆** | [`src/module_agent/digest/`](src/module_agent/digest/) · [`memory/`](src/module_agent/memory/) | arXiv / OpenAlex 论文抓取、个性化排序、时间衰减画像与修复经验召回 |
| **ReAct 沙箱执行** | [`src/module_agent/react/`](src/module_agent/react/) | 工具调用循环、预算控制、Docker 受控环境运行与分级盲测验收 |
| **异步任务编排** | [`src/module_agent/workflow/`](src/module_agent/workflow/) | 论文检索、人工选文与代码验证状态机、RabbitMQ 分发与幂等恢复 |
| **MCP 工具服务** | [`src/module_agent/mcp/`](src/module_agent/mcp/) | 独立可启动的 stdio MCP Server，暴露论文检索与复现工具能力 |

---

## 评测与验证

| 验证维度 | 实验场景 | 核心结果 | 详细记录 |
| --- | --- | --- | --- |
| **仓库归属识别** | 16 组固定候选对照测试 | 正确判断数由默认策略 **4 组 → 16 组**，证据不足时拒绝误推 | [demo-cases.md](docs/evidence/demo-cases.md) |
| **防虚假通过验收** | 20 个离线验收场景 | **16/16** 反例被拦截，**4/4** 正例通过，未写入未经验证的修复记忆 | [验收评测](eval/react_verification/README.md) |
| **论文数值复现** | NetworkX 6 节点路径图示例 | 5 项核心实验指标均与论文原文一致（支持无模型独立复跑） | [networkx_pilot](eval/networkx_pilot/README.md) |
| **个性化记忆排序** | 双账号相同候选对比实验 | 验证搜索、点赞、选文反馈驱动的排序分化与时间衰减效果 | [digest-ranking.md](eval/memory_quality/digest-ranking.md) |
| **异步故障恢复** | 重复投递与任务中断测试 | 验证 Outbox / Inbox 去重、轮次校验与跨会话状态恢复 | [workflow-recovery.md](docs/evidence/workflow-recovery.md) |

---

## 快速开始

### 环境要求

- Python 3.12 或 3.13、`uv`
- Docker & Docker Compose

### 启动基础服务与工作台

```bash
git clone https://github.com/starrysky123321/module-agent-v2.git
cd module-agent-v2
cp -n .env.example .env
uv sync --frozen
docker compose up -d --wait postgres redis rabbitmq
uv run alembic upgrade head
```

先用规则模式启动 API 浏览工作台（无需配置外部模型密钥）：

```bash
export LITERATURE_QUERY_PLANNER=rule LITERATURE_RELEVANCE_SCORER=rule
export LITERATURE_METHOD_EXTRACTOR=off SUPERVISOR_POLICY=rule
export CODE_REPOSITORY_STRATEGY=rules
uv run uvicorn module_agent.main:app --host 127.0.0.1 --port 8000
```

打开 [http://127.0.0.1:8000/](http://127.0.0.1:8000/) 注册账号并填写研究方向即可体验。定时日报与消息队列任务可按需启动 [`compose.yaml`](compose.yaml) 中对应的 worker。

> 启用模型选仓与 ReAct 自动化复现，只需在 `.env` 中填入 Qwen 配置并准备宿主机 Docker 及[受控依赖环境](docs/react-environments.md)。已有数据库升级前请参阅[账号归属与迁移说明](docs/evidence/account-replay.md)。

<details>
<summary>示例说明：NetworkX 论文路径图复现（无需模型密钥即可复跑）</summary>

- 示例覆盖 NetworkX 论文中 6 节点路径图的 5 项数值指标，手动选用兼容 Python 3.11 的 `NetworkX 3.4.2`。
- 工作台会明确区分调用方提供的检查（「指定检查通过 / 目标未验证」）与服务端独立容器盲测结果，避免 Agent 读到测试文件导致虚假通过。
- 完整两次运行记录与离线复跑命令见 [`eval/networkx_pilot/README.md`](eval/networkx_pilot/README.md)。

</details>

---

## 开发与测试

```bash
# 前端工作台单测
node --test tests/workbench/core.test.mjs

# 代码规范、静态类型检查与覆盖率测试（≥ 80%）
uv run ruff check src tests
uv run basedpyright src --level error
uv run pytest -q --cov=module_agent --cov-fail-under=80

# 单独启动 stdio MCP 服务
uv run python -m module_agent.cli.run_mcp_server
```

---

## License

基于 [MIT License](LICENSE) 开源。
