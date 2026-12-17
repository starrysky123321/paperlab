# 科研论文推荐与自动化复现 Agent

读到一篇论文，想跑一下里面的例子，往往先要弄清两件事。哪个仓库是作者维护的？代码跑完以后，该拿什么和论文对照？

这个项目把找论文、核对仓库、运行实验和检查结果放在同一个工作台里。你可以从 arXiv 和 OpenAlex 搜索论文，也可以从每天的推荐里挑一篇。选定论文后，先看仓库推荐的依据，再决定让 Agent 跑哪个实验。

## 跑一个小例子

NetworkX 论文里有一个由 6 个节点组成的路径图。第一次运行时，脚本已经算出了正确的数值，但 Agent 接着尝试运行整个仓库的测试。离线环境缺少 pytest，最后耗尽了步骤预算。

第二次把验收范围限定到这张图，用一个 unittest 对照原文里的 5 项指标。工作台显示“指定检查通过”，同时保留“目标未验证”。这次检查由调用方提供，Agent 能读到测试文件，因此它和服务端独立盲测的结果分开展示。

![NetworkX 示例的命令、计算结果和验收状态](eval/networkx_pilot/result.png)

这个例子手动选用了兼容 Python 3.11 的 NetworkX 3.4.2，只覆盖论文中的一个数值示例。[查看两次运行记录和复跑方法](eval/networkx_pilot/README.md)。复跑数值无需调用模型。

## 本地启动

需要 Python 3.12 或 3.13、uv、Docker 和 Docker Compose。在新克隆的目录中执行以下命令。

```bash
git clone https://github.com/starrysky123321/module-agent-v2.git
cd module-agent-v2
cp -n .env.example .env
uv sync --frozen
docker compose up -d --wait postgres redis rabbitmq
uv run alembic upgrade head
```

先用规则模式浏览工作台，无需配置模型密钥。在同一个终端启动 API。

```bash
export LITERATURE_QUERY_PLANNER=rule LITERATURE_RELEVANCE_SCORER=rule
export LITERATURE_METHOD_EXTRACTOR=off SUPERVISOR_POLICY=rule
export CODE_REPOSITORY_STRATEGY=rules
uv run uvicorn module_agent.main:app --host 127.0.0.1 --port 8000
```

打开 [工作台](http://127.0.0.1:8000/) 注册账号，填写研究方向。检索论文需要访问外部数据源。定时日报和消息队列任务需要另外启动 [Compose](compose.yaml) 中对应的 worker。

要启用模型选仓与 ReAct 执行，在本地 `.env` 中填写 Qwen 配置，在新终端按需启动 API。执行实验还需要宿主机 Docker 和[受控依赖环境](docs/react-environments.md)。已有数据库升级前请先阅读[账号归属与迁移说明](docs/evidence/account-replay.md)。

## 从哪里看代码

| 问题 | 实现和验证 |
| --- | --- |
| 点赞一篇论文后，明天的排序会变化吗？ | [日报排序](src/module_agent/digest/) 和 [用户记忆](src/module_agent/memory/) 记录搜索、点赞和选文反馈。[双账号实验](eval/memory_quality/digest-ranking.md) 用相同候选对比两个人的排序。 |
| 同名仓库很多，怎么选？ | [仓库识别](docs/repository-agent.md) 核对论文链接、作者和 README，证据不足时放弃推荐。[固定候选对照](docs/evidence/demo-cases.md) 单独评估规则评分器。 |
| Agent 改完代码后如何验证？ | [ReAct 执行循环](src/module_agent/react/) 记录工具调用、环境和输出。修改代码后需要重新验收。[独立复跑记录](docs/evidence/account-replay.md) 展示了服务端如何检查提交结果。 |
| 消息重复或任务中断怎么办？ | [异步工作流](src/module_agent/workflow/) 通过 PostgreSQL 持久化状态，使用 RabbitMQ 分发任务。[故障恢复测试](docs/evidence/workflow-recovery.md) 覆盖重复投递和恢复。 |

## 开发与测试

在完成本地配置后运行以下检查。需要额外数据库或离线依赖的集成测试见[测试说明](docs/evidence/account-replay.md)。

```bash
node --test tests/workbench/core.test.mjs
uv run ruff check src tests
uv run basedpyright src --level error
uv run pytest -q --cov=module_agent --cov-fail-under=80
```

也可以用 `uv run python -m module_agent.cli.run_mcp_server` 单独启动 [stdio MCP 服务](src/module_agent/mcp/)。

[许可证](LICENSE)
