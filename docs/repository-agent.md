# V2 仓库检索

API 和 Worker 默认使用 `CODE_REPOSITORY_STRATEGY=agent`。进程启动时读取配置。使用 `rules` 可单独运行旧版规则对照。独立 MCP 工具 `verify_paper_repository` 仍使用自己的规则接口，不参与工作流 Agent 的选择。

## 谁负责判断

GitHub 工具返回原始搜索顺序，论文输入提供题名、作者、摘要和链接。程序尝试从 PDF 提取链接，并把论文页、仓库主页等可访问地址登记为页面 ID。模型可以继续搜索网页或 GitHub、读取页面、检查仓库或选择放弃。仓库检查一次返回元数据和 README 节选。模型没有完整 PDF 正文。

模型可以直接用 `get_repo_info` 或 `read_readme` 查询候选之外的公开 GitHub 仓库。参数只允许 `owner/repo`。GitHub 返回的身份必须一致。工具读取仓库说明、README 及可用的根目录文件名，不获取目录下的源码文件。模型猜出的名称本身不能作为证据。

工作流将选文时的 `code_requirements` 传给模型，未提供要求时默认寻找论文主要贡献的可执行实现。模型用 `submit_result` 提交仓库、简短理由、引文和 `assessment`。其中 `ownership` 表示归属，`implementation_type` 区分实现、配套材料、评测工具和 API 客户端，`supports_requested_reproduction` 表示仓库能否支持用户指定的任务。即使仓库与任务相符，仍需在后续阶段验证环境、权重和运行结果。

## 仓库推荐与复现状态

模型认定为官方或作者发布的原始实现可以独立推荐。模型用 `execution_blocker` 说明文档所列前置条件与任务约束之间的冲突。该判断不能证明用户机器上实际缺少某个文件。旧记录缺少此字段且明确不支持任务时，复现阶段沿用模型原有理由。

| 情况 | 工作台展示 | 后续处理 |
|---|---|---|
| 官方实现，任务可行且没有已知阻塞 | 推荐链接 | 继续原有获取、分析和验证流程 |
| 官方实现，但当前无法满足要求 | 推荐链接、复现受阻及原因 | 不自动拉取、生成、执行或修复 |
| 只有配套材料，不能满足本次任务 | 仅供参考的材料链接 | 不冒充可运行实现，不自动拉取 |
| 仓库归属未确认 | 人工核实提示 | 停止自动处理 |

受阻时，产物状态为 `reproduction_blocked`，说明写入 `reproduction_blocker`，验证报告将检查标为 `skipped`，结果为 `partial`。只有实际取得仓库、提交版本和工作路径才能进入 `repository_ready`。评测脚本分别输出 `recommended_repository` 和 `reproduction_blocker`。

工具层检查所选仓库是否实际查过、GitHub 返回的身份是否一致、引文能否在对应来源中找到，并要求引用所选仓库的检查记录。引文按合并空白后的连续原文核对。程序不会验证理由中的每个推论，第三方自述、镜像与同名项目仍可能误导模型。

Agent 路径不运行规则评分器或补查器，不按分数筛选或重排，不要求作者账号匹配、标题或 DOI 命中、特定域名或主页互链。共享数据模型中的历史数值字段不表示 Agent 置信度。以 `discovery_audit` 的决定、理由、实际来源和 `source_quote` 证据为准。

## 执行与预算

- 默认每篇最多 7 轮、总计 90 秒，每次模型调用最多输出 1536 tokens。前两项可通过 `CODE_REPOSITORY_AGENT_STEPS`、`CODE_REPOSITORY_AGENT_SECONDS` 调整。
- `CODE_REPOSITORY_WEB_SEARCH=false` 关闭 DuckDuckGo 和网页阅读。GitHub 查询及 PDF 链接提取仍然启用。
- `recommend` 表示已推荐仓库，后续自动复现单独决定。模型明确放弃时记录 `review`，超时或耗尽预算没有有效提交时记录 `incomplete`。后两者均停止自动获取和代码生成，不创建人工审批任务。单个 PDF 请求失败会保留诊断，不覆盖模型已提交的结果。
- 正常工作流继续使用原有执行隔离。需要只评估推荐时，使用下方脚本或在隔离副本中设置检索停点。

## 只评仓库检索

以下脚本不经过选文和队列，不拉取或执行仓库代码。第一条命令只验证题集。后两条需要联网，最后一条还会使用已配置的模型，可能计费。

```bash
.venv/bin/python scripts/evaluate_online_discovery.py --offline-validate
.venv/bin/python scripts/evaluate_online_discovery.py > rules.json
.venv/bin/python scripts/evaluate_online_discovery.py --agent > agent.json
```

默认题集为 `eval/holdout-papers.json`，可用 `--dataset` 指定同格式题集。可选的 `objective` 字段作为任务目标传给 Agent，`expected_repository` 仅用于判分。Agent 的 Recall@K 表示发现顺序前 K 个候选的覆盖情况。最终推荐单独计数。应分别报告错误推荐、主动放弃与未完成数。
