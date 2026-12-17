# 工作流状态与故障恢复

[PostgresWorkflowStateStore](../../src/module_agent/workflow/adapters/database/state_store.py) 按工作流 ID 读取持久化快照。写入方持有 PostgreSQL 会话级 advisory lock，同一工作流的并发更新按顺序执行。持锁连接使用独立的 `NullPool`，避免等待节点执行时占满业务连接池。

[恢复集成测试](../../tests/integration/test_postgres_workflow_resume.py) 覆盖重新建立数据库连接后的工作流恢复、跨引擎并发选文和过期完成事件。重复投递与任务中断的测试条件见[故障注入说明](../../eval/workflow_recovery/README.md)。

## 连接池超时复测记录

2026-11-07 的测试在隔离部署中复测了 20 并发启动超时。测试使用当时的工作流实现，以下延迟仅对应当次环境。当前快照存储的行为以集成测试为准。

| 场景 | 完成 / 调度 | 端到端 P95 |
| --- | ---: | ---: |
| 5 并发 | 10 / 10 | 3.76 秒 |
| 10 并发 | 20 / 20 | 5.42 秒 |
| 20 并发 | 20 / 20 | 9.30 秒 |
| PostgreSQL 恢复后，5 并发 | 5 / 5 | 3.56 秒 |

复测走真实 HTTP、RabbitMQ、PostgreSQL、Redis、代码产物登记和静态验证。每个任务处理 10 条合成论文记录、选择其中 2 篇，论文来源和仓库获取由测试适配器提供。P95 来自单机短批次，API 和 Worker 各配置 1 CPU、512 MiB，外部模型请求关闭。

四个批次共 55 个工作流，生成 110 份代码产物和 110 份静态验证报告。同一任务和 attempt 没有重复 Code Run，同一 Code Run 和论文没有重复产物。

## PostgreSQL 恢复

空闲时停止隔离 PostgreSQL 约 4 秒，API readiness 返回 503。数据库重新启动后，API 和 Worker 保持原进程，readiness 约在探测开始后 6.85 秒恢复 200，随后 5 个新工作流全部完成。
