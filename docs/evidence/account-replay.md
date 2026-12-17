# 账号隔离与独立验收反馈

2026-12-17 在独立 PostgreSQL 17 上验证迁移 f61389e18c24 的升级、回退和再次升级。线上或原有调试实例未改动。部署此版本前应在目标库备份后执行 `.venv/bin/alembic upgrade head`。两个新增 owner_id 字段允许历史行为空。缺少可靠归属的旧数据保留，账号查询看不到。回退迁移会删除归属列，不能用于保留新数据的归属。

## 接口变化

- 使用登录后的账号令牌访问 ReAct 轨迹、执行、取消、清理及修复经验接口。账号由后端解析。手动添加的经验只作为未验证记录，Agent 工具只召回本账号的已验证经验。
- API 使用 Docker。HTTP 请求选择 local 返回 403。服务器预置输入目录为 `workspaces/inputs/<账号 ID>/<项目目录>`，工作台可填相对目录。已有外部工作目录不会自动迁入。清理只针对本账号 `workspaces/reproduction/<账号 ID>/` 下的受管任务，不清理 inputs。若有旧的单用户目录，需单独维护。
- 双账号测试通过真实注册、鉴权、ASGI 请求和数据库，规划器固定为中止任务。已检查同步和异步归属、跨账号访问、取消、清理、经验增删改查与召回。[测试代码](../../tests/integration/test_react_accounts.py)。这些检查不覆盖全系统安全审计。

## 推荐反馈实验

选择日报论文后，工作台可在指定验收范围中选择 Levenshtein 协议。需要受管离线环境、对应依赖、含编辑距离说明的 README.md。该协议只验证编辑距离算法。工作台通过模拟接口检查选文和协议提交，后端独立使用真实断网 Docker 和 PostgreSQL 测试。论文、脚本和规划步骤固定，不调用外部模型。执行和复跑使用 0.5 CPU、256 MiB，依赖来自本地缓存。

| 提交 | 盲测结果 | 任务状态 | 新增 OBJECTIVE_VERIFIED |
|---|---|---|---|
| 仅适配公开样例 | 0/32 | FAILED | 0 |
| 正确算法 | 32/32 | COMPLETED | 1 |
| 重复正确算法 | 32/32 | COMPLETED | 0 |

完成且通过独立协议的任务，才会尝试关联本账号近期保留的同 ID、同标题选文记录。关闭行为个性化、清空历史、无选文时跳过。每个账号、协议、论文只记一次。新增信号权重取 1.0，低于选文的 3.0，尚未通过用户数据调参。只传播选文已有标签，不将错误、日志或工作路径写入偏好。写入失败记录日志，已完成的轨迹保留，不做自动重试。

在 3 篇合成论文中，刷新后目标论文分数仍为 3.86（触及加分上限），相关论文从 3.42 升至 3.54，对照论文保持 3.06。三者排名未变。没有写 REPRODUCED。结果只证明这组输入下的反馈逻辑，不代表线上推荐效果或整篇论文复现成功。

## 复跑

指定独立测试库的 DATABASE_URL，并准备已有本地 python:3.11 镜像和两个可信的 CPython 3.11 Linux wheel（levenshtein 0.27.1、rapidfuzz 3.13.0）。在项目根目录执行以下命令。

```bash
.venv/bin/alembic upgrade head
export RUN_DATABASE_INTEGRATION_TESTS=1
export REPLAY_WHEELS="$(realpath workspaces/offline/lev-second-env/wheels)"
.venv/bin/python -m pytest -qs tests/integration/{test_react_accounts,test_verified_feedback,test_digest_ranking,test_postgres_personalized_digest}.py
```

[盲测与反馈集成测试](../../tests/integration/test_verified_feedback.py) 使用预设步骤，独立验收输入由服务端生成。未配置 REPLAY_WHEELS 时跳过此项。
