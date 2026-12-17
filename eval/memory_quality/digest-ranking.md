# 双账号日报排序实验

2026-12-17 使用临时 PostgreSQL 17、实际注册和 Bearer 鉴权、FastAPI 进程内 HTTP 请求、正式排序服务和数据库仓库。订阅均为 RAG，当前研究分别填 sparse retrieval 和 graph retrieval。固定候选源，不调用论文平台、模型或向量服务。六篇合成论文发布时间、摘要和质量特征相同，同分按 ID 排序。

| 编号 | 合成候选标题 |
|---|---|
| A | RAG with sparse retrieval |
| B | RAG with sparse retrieval for archives |
| C | RAG with dense embeddings |
| D | RAG with query rewriting |
| E | RAG with graph retrieval |
| F | RAG with graph retrieval for libraries |

## 观察结果

| 账号和操作 | 降序排名 |
|---|---|
| 稀疏检索，初始 | A B E F C D |
| 两次点赞 E，数据库只记录一次 | E F A B C D |
| 保留点赞，关闭行为个性化 | A B E F C D |
| 重新开启并清空点赞，两次选 E 复现 | E F A B C D |
| 保留选择记录，忽略 E，分别读取当日缓存和刷新 | F A B C D |
| 清空反馈后重新生成 | A B E F C D |
| 图检索账号，实验前后 | E F A B C D |

E 和 F 共享 graph retrieval 标签。直接反馈 E 可以影响未点击的 F。忽略 E 会隐藏该条目，先前的选择对同类主题仍有影响。点赞和选文需要刷新才能观察重排。跨账号写反馈、选择对方日报均返回 404。客户端直接提交 REPRODUCED 返回 422。选择论文只表达意图，未实测复现成功后的自动推荐变化。

回归用例先复现了两个问题。五次同主题点赞会让通用订阅词耗尽加分额度，修复后订阅词及其固定别名仅参与主题匹配。同一反馈中大小写不同的同义标签按归一化文本只计一次。缓存读取、列表、刷新现在统一匹配记录中的论文 ID 和 DOI，隐藏时同步更新 Markdown。

这些结果验证受控条件下的行为，不推断线上点击率或用户满意度。旧反馈只在当前读取的最近 500 条范围内生效。修复经验使用单独的全局存储，尚无账号归属。离线工具评测命中 13/13，6 个负例均未召回；这只衡量既有词法召回用例，不能证明实际任务成功率提高。见[原始排序与指标节选](digest-ranking.json)。

## 复跑

在 V2 根目录让 DATABASE_URL 指向独立空测试库。使用项目本地测试配置，执行以下命令。

```bash
.venv/bin/alembic upgrade head
RUN_DATABASE_INTEGRATION_TESTS=1 .venv/bin/python -m pytest -qs tests/integration/test_digest_ranking.py tests/integration/test_postgres_personalized_digest.py
.venv/bin/python -m pytest -q tests/digest
.venv/bin/python eval/memory_quality/run_long_term_eval.py --phase post_fix --output /tmp/digest-long-term.json
```

[双账号集成测试](../../tests/integration/test_digest_ranking.py) 使用随机注册名，结束时删除本轮账号、反馈和日报。离线经验评测包含主动模拟向量服务异常的降级用例。
