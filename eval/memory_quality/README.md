# Memory Quality Offline Evaluation (`eval/memory_quality`)

## 目标与定位
针对长短期记忆模块的离线可复跑对照实验：
1. **短期记忆 (`run_short_term_eval.py`)**：在相同输入轨迹下对比 `full_history`（无压缩参考上界）、基线 `WorkingMemory` 与修复后 `WorkingMemory`，覆盖多轮、长日志、中英混合、超长单步、重复固定事实、极小预算与检查点恢复 7 类场景。
2. **长期记忆 (`run_long_term_eval.py`)**：在 `embedder=None`（与当前生产默认一致）条件下，同时评估通用接口 `MemoryService.recall_episodes` 与 Agent 工具路径 `RecallMemoryTool`，覆盖相似错误、中英混合/纯中文查询、近似干扰项、未验证候选挤占 top-k、无关问题、空/标点查询，并附带向量异常/缺失/抛错降级探测。

## 口径说明（严禁混淆）
- **短期 token 口径**：离线无真实模型 tokenizer，采用显式启发式估算 `ceil(ascii_chars / 4) + non_ascii_chars`，**不是**真实 API tokenizer 实耗。
- **长期向量说明**：生产各入口（`memory/api/router.py`、`react/api/router.py`、`digest/factory.py`、`research_activity.py`）均以 `embedder=None` 实例化 `MemoryService`，向量能力当前仅作可选钩子存在；本评测中的 `vector_probes` 仅检验接线与异常降级韧性，不伪造语义向量效果。
- **通用接口 vs Agent 路径**：
  - `MemoryService.recall_episodes(..., verified_only=False)` 保留返回相关未验证条目的能力（但将相关已验证条目优先排前，避免挤占 top-k）。
  - `MemoryService.recall_verified_episodes` / `verified_only=True` 与 `RecallMemoryTool` 仅向 Agent 返回 `verified=True` 的经验。

## 指标定义与分母
- `Verified Hit@1`：分母为正例查询数（13），第 1 条已验证返回命中 `gold_keys` 的比例。
- `Verified Recall@5`：分母为正例查询数（13），前 5 条已验证返回对 `gold_keys` 覆盖率的均值。
- `Verified MRR@5`：分母为正例查询数（13），首个命中 `gold_keys` 的已验证条目排名的倒数均值（未命中记 0）。
- `Unrelated/Empty False Recall`：分母为负例查询数（6，含无关与空/空白/标点查询），返回 >= 1 条结果的比例。

## 复跑命令
```bash
cd /usr/agent/module-agent-v2
.venv/bin/python eval/memory_quality/run_short_term_eval.py \
  --phase post_fix \
  --output /usr/agent/Antigravity-Memory-results/post_fix_short_term.json
.venv/bin/python eval/memory_quality/run_long_term_eval.py \
  --phase post_fix \
  --output /usr/agent/Antigravity-Memory-results/post_fix_long_term.json
```
