# 典型复现与验证案例（成功路径与受控失败拦截）

以下案例全部基于仓库内冻结数据集、真实隔离 Docker 沙箱及实测记录整理，所有示例不含敏感凭据或真实线上用户数据。

## 1. 成功案例

### 1.1 官方仓库多源证据归因（`DropEdge` 与 `SPIRAL` vs 高 Star 第三方/基准）
- **输入**：`eval/repository-matches.json` 中 `spiral-vs-benchmark`（`Smendowski/SPIRAL` 官方 vs 高 Star 基准库 `TheDatumOrg/TSB-AD`）及 `gat-vs-unofficial-port`（`PetarV-/GAT` 官方 vs `pyGAT`）。
- **行为**：Top-Star 基线在 16 篇中仅命中 `4/16 (25.0%)`；`RepositoryScoringService` 通过 `implementation_url` + 论文标题/作者交叉核验，在 16 篇回归集达成 **16/16 (100%)**、在 28 组压力集与 12 组独立合成终验集均达成 **28/28 (100%)** 与 **12/12 (100%)**。
- **复跑**：`.venv/bin/python eval/repo_quality/run_repo_eval.py --phase post_fix`

### 1.2 真实 GPU 论文代码修复与两轮确定性复跑（`reviewed-m5-v1` MNIST M5）
- **问题**：原始 `datasets.py` 存在 NumPy 兼容性问题（`ys.astype(np.int)` 触发 `AttributeError`），且 `train.py` 在无 CUDA 时静默 `exit(0)`。
- **行为**：应用最小已审阅补丁 `np.int64` 后，在断网只读容器（`--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges`）与 RTX 5060 GPU 上独立执行两次 2-epoch 训练与独立评估容器，均取得 **98.84% (9884/10000)** 测试集准确率并生成一致的模型摘要 `d34209d5ab891f...`。
- **复跑**：`.venv/bin/python eval/real_pilot/run_gpu.py`

### 1.3 长程与短程记忆隔离召回（`MemoryService`）
- **行为**：在包含 `verified=True` 与 `verified=False` 投毒经验、中英文混合与不相关领域干扰的 19 条查询中，`recall_verified_episodes` 取得 **Hit@1 = 13/13, Recall@5 = 1.0, MRR@5 = 1.0, neg_false = 0/6**；`WorkingMemory` 7 组预算压力测试 **0/7** 超字符与 Token 上限。
- **复跑**：`.venv/bin/python eval/memory_quality/run_long_term_eval.py --phase post_fix --output workspaces/eval/memory/post_fix_long_term.json`

## 2. 失败与拦截案例（防伪通过 / 防投毒 / 诚实拒答）

### 2.1 篡改冻结测试与沙箱命令逃逸拦截（`eval/react_verification` `S04b` / `S16`）
- **故障/投毒手法**：Agent 向工作区写入 `conftest.py` 强行改写 `session.exitstatus = 0`（`S16_conftest_tampering`），或在命令中拼接 `pytest || true`（`S04b`）、修改完代码后不再重新验收直接 `finish`（`S05`/`S06`）。
- **行为**：在[本地验收评测](../../eval/react_verification/README.md)中，16 个反例全部拦截，4 个正例通过预置检查。20 个场景均未写入已验证修复记忆。独立容器对隐藏输入的验收另见[编辑距离实验](account-replay.md)。
- **复跑**：`.venv/bin/python eval/react_verification/run_benchmark.py --phase post_fix --output workspaces/eval/react/post_fix_benchmark.json`

### 2.2 缺失外部权重与静默退出（`Phase 05.5` `R5` / `R6` / `S6`）
- **行为**：面对本地测试仅检查 `returncode == 0` 的静默失败（`R5` CPU `sys.exit(0)` 未输出 `metrics.json`、`S6` `weighted_avg` 写出 `NaN`）以及缺少真实外部权重文件的不可修复任务（`R6_missing_resource_weights`），独立只读外部预言机在隔离容器内可准确识别并拒绝 `false_pass`。
