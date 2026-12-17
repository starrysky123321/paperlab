# Module Agent 评测基准

三个脚本分别评估固定候选评分规则、修复控制流与冻结测试、真实网络上的仓库发现。各节说明样本、指标和结果的适用范围。

---

## 一、固定候选规则回归（16 篇论文 / 15 个负候选）

```bash
uv run python scripts/evaluate_repository_matches.py
```

[`eval/repository-matches.json`](../../eval/repository-matches.json) 预先给出论文、候选仓库、证据和预期选择。脚本运行生产评分规则，也记录固定列表中 Star 最高的候选作为 Top-Star 基线。样例覆盖以下场景。

- 论文正文/摘要声明官方仓库（如 DropEdge、GCN、LoRA、FlashAttention、DDPM、DPO、ReAct）
- 高 Star 第三方移植版竞争官方仓库（如 `pyGAT` vs `PetarV-/GAT`、`pygcn` vs `tkipf/gcn`、`denoising-diffusion-pytorch` vs `hojonathanho/diffusion`、`vit-pytorch` vs `google-research/vision_transformer`）
- 论文引用的评测基准/框架仓库干扰（如 `TSB-AD`、`huggingface/peft`、`huggingface/trl`、`langchain`）
- 出版社页面通用导航链接（如 `PLOS/plos-thesaurus`）
- 固定候选中预期弃选的论文（如 Attention Is All You Need、GPT-4 Technical Report、RAG）

### 评测结果与 Bad Case 迭代记录

| 方案 | 正确选择数 / 总数 | 准确率 | 负候选误判为官方/作者数 | 说明 |
|---|---:|---:|---:|---|
| Top-Star 基线（在固定候选中按 Star 直选） | 4 / 16 | 25.0% | — | 频繁把高 Star 第三方移植版或框架仓误选为官方仓 |
| Module Agent（扩集初测，修复前） | 14 / 16 | 87.5% | 0 / 15 | 暴露 2 个真实 Bad Case：`reference implementation is hosted at` 与 `Model code and pre-trained checkpoints are open-sourced at` |
| **Module Agent（修复 `github_links.py` 后）** | **16 / 16** | **100.0%** | **0 / 15** | 补齐实现声明词法覆盖后全部命中，且零误判 |

这组结果只反映给定候选和证据时的选择与归属判断。在线候选召回使用第三节的独立数据集评估。

---

## 二、修复控制流与冻结测试回归

```bash
uv run python scripts/evaluate_repair_loop.py
```

脚本用 mock sandbox 返回设定的检查结果，用脚本化补丁驱动修复流程，并检查验收测试在修复前后保持冻结。表格对比关闭修复（`max_repair_rounds=0`）与最多三轮修复（`max_repair_rounds=3`）的固定场景结果。真实 LLM 生成、Docker 执行和 LLM+Docker pass@k 均超出本回归的测量范围。

| 指标 | 关闭修复 | 最多三轮修复 |
|---|---:|---:|
| 5 场景总体通过率 | 20.0% (1/5) | **60.0% (3/5)** |
| 可修复失败场景恢复率 | 0.0% (0/2) | **100.0% (2/2)**（分别在第 1、2 轮收敛） |
| 重复失败熔断 | 无 | **1/1 触发**（`duplicate_failure_signature`） |
| 模拟修复超时降级 | 无 | **1/1 触发**（`repair_error` + 写入 warning） |
| 危险补丁 AST 拦截（`subprocess`/`socket`/`eval`） | — | **3/3 拦截** |

---

## 三、在线仓库发现留出评测

```bash
uv run python scripts/evaluate_online_discovery.py --offline-validate
uv run python scripts/evaluate_online_discovery.py --limit 2
uv run python scripts/evaluate_online_discovery.py --k 5
```

[`eval/holdout-papers.json`](../../eval/holdout-papers.json) 收录与固定回归集不重叠的 20 篇论文，其中 16 篇标注作者或机构发布的核心方法仓库，4 篇标注为 `null`。标签只覆盖核心实现，模型论文附带的评测脚本和样例不计入。论文和仓库可按样本中的落地页与仓库全名复核。 [BERT 论文](https://arxiv.org/abs/1810.04805)、[BERT 实现](https://github.com/google-research/bert)、[Codex 论文](https://arxiv.org/abs/2107.03374)、[HumanEval 评测代码](https://github.com/openai/human-eval)

在线运行复用生产 `GitHubRepositorySearcher` 和 `RepositoryScoringService`，从 GitHub 实时查询仓库及 README，并使用所提供的论文落地页和 arXiv PDF。预期仓库仅用于比较结果。可通过 `GITHUB_TOKEN` 配置鉴权。每篇取达到生产置信度阈值的第一名作为推荐，默认阈值为 `0.7`。`--limit N` 按数据集顺序取前 N 篇用于试跑，`--offline-validate` 始终检查完整数据集且全程离线。

| 指标 | 计算口径 |
|---|---|
| Recall@K（默认 K=5） | 预期仓库进入评分排序前 K 的论文数 ÷ 有预期仓库的论文数。查询报错的正例计为未召回 |
| 推荐精确率 | 推荐仓库与标签一致的论文数 ÷ 有推荐的论文数。对 `null` 样本给出任何推荐都计为误推荐 |
| 弃选率 | 查询成功且没有候选达到阈值的论文数 ÷ 尝试评估的论文数。抛出的查询错误单独计数 |
| P95 延迟 | 按最近秩法计算的逐篇查询与评分耗时，包含报错请求，单位为毫秒 |

分母为零的比例在 JSON 中以 `null` 表示。输出同时记录逐篇结果、运行时间和阈值。GitHub 排序、仓库内容、限流和论文页面可达性会影响结果。适配器内部已降级的 PDF、落地页或 README 请求问题可在日志中查看。

两篇在线试跑中，BERT 的预期仓库进入前五但未达推荐阈值，GPT-3 样本也触发弃选。完整 20 篇在线指标尚未测量。

---
