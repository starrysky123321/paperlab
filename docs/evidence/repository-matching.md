# 论文与代码仓库匹配

本页记录固定候选规则回归集（[`eval/repository-matches.json`](../../eval/repository-matches.json)）以及离线压力与独立验证集（[`eval/repo_quality/`](../../eval/repo_quality/)）的实际规模、口径与验证边界。所有离线评测均直接调用生产评分器 [`RepositoryScoringService`](../../src/module_agent/code/application/scoring.py)，默认推荐门槛为 `0.7`。

## 固定候选规则回归集（16 篇论文 / 27 个候选 / 15 个负候选）

早期版本仅包含 4 篇论文（6 个候选，3 个负候选），当前磁盘上的 [`eval/repository-matches.json`](../../eval/repository-matches.json) 实际包含 **16 篇互不重复的论文**与 **27 个候选仓库**：

- **有官方候选（12 篇）**：1 篇单候选（`dropedge`），11 篇双候选（如 `SPIRAL` vs `TSB-AD`、`PetarV-/GAT` vs `pyGAT`、`tkipf/gcn` vs `pygcn`、`williamleif/GraphSAGE`、`microsoft/LoRA`、`Dao-AILab/flash-attention`、`hojonathanho/diffusion`、`state-spaces/mamba`、`google-research/vision_transformer`、`eric-mitchell/direct-preference-optimization`、`ysymyth/ReAct`）。
- **应弃选（4 篇，全部为单候选）**：`publisher-navigation-link`（`PLOS/plos-thesaurus`）、`attention-no-official-link`、`closed-source-paper-with-survey-distractor`、`rag-lewis-vs-framework`。
- **负候选（15 个）**：9 个 `third_party`、6 个 `unrelated`。

### 口径与回归集局限说明

- **非独立泛化集**：该 16 组样本已用于规则回归迭代（例如 `github_links.py` 声明词法覆盖），不应宣称为未知论文上的独立准确率。
- **输入简化差异**：12 篇有官方候选的论文中，多数 `abstract` 为手工精简的单句代码声明；15 个负候选均未附带 `readme_text`（例如真实仓库常见的 BibTeX 引用、第三方移植声明或对比基准说明），且 4 篇弃选样本均为单候选。
- **Top-Star 基线口径**：[`scripts/evaluate_repository_matches.py`](../../scripts/evaluate_repository_matches.py) 的 `naive_top_star` 在非空候选中恒选 Star 最高者、无弃选机制，因此在 4 篇应弃选样本上必然全错，在 16 组上为 `4/16 (25.0%)`。
- **误归属口径**：对 `label != "official"` 的负候选，若评分器给出 `origin in {OFFICIAL, AUTHOR}` 则计为误归属。

```bash
.venv/bin/python scripts/evaluate_repository_matches.py
```

在当前实现下，该 16 组回归集结果为：正确选择 `12/12`、正确弃选 `4/4`（总体 `16/16`）、负候选误归属 `0/15`。

## 离线压力场景与独立验证集（`eval/repo_quality/`）

为补足原 16 组缺少负候选 README、缺少多候选弃选、缺少平分与冲突干扰的盲区，[`eval/repo_quality/`](../../eval/repo_quality/) 冻结了两套独立离线验证集（不消耗 `eval/holdout-papers.json`）：

- **`stress_cases.json`（28 组压力场景）**：涵盖高 Star 第三方移植、论文引用基准库、作者姓氏子串与首字母冲突、证据冲突、证据不足、有效官方链接、多候选无官方实现及候选顺序置换；严格区分 `local_real_traceable`（1）、`local_real_variant`（13）与 `synthetic`（14）。
- **`independent_cases.json`（12 组独立合成终验集）**：冻结后不参与规则调参，仅用于修改前后最终验证（全部标注 `synthetic`）。

| 数据集 | 方案 | 正确选择 / 正例 | 正确弃选 / 负例 | 错误选择 | 错误弃选 | 总体匹配 | 负候选误归属 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 16 组回归集 | Top-Star 基线 | 4 / 12 | 0 / 4 | 12 | 0 | 4 / 16 (25.0%) | — |
| 原 16 组回归集 | 原评分器 | 12 / 12 | 4 / 4 | 0 | 0 | 16 / 16 (100.0%) | 0 / 15 |
| 原 16 组回归集 | 最终评分器 | 12 / 12 | 4 / 4 | 0 | 0 | 16 / 16 (100.0%) | 0 / 15 |
| 28 组压力集 | Top-Star 基线 | 1 / 11 | 0 / 17 | 27 | 0 | 1 / 28 (3.57%) | — |
| 28 组压力集 | 原评分器 | 3 / 11 | 3 / 17 | 22 | 0 | 6 / 28 (21.43%) | 6 / 37 |
| 28 组压力集 | 最终评分器 | 11 / 11 | 17 / 17 | 0 | 0 | 28 / 28 (100.0%) | 1 / 37 |
| 12 组独立终验集 | Top-Star 基线 | 0 / 5 | 0 / 7 | 12 | 0 | 0 / 12 (0.0%) | — |
| 12 组独立终验集 | 原评分器 | 3 / 5 | 0 / 7 | 9 | 0 | 3 / 12 (25.0%) | 4 / 16 |
| 12 组独立终验集 | 最终评分器 | 5 / 5 | 7 / 7 | 0 | 0 | 12 / 12 (100.0%) | 1 / 16 |

残余误归属说明：28 组中的 `stress-conf-04` 与 12 组中的 `ind-11` 均为同一作者名下后续论文仓库（引用了前作标题但 DOI 为不同后续论文），最终评分器已按阈值 `0.50 < 0.70` **正确弃选**，仅在 `origin` 字段保留了 `AUTHOR`（作者账号属性）。离线结果只覆盖固定输入上的评分与排序行为，在线 GitHub 检索召回与真实未知论文准确率需另行联网验证。

```bash
.venv/bin/python eval/repo_quality/run_repo_eval.py --phase post_fix
```
