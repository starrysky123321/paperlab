"""Offline reproducible benchmark for Long-Term Episodic Memory recall.

Evaluates:
1. Relevant verified recall (English, stacktrace, CJK-English mixed, category-assisted)
2. Near-miss distractors (same error_category or overlapping generic/title terms)
3. Unverified candidate crowding out top-k
4. Unrelated queries and empty/punctuation queries
5. Missing / malformed / throwing embedder graceful fallback (wiring/resilience only)

Compares both:
- Generic MemoryService.recall_episodes(query, ..., limit=5)
- Agent RecallMemoryTool path (verified-only recall, limit=5)
"""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.tools import RecallMemoryTool


@dataclass
class EpisodeSeed:
    key: str
    paper_title: str
    error_signature: str
    error_category: str
    root_cause: str
    fix_strategy: str
    verified: bool
    tags: list[str]


@dataclass
class QueryCase:
    query_id: str
    kind: str  # 'positive' | 'unrelated' | 'empty'
    description: str
    query: str
    error_category: str | None
    gold_keys: list[str]
    limit: int = 5


EPISODES: list[EpisodeSeed] = [
    # --- Verified gold episodes ---
    EpisodeSeed(
        key="E_YAML",
        paper_title="Graph Neural Pretraining",
        error_signature="ModuleNotFoundError: No module named 'yaml'",
        error_category="dependency",
        root_cause="Missing PyYAML package in pyproject.toml dependencies",
        fix_strategy="Add pyyaml to project dependencies and reinstall",
        verified=True,
        tags=["python", "yaml", "pyyaml", "import"],
    ),
    EpisodeSeed(
        key="E_CUDA_OOM",
        paper_title="Sparse Transformer Scaling",
        error_signature="RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        error_category="gpu",
        root_cause="Batch size too large for single 16GB GPU memory",
        fix_strategy="Reduce batch_size from 64 to 16 and enable gradient accumulation",
        verified=True,
        tags=["cuda", "oom", "gpu", "memory", "显存"],
    ),
    EpisodeSeed(
        key="E_DEVICE_CJK",
        paper_title="中文多模态对比学习",
        error_signature="RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu",
        error_category="runtime",
        root_cause="输入张量未迁移至模型所在设备导致显存计算设备不一致",
        fix_strategy="在 forward 前统一调用 tensor.to(model.device)",
        verified=True,
        tags=["device", "cuda", "张量", "设备不一致"],
    ),
    EpisodeSeed(
        key="E_TORCH_API",
        paper_title="Diffusion Policy Control",
        error_signature="AttributeError: module 'torch' has no attribute 'sparse_coo_tensor_legacy'",
        error_category="api_compatibility",
        root_cause="Deprecated PyTorch API removed in torch 2.x",
        fix_strategy="Replace sparse_coo_tensor_legacy with torch.sparse_coo_tensor",
        verified=True,
        tags=["torch", "pytorch", "attributeerror"],
    ),
    EpisodeSeed(
        key="E_DNS_NET",
        paper_title="Automated Literature Harvester",
        error_signature="httpx.ConnectError: [Errno -3] Temporary failure in name resolution",
        error_category="network",
        root_cause="Sandbox network isolation disabled external DNS lookup",
        fix_strategy="Use local cached dataset fixture instead of live HTTP download",
        verified=True,
        tags=["dns", "network", "httpx", "offline"],
    ),
    EpisodeSeed(
        key="E_ENCODING_CJK",
        paper_title="中文科技文献解析",
        error_signature="UnicodeDecodeError: 'ascii' codec can't decode byte 0xe4 in position 12",
        error_category="encoding",
        root_cause="文件读取未显式指定 utf-8 编码导致中文字符解码失败",
        fix_strategy="在 Path.read_text 与 open 调用中显式指定 encoding='utf-8'",
        verified=True,
        tags=["utf-8", "unicode", "中文编码"],
    ),
    EpisodeSeed(
        key="E_NUMPY_SHAPE",
        paper_title="Spectral Clustering Fast",
        error_signature="ValueError: shapes (128,64) and (32,128) not aligned",
        error_category="shape_mismatch",
        root_cause="Weight matrix was not transposed before matrix multiplication",
        fix_strategy="Transpose second operand with weight.T before matmul",
        verified=True,
        tags=["numpy", "shape", "matmul", "transpose"],
    ),
    EpisodeSeed(
        key="E_ASSERT_ZERO",
        paper_title="Minimal Arithmetic Check",
        error_signature="AssertionError: expected value() == 1 but got 0",
        error_category="assertion",
        root_cause="Default placeholder return 0 was left unimplemented",
        fix_strategy="Implement value() to return 1",
        verified=True,
        tags=["assertion", "pytest"],
    ),
    # --- Near-miss verified distractors (share category or title/generic words) ---
    EpisodeSeed(
        key="D_SCIPY_TITLE_YAML",
        paper_title="YAML Config Parser Benchmark",
        error_signature="ModuleNotFoundError: No module named 'scipy'",
        error_category="dependency",
        root_cause="Missing scipy dependency in environment",
        fix_strategy="Install scipy package",
        verified=True,
        tags=["scipy", "dependency"],
    ),
    EpisodeSeed(
        key="D_CUDA_DRIVER",
        paper_title="GPU Kernel Bench",
        error_signature="RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
        error_category="gpu",
        root_cause="Host NVIDIA driver older than container CUDA toolkit",
        fix_strategy="Select compatible CUDA base image or upgrade driver",
        verified=True,
        tags=["cuda", "driver", "gpu"],
    ),
    EpisodeSeed(
        key="D_RUNTIME_TIMEOUT",
        paper_title="Reinforcement Learning Simulator",
        error_signature="TimeoutError: evaluation worker exceeded 60s timeout",
        error_category="runtime",
        root_cause="Infinite loop in rollout step termination check",
        fix_strategy="Fix done flag condition in environment step",
        verified=True,
        tags=["timeout", "runtime"],
    ),
    # --- Unverified candidates designed to crowd out top-k on lexical overlap ---
    EpisodeSeed(
        key="U_YAML_BAD_1",
        paper_title="No module named yaml reproduction",
        error_signature="ModuleNotFoundError: No module named 'yaml'",
        error_category="dependency",
        root_cause="Guessed yaml dependency missing",
        fix_strategy="Unverified attempt: pip install ruamel.yaml",
        verified=False,
        tags=["python", "yaml", "modulenotfounderror", "pyyaml"],
    ),
    EpisodeSeed(
        key="U_YAML_BAD_2",
        paper_title="ModuleNotFoundError yaml import debug",
        error_signature="ModuleNotFoundError: No module named 'yaml' in config loader",
        error_category="dependency",
        root_cause="Tried mocking yaml module",
        fix_strategy="Unverified workaround: stub yaml import",
        verified=False,
        tags=["yaml", "import", "modulenotfounderror"],
    ),
    EpisodeSeed(
        key="U_YAML_BAD_3",
        paper_title="YAML loader error attempt 3",
        error_signature="ModuleNotFoundError: No module named 'yaml' error",
        error_category="dependency",
        root_cause="Untested patch to setup.cfg",
        fix_strategy="Unverified edit",
        verified=False,
        tags=["yaml", "dependency"],
    ),
    EpisodeSeed(
        key="U_YAML_BAD_4",
        paper_title="YAML parser missing module attempt 4",
        error_signature="No module named 'yaml' ModuleNotFoundError",
        error_category="dependency",
        root_cause="Untested edit 4",
        fix_strategy="Unverified edit 4",
        verified=False,
        tags=["yaml", "pyyaml"],
    ),
    EpisodeSeed(
        key="U_YAML_BAD_5",
        paper_title="PyYAML dependency attempt 5",
        error_signature="ModuleNotFoundError: No module named 'yaml'",
        error_category="dependency",
        root_cause="Untested edit 5",
        fix_strategy="Unverified edit 5",
        verified=False,
        tags=["yaml", "python"],
    ),
    EpisodeSeed(
        key="U_CUDA_BAD_1",
        paper_title="CUDA out of memory unverified trial",
        error_signature="RuntimeError: CUDA out of memory Tried to allocate 2.00 GiB",
        error_category="gpu",
        root_cause="Unverified guess about fp16",
        fix_strategy="Switch to fp16 without re-running tests",
        verified=False,
        tags=["cuda", "oom", "gpu", "memory"],
    ),
    EpisodeSeed(
        key="U_CUDA_BAD_2",
        paper_title="CUDA OOM unverified trial 2",
        error_signature="CUDA out of memory during training allocation",
        error_category="gpu",
        root_cause="Unverified guess 2",
        fix_strategy="Clear cache without testing",
        verified=False,
        tags=["cuda", "oom", "gpu"],
    ),
]


QUERIES: list[QueryCase] = [
    QueryCase(
        query_id="LQ01_yaml_crowded_by_unverified",
        kind="positive",
        description="精确依赖报错，库中有5条高重合未验证噪声干扰 E_YAML",
        query="ModuleNotFoundError: No module named 'yaml'",
        error_category="dependency",
        gold_keys=["E_YAML"],
    ),
    QueryCase(
        query_id="LQ02_yaml_short_traceback",
        kind="positive",
        description="带长堆栈噪声的 yaml 缺失报错",
        query="Traceback (most recent call last): File main.py line 3 in <module> import yaml ModuleNotFoundError: No module named 'yaml'",
        error_category=None,
        gold_keys=["E_YAML"],
    ),
    QueryCase(
        query_id="LQ03_cuda_oom_exact",
        kind="positive",
        description="CUDA OOM 报错（含同类别驱动干扰项和未验证干扰项）",
        query="RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        error_category="gpu",
        gold_keys=["E_CUDA_OOM"],
    ),
    QueryCase(
        query_id="LQ04_cuda_oom_cjk",
        kind="positive",
        description="中英混合 CUDA 显存不足查询",
        query="训练报错 CUDA 显存 oom memory 不足",
        error_category="gpu",
        gold_keys=["E_CUDA_OOM"],
    ),
    QueryCase(
        query_id="LQ05_device_mismatch_cjk",
        kind="positive",
        description="纯中文描述张量设备不一致问题",
        query="张量设备不一致导致报错 cuda cpu",
        error_category="runtime",
        gold_keys=["E_DEVICE_CJK"],
    ),
    QueryCase(
        query_id="LQ06_encoding_cjk",
        kind="positive",
        description="纯中文描述 utf-8 编码解码失败",
        query="中文字符读取解码失败 ascii codec utf-8",
        error_category="encoding",
        gold_keys=["E_ENCODING_CJK"],
    ),
    QueryCase(
        query_id="LQ07_torch_api_deprecated",
        kind="positive",
        description="PyTorch 废弃接口报错",
        query="AttributeError: module 'torch' has no attribute 'sparse_coo_tensor_legacy'",
        error_category="api_compatibility",
        gold_keys=["E_TORCH_API"],
    ),
    QueryCase(
        query_id="LQ08_dns_resolution",
        kind="positive",
        description="沙箱离线 DNS 解析失败",
        query="Temporary failure in name resolution ConnectError",
        error_category="network",
        gold_keys=["E_DNS_NET"],
    ),
    QueryCase(
        query_id="LQ09_numpy_shape_mismatch",
        kind="positive",
        description="矩阵乘法维度不对齐",
        query="ValueError: shapes (128,64) and (32,128) not aligned matmul",
        error_category="shape_mismatch",
        gold_keys=["E_NUMPY_SHAPE"],
    ),
    QueryCase(
        query_id="LQ10_assertion_error",
        kind="positive",
        description="断言值错误",
        query="AssertionError expected value() == 1 got 0",
        error_category="assertion",
        gold_keys=["E_ASSERT_ZERO"],
    ),
    QueryCase(
        query_id="LQ11_pure_cjk_device",
        kind="positive",
        description="纯中文无英文词查询设备不一致错误（检验中文分词）",
        query="张量设备不一致",
        error_category=None,
        gold_keys=["E_DEVICE_CJK"],
    ),
    QueryCase(
        query_id="LQ12_pure_cjk_encoding",
        kind="positive",
        description="纯中文无英文词查询编码失败错误（检验中文分词）",
        query="中文字符解码失败",
        error_category=None,
        gold_keys=["E_ENCODING_CJK"],
    ),
    QueryCase(
        query_id="LQ13_spaced_cjk_device",
        kind="positive",
        description="空格分隔的纯中文短词查询（检验连续中文长句被 \\w+ 粘连导致的漏召）",
        query="模型 设备 迁移 报错",
        error_category=None,
        gold_keys=["E_DEVICE_CJK"],
    ),
    # --- Negative / Unrelated / Empty queries ---
    QueryCase(
        query_id="LQ14_unrelated_astrophysics",
        kind="unrelated",
        description="完全无关领域查询（无任何共享技术词）",
        query="astrophysics telescope mirror calibration aberration",
        error_category=None,
        gold_keys=[],
    ),
    QueryCase(
        query_id="LQ15_unrelated_with_category_trap",
        kind="unrelated",
        description="完全无关文本但附带已存在的 error_category='gpu'（防仅凭类别误召）",
        query="postgresql vacuum autovacuum transaction wraparound",
        error_category="gpu",
        gold_keys=[],
    ),
    QueryCase(
        query_id="LQ16_unrelated_generic_word_trap",
        kind="unrelated",
        description="仅包含泛化停用词/通用词的无关问题",
        query="the module in error failed for object",
        error_category=None,
        gold_keys=[],
    ),
    QueryCase(
        query_id="LQ17_empty_string",
        kind="empty",
        description="空字符串查询",
        query="",
        error_category=None,
        gold_keys=[],
    ),
    QueryCase(
        query_id="LQ18_whitespace_only",
        kind="empty",
        description="纯空白字符查询",
        query="   \n\t  ",
        error_category=None,
        gold_keys=[],
    ),
    QueryCase(
        query_id="LQ19_punctuation_only",
        kind="empty",
        description="纯标点符号查询",
        query="--- ??? !!!",
        error_category=None,
        gold_keys=[],
    ),
]


async def seed_service(embedder=None) -> tuple[MemoryService, dict[int, EpisodeSeed]]:
    service = MemoryService(InMemoryMemoryRepository(), embedder=embedder)
    id_to_seed: dict[int, EpisodeSeed] = {}
    for seed in EPISODES:
        ep = await service.remember_episode(
            paper_title=seed.paper_title,
            error_signature=seed.error_signature,
            error_category=seed.error_category,
            root_cause=seed.root_cause,
            fix_strategy=seed.fix_strategy,
            verified=seed.verified,
            tags=seed.tags,
        )
        assert ep.id is not None
        id_to_seed[ep.id] = seed
    return service, id_to_seed


async def run_vector_edge_probes() -> dict[str, Any]:
    """Offline wiring & failure-resilience checks for optional embedder hook (NOT semantic quality)."""
    probes: dict[str, Any] = {}

    # 1. Embedder throws exception during remember_episode & recall_episodes
    def failing_embedder(text: str) -> list[float]:
        del text
        raise RuntimeError("embedder service offline")

    try:
        svc, id_map = await seed_service(embedder=failing_embedder)
        res = await svc.recall_episodes("ModuleNotFoundError: No module named 'yaml'", limit=5)
        keys = [id_map[e.id].key for e in res if e.id in id_map]
        probes["embedder_exception_fallback"] = {"ok": "E_YAML" in keys, "keys": keys}
    except Exception as exc:
        probes["embedder_exception_fallback"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # 2. NaN / Inf / dimension mismatch / zero-norm in stored embeddings
    svc2, id_map2 = await seed_service(embedder=None)
    # Inject broken embeddings directly into repository to simulate corrupted DB records
    all_eps = await svc2.repository.list_episodes()
    for ep in all_eps:
        assert ep.id is not None
        seed = id_map2[ep.id]
        if seed.key == "E_YAML":
            ep.embedding = [1.0, 0.0]
        elif seed.key == "U_YAML_BAD_1":
            ep.embedding = [float("nan"), 1.0]
        elif seed.key == "D_SCIPY_TITLE_YAML":
            ep.embedding = [0.0, 0.0]
        elif seed.key == "E_CUDA_OOM":
            ep.embedding = [1.0, 0.0, 0.0]  # dim mismatch
        await svc2.repository.save_episode(ep)
    svc2.embedder = lambda text: [1.0, 0.0] if "yaml" in text.lower() else [0.0, 1.0]
    try:
        res2 = await svc2.recall_episodes("ModuleNotFoundError: No module named 'yaml'", limit=5)
        verified_keys2 = [id_map2[e.id].key for e in res2 if e.id in id_map2 and e.verified]
        probes["malformed_vector_resilience"] = {
            "ok": bool(verified_keys2 and verified_keys2[0] == "E_YAML"),
            "top_verified": verified_keys2[:3],
        }
    except Exception as exc:
        probes["malformed_vector_resilience"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return probes


async def run_all(phase: str, output_path: Path) -> dict[str, Any]:
    # Production uses embedder=None; measure actual offline lexical/category path
    service, id_to_seed = await seed_service(embedder=None)
    recall_tool = RecallMemoryTool(service)

    pos_cases = [q for q in QUERIES if q.kind == "positive"]
    neg_cases = [q for q in QUERIES if q.kind in {"unrelated", "empty"}]

    per_query: list[dict[str, Any]] = []
    generic_hit1 = 0
    generic_recall5_sum = 0.0
    generic_mrr5_sum = 0.0
    agent_hit1 = 0
    agent_recall5_sum = 0.0
    agent_mrr5_sum = 0.0
    crowded_out_count = 0
    generic_neg_false_recalls = 0
    agent_neg_false_recalls = 0
    unverified_intrusion_queries = 0

    for q in QUERIES:
        generic_entries = await service.recall_episodes(query=q.query, error_category=q.error_category, limit=q.limit)
        generic_keys = [id_to_seed[e.id].key for e in generic_entries if e.id in id_to_seed]
        generic_verified_keys = [id_to_seed[e.id].key for e in generic_entries if e.id in id_to_seed and e.verified]
        has_unverified_in_generic = any(not e.verified for e in generic_entries)
        if has_unverified_in_generic:
            unverified_intrusion_queries += 1

        # Also run actual RecallMemoryTool (Agent path)
        tool_res = await recall_tool.execute({"query": q.query, "error_category": q.error_category, "limit": q.limit})
        if tool_res.output == "No verified fixes found." or not tool_res.output.strip():
            agent_verified_keys: list[str] = []
        else:
            agent_verified_keys = []
            for line in tool_res.output.splitlines():
                data = json.loads(line)
                eid = data.get("id")
                if eid in id_to_seed:
                    agent_verified_keys.append(id_to_seed[eid].key)

        record: dict[str, Any] = {
            "query_id": q.query_id,
            "kind": q.kind,
            "description": q.description,
            "gold_keys": q.gold_keys,
            "generic_top_keys": generic_keys,
            "generic_verified_keys": generic_verified_keys,
            "agent_tool_verified_keys": agent_verified_keys,
            "unverified_in_generic_topk": has_unverified_in_generic,
        }

        if q.kind == "positive":
            gold_set = set(q.gold_keys)
            # Generic verified-only projection of top-k
            g_hit1 = bool(generic_verified_keys and generic_verified_keys[0] in gold_set)
            g_rec5 = len(gold_set & set(generic_verified_keys[:5])) / len(gold_set)
            g_rank = next((idx + 1 for idx, k in enumerate(generic_verified_keys[:5]) if k in gold_set), None)
            g_mrr5 = (1.0 / g_rank) if g_rank else 0.0

            # Agent RecallMemoryTool output
            a_hit1 = bool(agent_verified_keys and agent_verified_keys[0] in gold_set)
            a_rec5 = len(gold_set & set(agent_verified_keys[:5])) / len(gold_set)
            a_rank = next((idx + 1 for idx, k in enumerate(agent_verified_keys[:5]) if k in gold_set), None)
            a_mrr5 = (1.0 / a_rank) if a_rank else 0.0

            crowded = has_unverified_in_generic and not g_rec5
            if crowded:
                crowded_out_count += 1

            generic_hit1 += int(g_hit1)
            generic_recall5_sum += g_rec5
            generic_mrr5_sum += g_mrr5
            agent_hit1 += int(a_hit1)
            agent_recall5_sum += a_rec5
            agent_mrr5_sum += a_mrr5

            record.update(
                {
                    "generic_verified_hit1": g_hit1,
                    "generic_verified_recall5": round(g_rec5, 4),
                    "generic_verified_mrr5": round(g_mrr5, 4),
                    "agent_verified_hit1": a_hit1,
                    "agent_verified_recall5": round(a_rec5, 4),
                    "agent_verified_mrr5": round(a_mrr5, 4),
                    "crowded_out_by_unverified": crowded,
                }
            )
        else:
            g_false = len(generic_entries) > 0
            a_false = len(agent_verified_keys) > 0
            generic_neg_false_recalls += int(g_false)
            agent_neg_false_recalls += int(a_false)
            record.update(
                {
                    "generic_false_recall": g_false,
                    "agent_false_recall": a_false,
                }
            )
        per_query.append(record)

    vector_probes = await run_vector_edge_probes()
    pos_n = len(pos_cases)
    neg_n = len(neg_cases)

    agent_recall_at_5 = round(agent_recall5_sum / pos_n, 4)
    agent_mrr_at_5 = round(agent_mrr5_sum / pos_n, 4)
    summary: dict[str, Any] = {
        "phase": phase,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "embedder_in_production": "disabled (embedder=None across router/react/digest)",
        "corpus_size": len(EPISODES),
        "verified_corpus_size": sum(1 for e in EPISODES if e.verified),
        "unverified_corpus_size": sum(1 for e in EPISODES if not e.verified),
        "positive_queries": pos_n,
        "negative_queries": neg_n,
        "metric_definitions": {
            "verified_hit_at_1": f"fraction of {pos_n} positive queries where rank-1 verified result is in gold_keys",
            "verified_recall_at_5": f"mean fraction of gold_keys appearing in top-5 verified results over {pos_n} positive queries",
            "verified_mrr_at_5": f"mean reciprocal rank of first gold verified result within top-5 over {pos_n} positive queries",
            "negative_false_recall_rate": f"fraction of {neg_n} unrelated+empty queries returning >= 1 result",
        },
        "agent_recall_tool_metrics": {
            "verified_hit_at_1": f"{agent_hit1}/{pos_n} ({agent_hit1 / pos_n:.4f})",
            "verified_recall_at_5": agent_recall_at_5,
            "verified_mrr_at_5": agent_mrr_at_5,
            "crowded_out_by_unverified": f"{crowded_out_count}/{pos_n}",
            "negative_false_recall_rate": f"{agent_neg_false_recalls}/{neg_n}",
        },
        "generic_recall_episodes_metrics": {
            "verified_hit_at_1": f"{generic_hit1}/{pos_n} ({generic_hit1 / pos_n:.4f})",
            "verified_recall_at_5": round(generic_recall5_sum / pos_n, 4),
            "verified_mrr_at_5": round(generic_mrr5_sum / pos_n, 4),
            "unverified_intrusion_in_topk_queries": f"{unverified_intrusion_queries}/{len(QUERIES)}",
            "negative_false_recall_rate": f"{generic_neg_false_recalls}/{neg_n}",
        },
        "vector_edge_probes": vector_probes,
        "results": per_query,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{phase} long_term] agent Hit@1={agent_hit1}/{pos_n} Recall@5={agent_recall_at_5:.4f} "
        f"MRR@5={agent_mrr_at_5:.4f} "
        f"crowded={crowded_out_count}/{pos_n} neg_false={agent_neg_false_recalls}/{neg_n} "
        f"generic_neg_false={generic_neg_false_recalls}/{neg_n}"
    )
    for r in per_query:
        if r["kind"] == "positive":
            print(
                f"  {r['query_id']}: agent={r['agent_tool_verified_keys']} "
                f"generic={r['generic_top_keys']} hit1={r['agent_verified_hit1']} mrr={r['agent_verified_mrr5']} crowded={r['crowded_out_by_unverified']}"
            )
        else:
            print(
                f"  {r['query_id']}: agent_false={r['agent_false_recall']} generic_false={r['generic_false_recall']} "
                f"agent={r['agent_tool_verified_keys']} generic={r['generic_top_keys']}"
            )
    print(f"  vector_probes={vector_probes}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["baseline", "post_fix"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    asyncio.run(run_all(args.phase, args.output))


if __name__ == "__main__":
    main()
