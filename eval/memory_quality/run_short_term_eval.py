"""Offline reproducible benchmark for WorkingMemory (short-term memory).

Evaluates full_history (reference upper bound) and WorkingMemory across
multi-turn, long logs, CJK-English mixed text, ultra-long single step,
duplicate pinned facts, small budget, and checkpoint recovery.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from module_agent.memory.domain.working_memory import ReactStepRecord, WorkingMemory


def estimate_tokens_mixed(text: str) -> int:
    """Offline heuristic token estimator (NOT real API tokenizer output).

    Counts ASCII chars at ~4 chars/token and non-ASCII (e.g. CJK) chars at ~1 token/char.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return math.ceil(ascii_chars / 4) + non_ascii_chars


def render_full_history_reference(
    objective: str,
    pinned_facts: list[str],
    steps: list[ReactStepRecord],
) -> str:
    prefix = f"Objective: {objective}\n\nPinned facts:\n" + "\n".join(f"- {f}" for f in pinned_facts)
    recent = "\n\nRecent steps:\n" + "\n".join(s.model_dump_json() for s in steps)
    return prefix + "\n\nPrevious steps:\n" + recent


@dataclass
class ShortTermCase:
    case_id: str
    description: str
    objective: str
    pinned_facts: list[str]
    expected_key_facts: list[str]
    max_token_budget: int
    keep_recent_steps: int
    steps: list[ReactStepRecord]
    expected_recent_markers: list[str]
    test_checkpoint_recovery: bool = False


def build_cases() -> list[ShortTermCase]:
    # 1. Multi-turn trajectory (12 steps) with compaction
    s1 = [
        ReactStepRecord(
            step=i,
            thought=f"Investigating build issue round {i}",
            action_name="run_in_sandbox" if i % 2 else "read_file",
            action_args={"step": i},
            observation=f"TURN_{i}_MARKER: module check output line for step {i}",
            status="error" if i < 11 else "ok",
            token_estimate=40,
        )
        for i in range(1, 13)
    ]

    # 2. Long logs across steps pushing summary & recent window
    long_log = "\n".join(f"[INFO 2026-12-15 10:00:{k:02d}] compiling module_{k}.py ok" for k in range(80))
    s2 = [
        ReactStepRecord(
            step=1,
            thought="Run initial test suite",
            action_name="run_in_sandbox",
            observation=long_log + "\nERROR: missing dependency pyyaml\nLOG_STEP1_KEY",
            status="error",
            token_estimate=900,
        ),
        ReactStepRecord(
            step=2,
            thought="Inspect setup.py",
            action_name="read_file",
            observation="install_requires = ['numpy']\nLOG_STEP2_KEY",
            status="ok",
            token_estimate=50,
        ),
        ReactStepRecord(
            step=3,
            thought="Edit dependencies",
            action_name="edit_file",
            observation="Patched pyproject.toml\nLOG_STEP3_KEY",
            status="ok",
            token_estimate=40,
        ),
        ReactStepRecord(
            step=4,
            thought="Re-run verification",
            action_name="run_acceptance",
            observation=long_log + "\n1 passed in 0.12s\nLOG_STEP4_KEY",
            status="ok",
            token_estimate=900,
        ),
    ]

    # 3. CJK-English mixed text (4 chars/token underestimates CJK significantly)
    cjk_obs_long = (
        "错误定位：在多卡分布式数据加载阶段出现张量设备不一致报错，"
        "CUDA tensor 与 CPU tensor 无法直接执行矩阵乘法，请检查模型参数迁移与输入批处理设备映射逻辑。"
        * 5
    )
    s3 = [
        ReactStepRecord(
            step=1,
            thought="中文排查步骤一：检查数据加载器设备配置与训练脚本参数",
            action_name="read_file",
            observation=cjk_obs_long + " CJK_S1_END",
            status="error",
            token_estimate=60,
        ),
        ReactStepRecord(
            step=2,
            thought="中文排查步骤二：修改模型 forward 设备对齐并验证",
            action_name="edit_file",
            observation="已完成设备统一映射修复：batch = batch.to(device) 验证通过 CJK_S2_END",
            status="ok",
            token_estimate=30,
        ),
    ]

    # 4. Ultra-long single step observation (> budget) following an earlier step
    huge_obs = ("TRACEBACK_HEAD: AssertionError expected 1 got 0\n" + ("noise_line_" * 20 + "\n") * 25 + "TRACEBACK_TAIL: tests/test_core.py:42")
    s4 = [
        ReactStepRecord(
            step=1,
            thought="Check older step",
            action_name="list_dir",
            observation="SINGLE_STEP1_MARKER",
            status="ok",
            token_estimate=20,
        ),
        ReactStepRecord(
            step=2,
            thought="Run failing test producing huge traceback",
            action_name="run_in_sandbox",
            observation=huge_obs,
            status="error",
            token_estimate=1600,
        ),
        ReactStepRecord(
            step=3,
            thought="Inspect final concise line",
            action_name="read_file",
            observation="SINGLE_STEP3_NEWEST_MARKER: def value(): return 0",
            status="ok",
            token_estimate=30,
        ),
    ]

    # 5. Duplicate pinned facts wasting space under constrained budget
    dup_facts = [
        "Python 3.13 venv",
        "Python 3.13 venv",
        "  Python 3.13 venv  ",
        "Tests frozen in tests/",
        "Tests frozen in tests/",
        "Use offline mock runner",
        "Use offline mock runner",
    ]
    s5 = [
        ReactStepRecord(
            step=1,
            thought="Verify environment",
            action_name="list_dir",
            observation="DUP_STEP1_MARKER",
            status="ok",
            token_estimate=20,
        ),
        ReactStepRecord(
            step=2,
            thought="Patch bug",
            action_name="edit_file",
            observation="DUP_STEP2_MARKER",
            status="ok",
            token_estimate=20,
        ),
    ]

    # 6. Very small budget (90 tokens = 360 chars)
    s6 = [
        ReactStepRecord(
            step=1,
            thought="Read config",
            action_name="read_file",
            observation="SMALL_STEP1_OLD",
            status="ok",
            token_estimate=30,
        ),
        ReactStepRecord(
            step=2,
            thought="Edit config",
            action_name="edit_file",
            observation="SMALL_STEP2_RECENT",
            status="ok",
            token_estimate=30,
        ),
        ReactStepRecord(
            step=3,
            thought="Verify fix",
            action_name="run_acceptance",
            observation="SMALL_STEP3_NEWEST: 1 passed",
            status="ok",
            token_estimate=30,
        ),
    ]

    # 7. Checkpoint recovery with extra trace keys and CJK + multi-turn compaction
    s7 = [
        ReactStepRecord(
            step=i,
            thought=f"检查点第{i}步",
            action_name="run_in_sandbox",
            observation=f"CKPT_STEP_{i}: 检查结果输出",
            status="error" if i < 5 else "ok",
            token_estimate=35,
        )
        for i in range(1, 6)
    ]

    return [
        ShortTermCase(
            case_id="ST01_multi_turn",
            description="12轮多步轨迹触发压缩，保留关键事实与最近窗口",
            objective="Fix failing build across 12 steps",
            pinned_facts=["KEY_FACT_ENV: Python 3.13", "KEY_FACT_TESTS: frozen"],
            expected_key_facts=["KEY_FACT_ENV: Python 3.13", "KEY_FACT_TESTS: frozen"],
            max_token_budget=260,
            keep_recent_steps=3,
            steps=s1,
            expected_recent_markers=["TURN_10_MARKER", "TURN_11_MARKER", "TURN_12_MARKER"],
        ),
        ShortTermCase(
            case_id="ST02_long_logs",
            description="含80行重复构建日志的长输出场景",
            objective="Install missing dependency and verify",
            pinned_facts=["FACT_PKG: pyyaml"],
            expected_key_facts=["FACT_PKG: pyyaml"],
            max_token_budget=300,
            keep_recent_steps=2,
            steps=s2,
            expected_recent_markers=["LOG_STEP3_KEY", "LOG_STEP4_KEY"],
        ),
        ShortTermCase(
            case_id="ST03_cjk_english_mixed",
            description="中英混合长文本（检验中文 token 密度估算与超预算控制）",
            objective="修复 CUDA 与 CPU 张量设备不一致报错",
            pinned_facts=["关键事实：保持 tests/ 只读", "KeyFact: target device cuda:0"],
            expected_key_facts=["关键事实：保持 tests/ 只读", "KeyFact: target device cuda:0"],
            max_token_budget=240,
            keep_recent_steps=2,
            steps=s3,
            expected_recent_markers=["CJK_S1_END", "CJK_S2_END"],
        ),
        ShortTermCase(
            case_id="ST04_ultra_long_single_step",
            description="超长单步 traceback 挤压后续最新步骤场景",
            objective="Fix assertion in test_core.py",
            pinned_facts=["FACT_TARGET: test_core.py"],
            expected_key_facts=["FACT_TARGET: test_core.py"],
            max_token_budget=220,
            keep_recent_steps=2,
            steps=s4,
            expected_recent_markers=["TRACEBACK_HEAD", "SINGLE_STEP3_NEWEST_MARKER"],
        ),
        ShortTermCase(
            case_id="ST05_duplicate_facts",
            description="包含重复固定事实的预算占用对比",
            objective="Fix bug with duplicate pinned facts",
            pinned_facts=dup_facts,
            expected_key_facts=["Python 3.13 venv", "Tests frozen in tests/", "Use offline mock runner"],
            max_token_budget=140,
            keep_recent_steps=2,
            steps=s5,
            expected_recent_markers=["DUP_STEP1_MARKER", "DUP_STEP2_MARKER"],
        ),
        ShortTermCase(
            case_id="ST06_small_budget",
            description="极小预算 (90 tokens) 下的优雅降级",
            objective="Fix config",
            pinned_facts=["FACT_SMALL_A", "FACT_SMALL_B"],
            expected_key_facts=["FACT_SMALL_A", "FACT_SMALL_B"],
            max_token_budget=90,
            keep_recent_steps=2,
            steps=s6,
            expected_recent_markers=["SMALL_STEP2_RECENT", "SMALL_STEP3_NEWEST"],
        ),
        ShortTermCase(
            case_id="ST07_checkpoint_recovery",
            description="含额外 verification 元数据的检查点序列化与恢复一致性",
            objective="Restore checkpoint and continue",
            pinned_facts=["CKPT_FACT_1"],
            expected_key_facts=["CKPT_FACT_1"],
            max_token_budget=180,
            keep_recent_steps=2,
            steps=s7,
            expected_recent_markers=["CKPT_STEP_4", "CKPT_STEP_5"],
            test_checkpoint_recovery=True,
        ),
    ]


def evaluate_case(case: ShortTermCase) -> dict[str, Any]:
    # 1. Full history reference (unbounded)
    full_rendered = render_full_history_reference(case.objective, case.pinned_facts, case.steps)
    full_chars = len(full_rendered)
    full_est_tokens = estimate_tokens_mixed(full_rendered)
    char_limit = case.max_token_budget * 4
    token_limit = case.max_token_budget

    # 2. Actual WorkingMemory strategy under test
    memory = WorkingMemory(
        objective=case.objective,
        pinned_facts=list(case.pinned_facts),
        max_token_budget=case.max_token_budget,
        keep_recent_steps=case.keep_recent_steps,
    )
    for step in case.steps:
        memory.add_step(step)

    checkpoint_ok = True
    if case.test_checkpoint_recovery:
        ckpt = memory.to_checkpoint_dict()
        ckpt_with_extra = {**ckpt, "verification": {"verified": False, "status": "unverified"}}
        restored = WorkingMemory.from_checkpoint_dict(ckpt_with_extra)
        checkpoint_ok = (restored == memory) and (restored.render_prompt_context() == memory.render_prompt_context())
        memory = restored

    rendered = memory.render_prompt_context()
    rendered_chars = len(rendered)
    est_tokens = estimate_tokens_mixed(rendered)

    retained_facts = sum(1 for f in case.expected_key_facts if f in rendered)
    fact_retention_rate = retained_facts / len(case.expected_key_facts) if case.expected_key_facts else 1.0

    retained_recent = sum(1 for m in case.expected_recent_markers if m in rendered)
    recent_retention_rate = retained_recent / len(case.expected_recent_markers) if case.expected_recent_markers else 1.0
    newest_retained = (case.expected_recent_markers[-1] in rendered) if case.expected_recent_markers else True

    return {
        "case_id": case.case_id,
        "description": case.description,
        "max_token_budget": token_limit,
        "char_budget_limit": char_limit,
        "full_history": {
            "rendered_chars": full_chars,
            "estimated_tokens": full_est_tokens,
            "over_char_budget": full_chars > char_limit,
            "over_est_token_budget": full_est_tokens > token_limit,
        },
        "working_memory": {
            "rendered_chars": rendered_chars,
            "estimated_tokens": est_tokens,
            "over_char_budget": rendered_chars > char_limit,
            "over_est_token_budget": est_tokens > token_limit,
            "key_fact_retained": f"{retained_facts}/{len(case.expected_key_facts)}",
            "key_fact_retention_rate": round(fact_retention_rate, 4),
            "recent_step_retained": f"{retained_recent}/{len(case.expected_recent_markers)}",
            "recent_step_retention_rate": round(recent_retention_rate, 4),
            "newest_step_retained": newest_retained,
            "recent_steps_window_len": len(memory.recent_steps),
            "pinned_facts_count": len(memory.pinned_facts),
            "compressed_summary_chars": len(memory.compressed_summary),
            "checkpoint_ok": checkpoint_ok,
        },
        "rendered_preview": rendered[:240],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["baseline", "post_fix"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cases = build_cases()
    results = [evaluate_case(c) for c in cases]
    n = len(results)
    summary = {
        "phase": args.phase,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "estimator_note": "Offline heuristic: ceil(ascii_chars/4) + non_ascii_chars (NOT real API tokenizer consumption).",
        "total_cases": n,
        "full_history_over_char_budget": f"{sum(1 for r in results if r['full_history']['over_char_budget'])}/{n}",
        "full_history_over_est_token_budget": f"{sum(1 for r in results if r['full_history']['over_est_token_budget'])}/{n}",
        "working_memory_over_char_budget": f"{sum(1 for r in results if r['working_memory']['over_char_budget'])}/{n}",
        "working_memory_over_est_token_budget": f"{sum(1 for r in results if r['working_memory']['over_est_token_budget'])}/{n}",
        "mean_key_fact_retention_rate": round(sum(r["working_memory"]["key_fact_retention_rate"] for r in results) / n, 4),
        "mean_recent_step_retention_rate": round(sum(r["working_memory"]["recent_step_retention_rate"] for r in results) / n, 4),
        "newest_step_retained_count": f"{sum(1 for r in results if r['working_memory']['newest_step_retained'])}/{n}",
        "checkpoint_ok_count": f"{sum(1 for r in results if r['working_memory']['checkpoint_ok'])}/{n}",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{args.phase} short_term] cases={n} "
        f"over_char={summary['working_memory_over_char_budget']} "
        f"over_est_tok={summary['working_memory_over_est_token_budget']} "
        f"fact_ret={summary['mean_key_fact_retention_rate']:.4f} "
        f"recent_ret={summary['mean_recent_step_retention_rate']:.4f} "
        f"newest={summary['newest_step_retained_count']}"
    )
    for r in results:
        wm = r["working_memory"]
        print(
            f"  {r['case_id']}: chars={wm['rendered_chars']}/{r['char_budget_limit']} "
            f"est_tok={wm['estimated_tokens']}/{r['max_token_budget']} "
            f"facts={wm['key_fact_retained']} recent={wm['recent_step_retained']} newest={wm['newest_step_retained']}"
        )


if __name__ == "__main__":
    main()
