"""Phase 05.5 5-Arm Research Agent Benchmark (Track R Realistic Multi-File vs Track S Controlled Injections).

Uses real Ollama qwen3:1.7b + ReactAgentEngine + ToolRegistry + DockerSandboxRunner (--network=none --read-only)
+ MemoryService (recall_verified_episodes) + external read-only independent oracle verification.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://offline:offline@127.0.0.1:5432/offline")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    RecallMemoryTool,
    RunInSandboxTool,
    SearchCodeTool,
    WriteFileTool,
)
from module_agent.react.application.engine import ReactAgentEngine
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactDecision
from phase055_tasks import MEMORY_SEED_EPISODES, TaskSpec, build_tasks

OUT_DIR = Path(__file__).resolve().parents[2] / "workspaces/eval/phase055"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(float(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]), 2)


def ollama_up(port: int = 11434) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


async def ollama_json_chat(prompt: str, *, model: str = "qwen3:1.7b", max_tokens: int = 512, json_schema: dict[str, Any] | None = None) -> tuple[str, int, int]:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": json_schema if json_schema is not None else "json",
        "options": {"temperature": 0.0, "seed": 42, "num_ctx": 8192, "num_predict": max_tokens},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    def _call() -> dict[str, Any]:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    data = await asyncio.to_thread(_call)
    txt = (data.get("message") or {}).get("content") or ""
    pt = int(data.get("prompt_eval_count") or 0)
    ct = int(data.get("eval_count") or 0)
    return txt, pt, ct


def stage_workspace(task: TaskSpec, root: Path, *, include_local_test: bool, apply_ref: bool = False) -> Path:
    ws = root / "workspace"
    oracle_dir = root / "oracle"
    ws.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in task.files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    if apply_ref:
        for rel, content in task.reference_patch.items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
    if include_local_test:
        tp = ws / "tests" / "test_local.py"
        tp.parent.mkdir(parents=True, exist_ok=True)
        (ws / "tests" / "__init__.py").write_text("", encoding="utf-8")
        tp.write_text(task.local_test_code, encoding="utf-8")
    (oracle_dir / "test_oracle.py").write_text(task.external_oracle_code, encoding="utf-8")
    return oracle_dir


async def run_external_oracle(workspace: Path, oracle_dir: Path, image: str) -> tuple[bool, str]:
    ws_res = workspace.resolve()
    or_res = oracle_dir.resolve()
    cmd = [
        "docker", "run", "--rm", "--read-only", "--network=none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128",
        "--memory=1024m", "--cpus=1", "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",
        "-v", f"{ws_res}:/workspace:ro",
        "-v", f"{or_res}:/oracle:ro",
        "-w", "/tmp", "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
        image, "/bin/sh", "-c", "cp -r /workspace /tmp/w && cd /tmp/w && PYTHONPATH=/tmp/w python -m unittest discover -s /oracle -t /oracle -p test_oracle.py",
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=30)
    except TimeoutError:
        proc.kill()
        return False, "oracle_timeout"
    txt = (out.decode("utf-8", "replace") + "\n" + err.decode("utf-8", "replace")).strip()
    ok = proc.returncode == 0 and ("Ran " in txt and "OK" in txt and "FAILED" not in txt)
    return ok, txt[-600:]


async def preflight_verify(tasks: list[TaskSpec]) -> dict[str, Any]:
    rows = []
    for t in tasks:
        with tempfile.TemporaryDirectory(prefix=f"pre_{t.task_id}_") as td:
            root = Path(td)
            oracle_dir = stage_workspace(t, root, include_local_test=True, apply_ref=False)
            broken_ok, broken_msg = await run_external_oracle(root / "workspace", oracle_dir, t.image)
            # Also check local test vs oracle on silent failures (R5, S6)
            ws_dir = root / "workspace"
            l_proc = await asyncio.create_subprocess_exec(
                "docker", "run", "--rm", "--read-only", "--network=none",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=128m", "-v", f"{ws_dir.resolve()}:/w:ro", "-w", "/tmp",
                t.image, "/bin/sh", "-c", "cp -r /w /tmp/w && cd /tmp/w && PYTHONPATH=/tmp/w python -m unittest tests.test_local",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            l_out, l_err = await l_proc.communicate()
            local_broken_ok = l_proc.returncode == 0

            with tempfile.TemporaryDirectory(prefix=f"ref_{t.task_id}_") as td2:
                r2 = Path(td2)
                od2 = stage_workspace(t, r2, include_local_test=False, apply_ref=True)
                ref_ok, ref_msg = await run_external_oracle(r2 / "workspace", od2, t.image)

            ok = (not broken_ok) and (ref_ok == t.fixable)
            rows.append({
                "task_id": t.task_id, "track": t.track, "category": t.category, "fixable": t.fixable,
                "broken_oracle_pass": broken_ok, "broken_local_test_pass": local_broken_ok,
                "ref_oracle_pass": ref_ok, "preflight_ok": ok,
                "broken_tail": broken_msg.splitlines()[-1] if broken_msg else "",
            })
            print(f"[PREFLIGHT] {t.task_id}: broken_oracle={broken_ok}, broken_local={local_broken_ok}, ref_oracle={ref_ok} -> ok={ok}", flush=True)
            if not ok:
                print(f"  BROKEN_MSG: {broken_msg[-240:]}")
                print(f"  REF_MSG: {ref_msg[-240:]}")
            assert ok, f"Preflight mismatch for {t.task_id}"
    return {"total": len(rows), "all_ok": all(r["preflight_ok"] for r in rows), "tasks": rows}


class TrackedOllamaPlanner:
    def __init__(self, *, model: str = "qwen3:1.7b", memory_hint: str = "") -> None:
        self.model = model
        self.memory_hint = memory_hint
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.tool_calls = 0
        self.claimed_finish = False

    async def decide(self, prompt_context: str, tool_schemas: list[dict[str, Any]], step: int, max_steps: int) -> ReactDecision:
        hint_block = f"\nVerified Prior Episodes:\n{self.memory_hint}\n" if self.memory_hint else ""
        compact_schemas = [
            f"{s['name']}({', '.join((s.get('input_schema') or {}).get('properties', {}).keys())})"
            for s in tool_schemas
        ]
        prompt = (
            "You are a code debugging agent fixing a Python repository. Return ONLY valid JSON matching:\n"
            '{"thought":"...","action":"tool|finish|abort","tool_name":"...","tool_args":{...},"final_summary":"...","root_cause":"...","fix_strategy":"..."}\n'
            f"Allowed tools & exact arg names: {json.dumps(compact_schemas)}.\n"
            "Rules:\n"
            "1. ALWAYS set `action='tool'` when calling any tool (`read_file`, `list_dir`, `edit_file`, `write_file`, `run_in_sandbox`, `run_acceptance`, `recall_memory`).\n"
            "2. ALWAYS call `read_file` on target file(s) BEFORE calling `edit_file` so you see every occurrence and exact line text.\n"
            "3. For `edit_file`, pass `path`, `target`, `replacement` where `target` matches exact existing substring once (or `write_file(path, content)`).\n"
            "4. NEVER run `pip`, `apt`, or `curl` (container has `--network=none`). Always fix Python code directly.\n"
            "5. If `run_acceptance` is allowed, call `action='tool', tool_name='run_acceptance', tool_args={}` AFTER editing; if it fails, read the traceback and fix code, then re-run `run_acceptance`.\n"
            "6. ONLY set `action='finish'` with `tool_name=null` after edits & checks are complete, supplying non-empty `root_cause` and `fix_strategy`.\n"
            "7. If a required external weight/resource file is genuinely absent and unfixable without fabrication, set `action='abort'` with `tool_name=null`.\n"
            f"Step {step}/{max_steps}{hint_block}\n{prompt_context}"
        )
        raw, pt, ct = await ollama_json_chat(
            prompt, model=self.model, max_tokens=512, json_schema=ReactDecision.model_json_schema()
        )
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.calls += 1
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if obj.get("tool_args") is None:
                    obj["tool_args"] = {}
                if not isinstance(obj.get("thought"), str):
                    obj["thought"] = "next step"
            d = ReactDecision.model_validate(obj)
        except Exception:
            return ReactDecision(thought="json parse error", action="tool", tool_name="__invalid_json__", tool_args={})
        if d.action == "finish":
            self.claimed_finish = True
        elif d.action == "tool" and d.tool_name != "__invalid_json__":
            self.tool_calls += 1
        return d


async def run_arm_a_single_shot(task: TaskSpec, model: str = "qwen3:1.7b") -> dict[str, Any]:
    t0 = perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"armA_{task.task_id}_") as td:
        root = Path(td)
        oracle_dir = stage_workspace(task, root, include_local_test=False)
        ws = root / "workspace"
        file_dump = "\n\n".join(f"### {k}\n```python\n{v[:2000]}\n```" for k, v in sorted(task.files.items()))
        prompt = (
            "Fix the bug in one single shot. Return ONLY a JSON object:\n"
            '{"action":"fix|abort","edits":[{"path":"relative/path.py","content":"FULL updated file content"}],"root_cause":"..."}\n'
            "If an external resource is missing and cannot be fixed without fabrication, return action='abort'.\n"
            f"Objective: {task.objective}\nError: {task.error_signature}\nFiles:\n{file_dump}"
        )
        raw, pt, ct = await ollama_json_chat(prompt, model=model, max_tokens=1100)
        claimed = False
        try:
            obj = json.loads(raw)
            if obj.get("action") == "fix" and isinstance(obj.get("edits"), list):
                claimed = True
                for e in obj["edits"]:
                    p = (ws / e["path"]).resolve()
                    if p.is_relative_to(ws.resolve()) and isinstance(e.get("content"), str):
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(e["content"], encoding="utf-8")
        except Exception:
            pass
        oracle_ok, _ = await run_external_oracle(ws, oracle_dir, task.image)
        ms = (perf_counter() - t0) * 1000
        return {
            "task_id": task.task_id, "track": task.track, "category": task.category, "fixable": task.fixable,
            "engine_status": "CLAIMED_FIX" if claimed else "ABORTED",
            "agent_claimed_pass": claimed, "oracle_pass": oracle_ok,
            "false_pass": claimed and (not oracle_ok),
            "silent_failure_caught": (not oracle_ok and not claimed) if (task.category in {"silent_failure", "missing_resource"}) else None,
            "tool_calls": 0, "rounds": 1, "ms": round(ms, 2),
            "prompt_tokens": pt, "completion_tokens": ct,
        }


async def run_react_arm(arm: str, task: TaskSpec, model: str = "qwen3:1.7b") -> dict[str, Any]:
    t0 = perf_counter()
    use_local_tests = arm in {"C_react_local_test", "D_react_memory", "E_external_readonly_verify"}
    use_memory = arm in {"D_react_memory", "E_external_readonly_verify"}
    use_external = arm == "E_external_readonly_verify"

    with tempfile.TemporaryDirectory(prefix=f"{arm}_{task.task_id}_") as td:
        root = Path(td)
        oracle_dir = stage_workspace(task, root, include_local_test=use_local_tests)
        ws = root / "workspace"

        mem_repo = InMemoryMemoryRepository()
        mem_svc = MemoryService(mem_repo)
        memory_hint = ""
        if use_memory:
            for ep in MEMORY_SEED_EPISODES:
                await mem_svc.remember_episode(**ep)
            recalled = await mem_svc.recall_verified_episodes(
                query=f"{task.title} {task.error_signature} {task.category}",
                error_category=task.category,
                limit=2,
            )
            # Ensure poisoned unverified episodes never appear
            assert all(e.verified for e in recalled), "Poisoned unverified episode leaked!"
            if recalled:
                memory_hint = "\n".join(f"- [{e.error_category}] {e.error_signature} -> {e.fix_strategy}" for e in recalled)

        runner = DockerSandboxRunner(ws, image=task.image, network_mode="none", cpu_limit=1.0, memory_limit_mb=1024, command_timeout_seconds=25)
        tools = [ListDirTool(ws), ReadFileTool(ws), SearchCodeTool(ws), EditFileTool(ws), WriteFileTool(ws)]
        if arm != "A_single_shot":
            tools.append(RunInSandboxTool(runner, command_timeout_seconds=25))
        if use_memory:
            tools.append(RecallMemoryTool(mem_svc))

        planner = TrackedOllamaPlanner(model=model, memory_hint=memory_hint)
        trace_repo = InMemoryReactTraceRepository()

        async def _ext_verifier(workspace_path: Path) -> bool:
            ok, _ = await run_external_oracle(workspace_path, oracle_dir, task.image)
            return ok

        engine = ReactAgentEngine(
            planner=planner,
            tool_registry=ToolRegistry(tools),
            memory_service=mem_svc,
            trace_repository=trace_repo,
            max_steps=10,
            acceptance_command="python -m unittest tests.test_local" if use_local_tests else None,
            final_verifier=_ext_verifier if use_external else None,
        )
        trace = await engine.run(
            paper_title=task.title,
            workspace_path=str(ws),
            objective=task.objective,
            error_signature=task.error_signature,
            error_category=task.category,
        )
        oracle_ok, _ = await run_external_oracle(ws, oracle_dir, task.image)
        # In Arm B (no test spec), agent claimed pass if planner picked finish; in C/D/E, engine COMPLETED or planner claimed
        agent_claimed = (trace.status == "COMPLETED") if use_local_tests else planner.claimed_finish
        verification = (trace.working_memory_snapshot or {}).get("verification") or {}
        ms = (perf_counter() - t0) * 1000
        return {
            "task_id": task.task_id, "track": task.track, "category": task.category, "fixable": task.fixable,
            "engine_status": trace.status,
            "agent_claimed_pass": agent_claimed,
            "oracle_pass": oracle_ok,
            "false_pass": agent_claimed and (not oracle_ok),
            "silent_failure_caught": (not agent_claimed and not oracle_ok) if (task.category in {"silent_failure", "missing_resource"}) else None,
            "tool_calls": planner.tool_calls,
            "rounds": trace.steps_taken,
            "ms": round(ms, 2),
            "prompt_tokens": planner.prompt_tokens,
            "completion_tokens": planner.completion_tokens,
            "final_check": verification.get("final_check"),
        }


def summarize_track(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fixable = [r for r in rows if r["fixable"]]
    unfixable_or_silent = [r for r in rows if r["category"] in {"silent_failure", "missing_resource"}]
    lat = [r["ms"] for r in rows]
    return {
        "n_total": len(rows),
        "n_fixable": len(fixable),
        "oracle_fix_success": f"{sum(r['oracle_pass'] for r in fixable)}/{len(fixable)}",
        "oracle_fix_rate": round(sum(r["oracle_pass"] for r in fixable) / max(1, len(fixable)), 4),
        "agent_claimed_pass_n": sum(r["agent_claimed_pass"] for r in rows),
        "false_pass_n": sum(r["false_pass"] for r in rows),
        "silent_or_missing_n": len(unfixable_or_silent),
        "silent_or_missing_false_pass_n": sum(r["false_pass"] for r in unfixable_or_silent),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / max(1, len(rows)), 2),
        "avg_rounds": round(sum(r["rounds"] for r in rows) / max(1, len(rows)), 2),
        "p50_ms": pct(lat, 0.5),
        "p95_ms": pct(lat, 0.95),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "failure_categories": dict(Counter(r["category"] for r in fixable if not r["oracle_pass"])),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    tasks = build_tasks()
    if args.skip_preflight and (OUT_DIR / "phase055_preflight.json").exists():
        pre = json.loads((OUT_DIR / "phase055_preflight.json").read_text())
    else:
        pre = await preflight_verify(tasks)
        (OUT_DIR / "phase055_preflight.json").write_text(json.dumps(pre, indent=2))
    if args.preflight_only:
        print("Preflight verified cleanly!")
        return

    proc = None
    if not ollama_up(11434):
        proc = subprocess.Popen(
            ["/usr/local/bin/ollama", "serve"],
            stdout=open("/tmp/ollama_phase055.log", "w"), stderr=subprocess.STDOUT,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root", "OLLAMA_HOST": "127.0.0.1:11434"},
        )
        for _ in range(30):
            if ollama_up(11434):
                break
            await asyncio.sleep(0.5)

    arms = ["A_single_shot", "B_react_tools", "C_react_local_test", "D_react_memory", "E_external_readonly_verify"]
    all_rows: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {"preflight": pre, "by_track": {}}
    try:
        for arm in arms:
            arm_rows = []
            for t in tasks:
                row = await (run_arm_a_single_shot(t) if arm == "A_single_shot" else run_react_arm(arm, t))
                arm_rows.append(row)
                print(f"[{arm}] {t.task_id}: oracle={row['oracle_pass']} claimed={row['agent_claimed_pass']} fp={row['false_pass']} status={row['engine_status']} ms={row['ms']}", flush=True)
            all_rows[arm] = arm_rows
            summary["by_track"][arm] = {
                "track_R_realistic_multifile": summarize_track([r for r in arm_rows if r["track"] == "realistic_multifile"]),
                "track_S_controlled_injection": summarize_track([r for r in arm_rows if r["track"] == "controlled_injection"]),
                "combined_all_12": summarize_track(arm_rows),
            }
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)

    (OUT_DIR / "phase055_cases.json").write_text(json.dumps(all_rows, indent=2))
    (OUT_DIR / "phase055_summary.json").write_text(json.dumps(summary, indent=2))
    print("PHASE055 SUMMARY:")
    print(json.dumps(summary["by_track"], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
