"""Offline ReAct regression using scripted decisions and real Docker commands."""

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from check_react_environments import GRAPH, SEARCH, BM, NUMPY, CASES
from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository
from module_agent.react.adapters.environment_tools import (
    ENVIRONMENT_TOOLS,
    EnvironmentSession,
)
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import RunInSandboxTool
from module_agent.react.application.engine import ReactAgentEngine
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactDecision


class Replay:
    def __init__(self, actions):
        self.actions = iter(actions)

    async def decide(self, prompt_context, tool_schemas, step, max_steps):
        name, args = next(self.actions)
        if name == "finish":
            return ReactDecision(thought="done", action="finish")
        assert name in {s["name"] for s in tool_schemas}
        return ReactDecision(
            thought="replay", action="tool", tool_name=name, tool_args=args
        )


async def check(root, work):
    report = []
    for (name, _, code, expected), pin in zip(
        CASES, ["networkx==3.4.2", "whoosh==2.7.4", "rank-bm25==0.2.2"], strict=True
    ):
        wd = work / name
        wd.mkdir()
        (wd / "task.py").write_text(code)
        session = EnvironmentSession(
            root, DockerSandboxRunner(wd, cpu_limit=0.5, memory_limit_mb=256)
        )
        tools = [tool(session) for tool in ENVIRONMENT_TOOLS]
        registry = ToolRegistry([*tools, RunInSandboxTool(session)])
        actions = [
            ("inspect_environment", {}),
            ("prepare_environment", {"packages": [pin]}),
        ]
        if name == "BM25":
            actions += [
                ("prepare_environment", {"packages": ["numpy==1.26.4"]}),
                ("install_dependencies", {"packages": [pin]}),
            ]
        command = "OPENBLAS_NUM_THREADS=1 python task.py"
        actions += [
            ("run_in_sandbox", {"command": command}),
            ("run_acceptance", {}),
            ("finish", {}),
        ]
        engine = ReactAgentEngine(
            Replay(actions),
            registry,
            MemoryService(InMemoryMemoryRepository()),
            InMemoryReactTraceRepository(),
            max_steps=len(actions),
            acceptance_command=command,
            keep_recent_steps=10,
        )
        trace = await engine.run(
            paper_title=name, workspace_path=str(wd), objective="Run tiny example"
        )
        state = trace.working_memory_snapshot
        steps = state["recent_steps"]
        assert trace.status == "COMPLETED", steps
        for record in steps:
            if name == "BM25" and record["step"] == 2:
                assert (
                    record["status"] == "error"
                    and "numpy" in record["observation"].lower()
                ), record
            else:
                assert record["status"] != "error", record
            if record["action_name"] in {"run_in_sandbox", "run_acceptance"}:
                assert expected in record["observation"], record
        report.append(
            dict(
                task=name,
                environment=state["environment"],
                steps=[
                    {
                        key: r[key]
                        for key in (
                            "action_name",
                            "action_args",
                            "status",
                            "observation",
                        )
                    }
                    for r in steps
                ],
                expected=expected,
            )
        )
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    image = subprocess.check_output(
        ["docker", "image", "inspect", "python:3.11", "--format", "{{.Id}}"],
        text=True,
        timeout=10,
    ).strip()
    catalog = dict(
        image_id=image, python_version="3.11", wheels=GRAPH | SEARCH | BM | NUMPY
    )
    path = root / "catalog.json"
    if not path.exists():
        with path.open("x") as stream:
            json.dump(catalog, stream, indent=2)
    elif json.loads(path.read_text()) != catalog:
        raise ValueError("Use a separate experiment root with the four demo wheels")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(check(root, Path(tmp))), indent=2))
