import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from module_agent.react.api import router
from module_agent.react.application.experiment import (
    PROTOCOL,
    PIN,
    plan_experiment,
    distance,
)
from module_agent.react.application.engine import JsonLlmReactPlanner
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import SandboxRunOutput
from module_agent.react.domain.trace import ReactDecision

DRAFT = dict(supported=True, line=2, examples=[["kitten", "sitting"], ["", "a"]])


@pytest.fixture
def task(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "README.md").write_text("# Project\nLevenshtein edit distance.\n")
    root = tmp_path / "env"
    root.mkdir()
    (root / "catalog.json").write_text(
        json.dumps(
            dict(
                image_id="sha256:" + "a" * 64,
                python_version="3.11",
                wheels={"levenshtein-0.27.1-py3-none-any.whl": "1" * 64},
            )
        )
    )
    monkeypatch.setattr(router.app_settings, "react_environment_root", root)
    return work


@pytest.mark.parametrize(
    "override",
    [
        {"line": 1},
        {"line": 42},
        {"supported": False},
        {"examples": [["a", "b"]] * 2},
        {"threshold": 0},
    ],
)
def test_planner_cannot_override_protocol_or_invent_evidence(task, override):
    with pytest.raises(ValueError):
        asyncio.run(
            plan_experiment(
                task, "edit", AsyncMock(return_value=json.dumps(DRAFT | override))
            )
        )


def test_plan_commits_hidden_set_without_leaking_seed(task):
    plan = asyncio.run(
        plan_experiment(task, "edit", AsyncMock(return_value=json.dumps(DRAFT)))
    )
    assert plan.proposal.quote == "Levenshtein edit distance."
    assert "seed" not in plan.public() and "inputs_sha256" in plan.public()
    assert plan.public() == plan.public()
    assert distance("kitten", "sitting") == 3 and distance("ab", "ba") == 2
    assert distance("", "ab") == 2 and distance("猫", "猫犬") == 1


@pytest.mark.parametrize(
    "options",
    [
        dict(sandbox_mode="local"),
        dict(network_mode="bridge"),
        dict(acceptance_command="true"),
        dict(expected_artifacts=["old"]),
    ],
)
def test_conflicting_protocol_configuration(task, options):
    with pytest.raises(ValueError):
        router.ReproduceRequest(
            paper_title="demo", experiment_protocol=PROTOCOL, **options
        ).check_protocol()


@pytest.mark.parametrize(
    "mode", ["correct", "wrong", "shape", "boolean", "timeout", "symlink", "bad_json"]
)
def test_react_replay(task, monkeypatch, mode):
    (task / "debug.json").write_text("secret")
    script = task / "reproduce.py"
    if mode == "symlink":
        script.symlink_to(task / "debug.json")
    else:
        script.write_text("print('submission')")
    repository = InMemoryReactTraceRepository()
    monkeypatch.setattr(router, "SqlAlchemyReactTraceRepository", lambda _, owner_id: repository)
    monkeypatch.setattr(
        router,
        "build_llm_react_planner",
        lambda **kw: JsonLlmReactPlanner(AsyncMock(return_value=json.dumps(DRAFT))),
    )
    from module_agent.react.adapters.environment import (
        EnvironmentManager,
        PreparedEnvironment,
    )

    async def prepare(self, lock):
        site = self.cache / "key" / "site"
        site.mkdir(parents=True, exist_ok=True)
        return PreparedEnvironment("key", self.image_id, site, True)

    monkeypatch.setattr(EnvironmentManager, "prepare", prepare)

    async def run(self, command, timeout_seconds):
        if self.workspace_root == task:
            return SandboxRunOutput(exit_code=0, stdout="[3,1]")
        assert self.read_only_workspace
        args = self.build_docker_command(command)
        assert (
            f"{self.workspace_root}:/workspace:ro" in args and "--network=none" in args
        )
        assert sorted(p.name for p in self.workspace_root.iterdir()) == [
            "input.json",
            "reproduce.py",
        ]
        pairs = json.loads((self.workspace_root / "input.json").read_text())
        assert len(pairs) == 32
        values = [distance(a, b) for a, b in pairs]
        if mode == "wrong":
            values[0] += 1
        if mode == "shape":
            values = [3, 1]
        if mode == "boolean":
            values[values.index(0)] = False
        return SandboxRunOutput(
            exit_code=124 if mode == "timeout" else 0,
            stdout="oops" if mode == "bad_json" else json.dumps(values),
        )

    monkeypatch.setattr(DockerSandboxRunner, "run", run)

    class Planner:
        async def decide(self, context, schemas, step, max_steps):
            if step == 1:
                return ReactDecision(
                    thought="prepare",
                    action="tool",
                    tool_name="prepare_environment",
                    tool_args={"packages": [PIN]},
                )
            if step == 2:
                return ReactDecision(
                    thought="check", action="tool", tool_name="run_acceptance"
                )
            return ReactDecision(
                thought="done", action="finish", final_summary="paper reproduced"
            )

    request = router.ReproduceRequest(
        paper_title="edit",
        experiment_protocol=PROTOCOL,
        workspace_path=str(task),
        max_steps=3,
    )
    trace = asyncio.run(router._execute(request, Planner(), None, "sample", "fixture"))
    report = trace.working_memory_snapshot["experiment"]
    assert trace.status == ("COMPLETED" if mode == "correct" else "FAILED")
    assert trace.working_memory_snapshot["verification"]["objective_verified"] == (
        mode == "correct"
    )
    assert (
        report["paper_reproduced"] is False
        and trace.final_summary != "paper reproduced"
    )
    assert report["status"] == ("passed" if mode == "correct" else "failed")
    assert not list((task.parent / "env").glob("replay-*"))
