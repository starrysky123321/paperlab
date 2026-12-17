import asyncio
import hashlib
import json

import pytest
from fastapi import HTTPException

from module_agent.react.adapters.environment_tools import (
    ENVIRONMENT_TOOLS,
    EnvironmentSession,
)
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import SandboxRunOutput
from module_agent.react.api import router
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactDecision
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository


@pytest.fixture
def storage(tmp_path, monkeypatch):
    root = tmp_path / "env"
    wheels = root / "wheels"
    wheels.mkdir(parents=True)
    lock = {}
    for label in ["tiny-1", "tiny-2", "other-1", "broken-1"]:
        name = label + "-py3-none-any.whl"
        (wheels / name).write_text(label)
        lock[name] = hashlib.sha256(label.encode()).hexdigest()
    (root / "catalog.json").write_text(
        json.dumps(
            dict(image_id="sha256:" + "2" * 64, python_version="3.11", wheels=lock)
        )
    )
    monkeypatch.setattr(router.app_settings, "react_environment_root", root)

    async def run(self, command, timeout_seconds):
        if self.run_as_owner:
            if list((self.workspace_root / "wheels").glob("broken*")):
                return SandboxRunOutput(exit_code=1, stderr="dependency missing")
            (self.workspace_root / "site").mkdir()
            (self.workspace_root / "site/demo.py").write_text("ok")
        else:
            assert self.dependency_site and self.memory_limit_mb == 300
        return SandboxRunOutput(exit_code=0)

    monkeypatch.setattr(DockerSandboxRunner, "run", run)
    return root


def test_selection_and_rollback(storage, tmp_path):
    session = EnvironmentSession(storage, DockerSandboxRunner(tmp_path / "wd"))
    registry = ToolRegistry([tool(session) for tool in ENVIRONMENT_TOOLS])

    def select(*pins, replace=False):
        return asyncio.run(
            registry.dispatch(
                "prepare_environment" if replace else "install_dependencies",
                {"packages": list(pins)},
            )
        )

    assert select("Tiny==1", replace=True).success
    original = session.runner
    for pins in [
        (),
        ("broken==1",),
        ("unknown==1",),
        ("../file",),
        ("tiny==1", "tiny==2"),
    ]:
        assert not select(*pins).success
        assert session.runner is original
    assert not asyncio.run(
        registry.dispatch(
            "prepare_environment", dict(packages=["tiny==1"], image="other")
        )
    ).success
    assert select("other==1", "tiny==2").metadata["packages"] == ["other==1", "tiny==2"]
    assert not select("tiny==2").metadata["environment_changed"]
    assert select("tiny==1", replace=True).metadata["cache_hit"]
    assert session.snapshot()["packages"] == ["tiny==1"]
    assert (
        EnvironmentSession(
            storage, DockerSandboxRunner(tmp_path / "second")
        ).snapshot()["packages"]
        == []
    )


@pytest.mark.parametrize("mode", ["docker", "local"])
def test_workspace_isolation(storage, mode):
    with pytest.raises(HTTPException):
        asyncio.run(
            router.validate_workspace(
                router.ReproduceRequest(
                    paper_title="test", workspace_path=str(storage), sandbox_mode=mode
                )
            )
        )


@pytest.mark.parametrize(
    "mode,network,enabled",
    [("docker", "none", True), ("local", "none", False), ("docker", "bridge", False)],
)
def test_router_and_reverification(
    storage, tmp_path, monkeypatch, mode, network, enabled
):
    work = tmp_path / "task"
    work.mkdir()
    repo = InMemoryReactTraceRepository()
    monkeypatch.setattr(router, "SqlAlchemyReactTraceRepository", lambda _, owner_id: repo)
    actions = [
        ("prepare_environment", dict(packages=["tiny==1"])),
        ("run_acceptance", {}),
        ("install_dependencies", dict(packages=["tiny==2"])),
        ("finish", {}),
        ("run_acceptance", {}),
        ("finish", {}),
    ]
    observed = []

    class Planner:
        async def decide(self, context, schemas, step, max_steps):
            observed.append({s["name"] for s in schemas})
            if not enabled:
                return ReactDecision(action="abort", thought="skip")
            name, args = actions[step - 1]
            return ReactDecision(
                action="finish" if name == "finish" else "tool",
                tool_name=name,
                tool_args=args,
                thought="test",
            )

    request = router.ReproduceRequest(
        paper_title="test",
        workspace_path=str(work),
        sandbox_mode=mode,
        network_mode=network,
        memory_limit_mb=300,
        acceptance_command="python test.py",
        max_steps=6,
    )
    trace = asyncio.run(router._execute(request, Planner(), None, "example", "fixture"))
    assert ("prepare_environment" in observed[0]) == enabled
    if enabled:
        assert trace.steps_taken == 6 and trace.status == "COMPLETED"
        state = trace.working_memory_snapshot
        assert state["environment"]["packages"] == ["tiny==2"]
        assert "environment_changed" in state["recent_steps"][3]["observation"]
    else:
        assert "environment" not in trace.working_memory_snapshot
