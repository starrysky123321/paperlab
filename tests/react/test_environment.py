import asyncio
import hashlib

import pytest

from module_agent.react.adapters.environment import EnvironmentManager
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import SandboxRunOutput

IMAGE = "sha256:" + "1" * 64
NAME = "demo-1-py3-none-any.whl"
LOCK = {NAME: hashlib.sha256(b"ok").hexdigest()}


@pytest.fixture
def manager(tmp_path):
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    (wheelhouse / NAME).write_bytes(b"ok")
    return EnvironmentManager(tmp_path / "cache", wheelhouse, IMAGE)


@pytest.fixture
def installs(monkeypatch):
    calls = []

    async def install(self, command, timeout):
        calls.append(self.build_docker_command(command))
        await asyncio.sleep(0.01)
        site = self.workspace_root / "site"
        site.mkdir()
        (site / "demo.py").write_text("ok")
        return SandboxRunOutput(stdout="", stderr="", exit_code=0)

    monkeypatch.setattr(DockerSandboxRunner, "run", install)
    return calls


def test_concurrent_build_reuse_and_repair(manager, installs, tmp_path):
    async def pair():
        return await asyncio.gather(manager.prepare(LOCK), manager.prepare(LOCK))

    a, b = asyncio.run(pair())
    assert a.cache_hit != b.cache_hit and a.site == b.site
    assert len(installs) == 1
    assert "--network=none" in installs[0] and "--pull=never" in installs[0]
    assert "--no-index" in installs[0][-1]
    args = a.runner(tmp_path / "work").build_docker_command("python task.py")
    assert IMAGE in args and f"{a.site}:/opt/deps:ro" in args
    assert "PYTHONPATH=/opt/deps" in args and "--network=none" in args
    for bad in [tmp_path, manager.cache / "other"]:
        with pytest.raises(ValueError):
            a.runner(bad)
    with pytest.raises(ValueError):
        DockerSandboxRunner(
            tmp_path / "work", dependency_site=a.site, network_mode="bridge"
        )
    (a.site / "demo.py").write_text("corrupt")
    restored = asyncio.run(manager.prepare(LOCK))
    assert not restored.cache_hit and (restored.site / "demo.py").read_text() == "ok"
    assert len(installs) == 2


def test_lock_order_image_and_content(manager, installs):
    name = "extra-1-py3-none-any.whl"
    (manager.wheelhouse / name).write_bytes(b"ok")
    extra = {name: LOCK[NAME]}
    first = asyncio.run(manager.prepare(LOCK | extra))
    second = asyncio.run(manager.prepare(extra | LOCK))
    assert first.environment_id == second.environment_id and second.cache_hit
    other = EnvironmentManager(manager.cache, manager.wheelhouse, "sha256:" + "2" * 64)
    assert (
        asyncio.run(other.prepare(LOCK | extra)).environment_id != first.environment_id
    )
    (manager.wheelhouse / name).write_bytes(b"new")
    changed = {name: hashlib.sha256(b"new").hexdigest()}
    assert (
        asyncio.run(manager.prepare(LOCK | changed)).environment_id
        != first.environment_id
    )


@pytest.mark.parametrize(
    "lock",
    [
        {},
        {"../bad.whl": "0" * 64},
        {NAME: "x"},
        {NAME: "0" * 64},
        {"absent.whl": "1" * 64},
    ],
)
def test_invalid_lock_never_installed(manager, installs, lock):
    with pytest.raises(ValueError):
        asyncio.run(manager.prepare(lock))
    assert not installs and not any(p.is_dir() for p in manager.cache.iterdir())


def test_failed_build_not_published(manager, monkeypatch):
    async def fail(self, command, timeout):
        (self.workspace_root / "site").mkdir()
        return SandboxRunOutput(stdout="", stderr="missing numpy", exit_code=1)

    monkeypatch.setattr(DockerSandboxRunner, "run", fail)
    with pytest.raises(RuntimeError, match="missing numpy"):
        asyncio.run(manager.prepare(LOCK))
    assert not any(p.is_dir() for p in manager.cache.iterdir())
