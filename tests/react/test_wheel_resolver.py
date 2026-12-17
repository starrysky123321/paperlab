import asyncio
import hashlib
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from module_agent.react.adapters import wheel_resolver as resolver
from module_agent.react.adapters.environment_tools import EnvironmentSession
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import SandboxRunOutput
from module_agent.react.application.engine import JsonLlmReactPlanner

URL = "https://files.pythonhosted.org/packages/aa/bb/abc/demo-1-py3-none-any.whl"
DIGEST = hashlib.sha256(b"ok").hexdigest()


def wheel(url=URL):
    return resolver.Wheel(url=url, size=2, hashes={"sha256": DIGEST})


@pytest.mark.parametrize(
    "value",
    [
        "../foo",
        "file:///tmp/a",
        "--find-links=x",
        "demo @ https://example.org",
        "demo\nother",
        "demo; x",
        "git+https://example.org",
        "a==1 --index-url=foo",
    ],
)
def test_reject_non_registry_requirements(value):
    with pytest.raises(ValueError):
        resolver.requirement(value)


def test_normalized_range():
    assert resolver.requirement("Demo_Pkg>=1.2,<2") == ("demo-pkg", "demo-pkg>=1.2,<2")


@pytest.mark.parametrize(
    "url",
    [
        URL.replace("https:", "http:"),
        URL.replace("org", "org.example.com"),
        URL + "?x",
        URL.replace("abc", ".."),
        URL.replace(".whl", ".zip"),
    ],
)
def test_restrict_downloads(url):
    with pytest.raises(ValueError):
        _ = wheel(url).filename


@pytest.mark.parametrize("body,code", [(b"no", 200), (b"too big", 200), (b"ok", 302)])
def test_partial_download_is_discarded(tmp_path, body, code):
    async def check():
        async def response(request):
            return httpx.Response(code, stream=httpx.ByteStream(body))

        async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
            await resolver._fetch(client, tmp_path, wheel())

    with pytest.raises((ValueError, httpx.HTTPStatusError)):
        asyncio.run(check())
    assert not list(tmp_path.iterdir())


def test_lock_budget_and_metadata():
    a = resolver.Package(name="demo", version="1", wheels=[wheel()])
    b = resolver.Package(
        name="other", version="1", wheels=[wheel(URL.replace("demo", "other"))]
    )
    b.wheels[0].size = resolver.MAX_BYTES
    with pytest.raises(ValueError, match="32 MiB"):
        resolver.Lock(packages=[a, b]).validate_for({"demo": "demo"})
    with pytest.raises(ValueError, match="metadata"):
        resolver.Lock(packages=[a.model_copy(update={"version": "2"})]).validate_for(
            {"demo": "demo"}
        )


def test_online_selection_lock_and_cache(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    root.mkdir()
    (root / "catalog.json").write_text(
        json.dumps(
            dict(
                image_id="sha256:" + "a" * 64,
                python_version="3.11",
                resolve_pypi=True,
                wheels={},
            )
        )
    )
    toml = "".join(
        f'''[[packages]]
name="{name}"
version="1"
wheels=[{{ url="{URL.replace("demo", name)}", size=2, hashes={{sha256="{DIGEST}"}} }}]
'''
        for name in ("demo", "other")
    )
    compile_mock = AsyncMock(return_value=toml.encode())
    monkeypatch.setattr(resolver, "_compile", compile_mock)
    calls = []

    async def response(self, request, **kwargs):
        calls.append(request.url)
        return httpx.Response(200, request=request, stream=httpx.ByteStream(b"ok"))

    monkeypatch.setattr(httpx.AsyncClient, "send", response)

    async def install(self, command, timeout_seconds):
        site = self.workspace_root / "site"
        site.mkdir()
        (site / "demo.py").write_text("ok")
        return SandboxRunOutput(exit_code=0)

    monkeypatch.setattr(DockerSandboxRunner, "run", install)
    s = EnvironmentSession(root, DockerSandboxRunner(tmp_path / "wd"))
    cold = asyncio.run(s.select(["demo"], append=False))
    assert cold["packages"] == ["demo==1", "other==1"] and cold["downloaded_bytes"] == 4
    warm = asyncio.run(s.select(["demo"], append=False))
    assert warm["cache_hit"] and warm["downloaded_bytes"] == 0 and len(calls) == 2
    compile_mock.assert_awaited_once()
    compile_mock.side_effect = RuntimeError("conflict")
    with pytest.raises(RuntimeError, match="conflict"):
        asyncio.run(s.select(["third"], append=True))
    assert compile_mock.await_args.args[2] == ["demo", "third"]
    assert s.snapshot()["requested"] == ["demo"]


def test_format_diagnostic_excludes_input():
    planner = JsonLlmReactPlanner(
        AsyncMock(
            return_value='{"thought":"check","action":"tool","tool_args":"untrusted text"}'
        )
    )
    decision = asyncio.run(planner.decide("", [], 1, 8))
    assert "tool_args" in decision.thought and "untrusted text" not in decision.thought
