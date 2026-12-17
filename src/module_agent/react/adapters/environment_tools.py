"""Task-local environment selection over a worker-owned offline catalog."""

import json
import httpx
import re
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from module_agent.react.adapters.environment import EnvironmentManager
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import SandboxRunOutput, _Tool
from module_agent.react.domain.tools import ToolResult
from module_agent.react.adapters.wheel_resolver import requirement, resolve


class Limits(TypedDict):
    cpu_limit: float
    memory_limit_mb: int
    command_timeout_seconds: int


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str
    python_version: str
    wheels: dict[str, str]
    resolve_pypi: bool = Field(default=False, strict=True)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    packages: list[str] = Field(min_length=1, max_length=32)


def _normalize(package: str) -> str:
    name, _, version = package.partition("==")
    return re.sub(r"[-_.]+", "-", name.lower()) + "==" + version


class EnvironmentSession:
    """One per task. Both ordinary commands and acceptance retain this same handle."""

    def __init__(self, root: Path, base: DockerSandboxRunner):
        root = root.resolve()
        workspace = base.workspace_root
        if root.is_relative_to(workspace) or workspace.is_relative_to(root):
            raise ValueError("Environment storage must be outside the workspace")
        if base.network != "none":
            raise ValueError("Managed environments require offline Docker")
        self.catalog = Catalog.model_validate_json((root / "catalog.json").read_bytes())
        self.root = root
        self.requested: dict[str, str] = {}
        self.wheel_lock: dict[str, str] = {}
        if not self.catalog.resolve_pypi and not self.catalog.wheels:
            raise ValueError("Empty offline catalog")
        if self.catalog.resolve_pypi and self.catalog.wheels:
            raise ValueError(
                "Use separate roots for online resolution and offline catalog"
            )
        self.manager = EnvironmentManager(
            root / "cache", root / "wheels", self.catalog.image_id
        )
        self.available: dict[str, str] = {}
        for filename in self.catalog.wheels:
            name, version, *_ = filename.split("-")
            package = _normalize(f"{name}=={version}")
            if package in self.available:
                raise ValueError(f"Duplicate wheel for {package}")
            self.available[package] = filename
        self.workspace = workspace
        self.limits: Limits = Limits(
            cpu_limit=base.cpu_limit,
            memory_limit_mb=base.memory_limit_mb,
            command_timeout_seconds=base.command_timeout_seconds,
        )
        self.runner = DockerSandboxRunner(
            workspace, image=self.catalog.image_id, **self.limits
        )
        self.selected: dict[str, str] = {}
        self.environment_id: str | None = None

    async def run(self, command: str, timeout_seconds: int) -> SandboxRunOutput:
        return await self.runner.run(command, timeout_seconds)

    def snapshot(self) -> dict[str, Any]:
        return dict(
            environment_id=self.environment_id,
            image_id=self.catalog.image_id,
            python_version=self.catalog.python_version,
            packages=sorted(self.selected.values()),
            resolve_pypi=self.catalog.resolve_pypi,
            requested=sorted(self.requested.values()),
            **self.limits,
        )

    async def select(self, packages: list[str], *, append: bool) -> dict[str, Any]:
        requested: dict[str, str] = {}
        for raw in packages:
            name, pin = requirement(raw)
            if not self.catalog.resolve_pypi and pin not in self.available:
                raise ValueError(
                    f"Unavailable package: {raw[:120]}. Use inspect_environment for exact pins."
                )
            if name in requested and requested[name] != pin:
                raise ValueError(f"Conflicting versions of {name}")
            requested[name] = pin
        roots = self.requested | requested if append else requested
        downloaded = 0
        if self.catalog.resolve_pypi:
            resolved, downloaded = await resolve(
                self.root, self.catalog.python_version, list(roots.values())
            )
            selection = {p.name: f"{p.name}=={p.version}" for p in resolved.packages}
            lock = {
                p.wheels[0].filename: p.wheels[0].hashes["sha256"]
                for p in resolved.packages
            }
        else:
            selection = roots
            lock = {
                self.available[p]: self.catalog.wheels[self.available[p]]
                for p in selection.values()
            }
        prepared = await self.manager.prepare(lock)
        runner = prepared.runner(self.workspace, **self.limits)
        changed = self.environment_id != prepared.environment_id
        self.wheel_lock = dict(lock)
        self.requested = roots
        self.runner, self.selected, self.environment_id = (
            runner,
            selection,
            prepared.environment_id,
        )
        return dict(
            **self.snapshot(),
            downloaded_bytes=downloaded,
            cache_hit=prepared.cache_hit,
            environment_changed=changed,
        )


class InspectEnvironmentTool(_Tool):
    name = "inspect_environment"
    description = "Inspect limits, active packages, offline pins and whether PyPI resolution is enabled."
    input_schema = {"type": "object", "properties": {}, "additionalProperties": False}

    def __init__(self, session: EnvironmentSession):
        self.session = session

    async def execute(self, args: dict[str, Any]) -> ToolResult:
        if args:
            raise ValueError("inspect_environment takes no arguments")
        return self.result(
            json.dumps(
                dict(
                    **self.session.snapshot(), available=sorted(self.session.available)
                )
            )
        )


class PrepareEnvironmentTool(_Tool):
    name = "prepare_environment"
    description = "Replace direct requirements. When resolve_pypi is true use package names or constraints and dependencies resolve automatically. Otherwise include every exact catalog pin. Recheck after changes."
    input_schema = Selection.model_json_schema()
    append = False

    def __init__(self, session: EnvironmentSession):
        self.session = session

    async def execute(self, args: dict[str, Any]) -> ToolResult:
        selection = Selection.model_validate(args)
        try:
            data = await self.session.select(selection.packages, append=self.append)
        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
            return self.result(
                json.dumps(self.session.snapshot()),
                False,
                error=f"Environment unchanged: {str(exc)[:2000] or type(exc).__name__}",
            )
        return self.result(json.dumps(data), metadata=data)


class InstallDependenciesTool(PrepareEnvironmentTool):
    name = "install_dependencies"
    description = "Add or update direct requirements, keeping other direct requirements. Failed builds leave the current environment unchanged."
    append = True


ENVIRONMENT_TOOLS = (
    InspectEnvironmentTool,
    PrepareEnvironmentTool,
    InstallDependenciesTool,
)
