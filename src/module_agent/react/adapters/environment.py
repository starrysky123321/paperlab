"""Offline CPU environments for a local Linux Docker worker."""

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner

_INSTALL = (
    "python -I -m pip --isolated install --no-index --only-binary=:all: "
    "--ignore-installed --no-cache-dir --no-compile --target=/workspace/site /workspace/wheels/*.whl"
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tree_digest(site: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(site.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in installed environment")
        if path.is_file():
            h.update(
                os.fsencode(path.relative_to(site)) + b"\0" + _digest(path).encode()
            )
    return h.hexdigest()


@dataclass(frozen=True)
class PreparedEnvironment:
    environment_id: str
    image_id: str
    site: Path
    cache_hit: bool

    def runner(
        self,
        workspace: Path,
        *,
        cpu_limit: float = 0.5,
        memory_limit_mb: int = 256,
        command_timeout_seconds: int = 60,
    ) -> DockerSandboxRunner:
        cache = self.site.parent.parent
        workspace = workspace.resolve()
        if workspace.is_relative_to(cache) or cache.is_relative_to(workspace):
            raise ValueError("Keep the environment cache outside the workspace")
        return DockerSandboxRunner(
            workspace,
            image=self.image_id,
            dependency_site=self.site,
            cpu_limit=cpu_limit,
            memory_limit_mb=memory_limit_mb,
            command_timeout_seconds=command_timeout_seconds,
        )


class EnvironmentManager:
    """Both roots and the wheel lock are worker-controlled, outside task workspaces."""

    def __init__(self, cache: Path, wheelhouse: Path, image_id: str):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise ValueError("Pin a local Docker image ID")
        self.image_id = image_id
        self.cache = cache.resolve()
        self.wheelhouse = wheelhouse.resolve()
        self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _spec(self, wheels: Mapping[str, str]) -> str:
        if not wheels:
            raise ValueError("Empty wheel lock")
        for name, digest in wheels.items():
            if not re.fullmatch(
                r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*\.whl", name
            ) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid wheel lock")
        return json.dumps(
            dict(image=self.image_id, wheels=dict(wheels), install=_INSTALL),
            sort_keys=True,
        )

    def _stage(self, folder: Path, wheels: dict[str, str]) -> None:
        folder.mkdir()
        for name, expected in wheels.items():
            source = self.wheelhouse / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Missing or invalid wheel: {name}")
            target = folder / name
            shutil.copyfile(source, target)
            if _digest(target) != expected:
                raise ValueError(f"Wheel digest mismatch: {name}")

    @staticmethod
    def _valid(entry: Path, spec: str) -> bool:
        try:
            manifest = json.loads((entry / "manifest.json").read_text())
            site = entry / "site"
            return (
                isinstance(manifest, dict)
                and manifest.get("spec") == spec
                and site.is_dir()
                and not site.is_symlink()
                and manifest.get("digest") == _tree_digest(site)
            )
        except (OSError, ValueError):
            return False

    async def prepare(self, wheels: Mapping[str, str]) -> PreparedEnvironment:
        import fcntl

        locked = dict(wheels)
        spec = self._spec(locked)
        key = hashlib.sha256(spec.encode()).hexdigest()
        entry = self.cache / key
        # Share a lock across worker processes without blocking the event loop.
        with (self.cache / f"{key}.lock").open("a") as lock:
            async with asyncio.timeout(90):
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(0.05)
            hit = await asyncio.to_thread(self._valid, entry, spec)
            if not hit:
                with tempfile.TemporaryDirectory(
                    dir=self.cache, prefix=f".build-{key}-"
                ) as tmp:
                    work = Path(tmp)
                    await asyncio.to_thread(self._stage, work / "wheels", locked)
                    installer = DockerSandboxRunner(
                        work,
                        image=self.image_id,
                        cpu_limit=0.5,
                        memory_limit_mb=256,
                        run_as_owner=True,
                    )
                    result = await installer.run(_INSTALL, 60)
                    if result.exit_code:
                        raise RuntimeError(
                            f"Offline installation failed ({result.exit_code}): {result.stderr[-2000:]}"
                        )
                    site = work / "site"
                    if not site.is_dir() or not any(site.iterdir()):
                        raise RuntimeError("Installer produced no packages")
                    digest = await asyncio.to_thread(_tree_digest, site)
                    shutil.rmtree(work / "wheels")
                    (work / "manifest.json").write_text(
                        json.dumps(dict(spec=spec, digest=digest))
                    )
                    if entry.exists():
                        shutil.rmtree(entry)
                    work.rename(entry)
            return PreparedEnvironment(key, self.image_id, entry / "site", hit)
