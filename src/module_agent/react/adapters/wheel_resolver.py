"""Opt-in PyPI resolution for Linux x86_64 CPython, separate from task execution."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import tomllib
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from module_agent.react.adapters.environment import _digest

PLATFORM = "x86_64-manylinux_2_17"
MAX_BYTES = 32 * 1024 * 1024
_REQUIREMENT = re.compile(
    r"([A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?)"
    r"((?:==|>=|<=|~=|!=|>|<)[a-zA-Z0-9_.+!]+(?:,(?:==|>=|<=|~=|!=|>|<)[a-zA-Z0-9_.+!]+)*)?"
)


def requirement(raw: str) -> tuple[str, str]:
    match = _REQUIREMENT.fullmatch(raw.strip()) if len(raw) <= 200 else None
    if not match:
        raise ValueError(
            "Expected a PyPI name with optional version constraints, without URLs, paths or flags"
        )
    name = re.sub(r"[-_.]+", "-", match[1].lower())
    return name, name + (match[2] or "")


class Wheel(BaseModel):
    url: str
    size: int = Field(gt=0, le=MAX_BYTES)
    hashes: dict[str, str]

    @property
    def filename(self) -> str:
        url = urlsplit(self.url)
        filename = url.path.split("/")[-1]
        if (
            url.scheme != "https"
            or url.netloc != "files.pythonhosted.org"
            or url.query
            or url.fragment
            or not re.fullmatch(
                r"/packages/[a-f0-9]+/[a-f0-9]+/[a-f0-9]+/[a-zA-Z0-9][a-zA-Z0-9_.+-]*\.whl",
                url.path,
            )
            or not re.fullmatch("[0-9a-f]{64}", self.hashes.get("sha256", ""))
        ):
            raise ValueError("Untrusted wheel URL or digest")
        return filename


class Package(BaseModel):
    name: str
    version: str
    wheels: list[Wheel] = Field(min_length=1, max_length=1)


class Lock(BaseModel):
    packages: list[Package] = Field(min_length=1, max_length=32)

    def validate_for(self, roots: dict[str, str]) -> None:
        seen = set()
        for p in self.packages:
            name, version, *_ = p.wheels[0].filename.split("-")
            if requirement(name)[0] != p.name or version != p.version or p.name in seen:
                raise ValueError("Package metadata does not match wheel")
            seen.add(p.name)
        if (
            not roots.keys() <= seen
            or sum(p.wheels[0].size for p in self.packages) > MAX_BYTES
        ):
            raise ValueError("Missing requested packages or wheel set exceeds 32 MiB")


async def _compile(base: Path, python: str, requirements: list[str]) -> bytes:
    if not re.fullmatch(r"3\.\d{1,2}(?:\.\d+)?", python):
        raise ValueError("Invalid Python version")
    with tempfile.TemporaryDirectory(dir=base) as work:
        proc = await asyncio.create_subprocess_exec(
            "uv",
            "pip",
            "compile",
            "--no-config",
            "--no-python-downloads",
            "--no-sources",
            "--python-version",
            python,
            "--python-platform",
            PLATFORM,
            "--only-binary",
            ":all:",
            "--default-index",
            "https://pypi.org/simple",
            "--format",
            "pylock.toml",
            "-",
            cwd=work,
            env={
                "PATH": os.environ["PATH"],
                "HOME": work,
                "UV_CACHE_DIR": str(base / "uv-cache"),
                "UV_HTTP_RETRIES": "1",
            },
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(("\n".join(requirements) + "\n").encode()), 45
            )
        except (TimeoutError, asyncio.CancelledError):
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(
                "uv resolution failed: " + err.decode(errors="replace")[-1600:]
            )
        return out


async def _fetch(client: httpx.AsyncClient, folder: Path, wheel: Wheel) -> int:
    dest = folder / wheel.filename
    digest = wheel.hashes["sha256"]
    if (
        dest.is_file()
        and not dest.is_symlink()
        and dest.stat().st_size == wheel.size
        and await asyncio.to_thread(_digest, dest) == digest
    ):
        return 0
    with tempfile.NamedTemporaryFile(dir=folder, delete_on_close=False) as f:
        h = hashlib.sha256()
        async with client.stream("GET", wheel.url) as response:
            response.raise_for_status()
            async for chunk in response.aiter_raw(65536):
                if f.tell() + len(chunk) > wheel.size:
                    raise ValueError("Oversized wheel")
                f.write(chunk)
                h.update(chunk)
        if f.tell() != wheel.size or h.hexdigest() != digest:
            raise ValueError("Wheel digest or size mismatch")
        f.close()
        os.replace(f.name, dest)
    return wheel.size


async def resolve(root: Path, python: str, requested: list[str]) -> tuple[Lock, int]:
    roots = dict(requirement(raw) for raw in requested)
    if not 1 <= len(roots) <= 32 or len(roots) != len(requested):
        raise ValueError("Expected 1 to 32 distinct packages")
    specs = sorted(roots.values())
    key = hashlib.sha256(json.dumps([PLATFORM, python, specs]).encode()).hexdigest()
    folder = root / "wheels"
    folder.mkdir(exist_ok=True)
    locks = root / "locks"
    locks.mkdir(exist_ok=True)
    target = locks / f"{key}.toml"
    async with asyncio.timeout(90):
        data = (
            target.read_bytes()
            if target.exists()
            else await _compile(root, python, specs)
        )
        lock = Lock.model_validate(tomllib.loads(data.decode()))
        lock.validate_for(roots)
        downloaded = 0
        async with httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=15
        ) as client:
            for package in lock.packages:
                downloaded += await _fetch(client, folder, package.wheels[0])
        with tempfile.NamedTemporaryFile(dir=locks, delete_on_close=False) as f:
            f.write(data)
            f.close()
            os.replace(f.name, target)
        return lock, downloaded
