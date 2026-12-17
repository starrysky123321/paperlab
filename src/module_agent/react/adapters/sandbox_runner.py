"""Bounded local command execution for ReAct verification."""
import asyncio
import os
import signal
from pathlib import Path

from module_agent.react.adapters.tools import SandboxRunOutput


class LocalSubprocessSandboxRunner:
    """Run shell commands in the workspace; this is not an isolation boundary."""

    def __init__(self, workspace_root: Path, max_output_bytes: int = 65536, *, command_timeout_seconds: int = 60):
        self.workspace_root = Path(workspace_root)
        self.max_output_bytes = max_output_bytes
        self.command_timeout_seconds = command_timeout_seconds

    async def run(self, command: str, timeout_seconds: int) -> SandboxRunOutput:
        if timeout_seconds < 1:
            raise ValueError('timeout_seconds must be positive')
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
        process = await asyncio.create_subprocess_shell(
            command, cwd=self.workspace_root, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, start_new_session=True, env=env,
        )

        async def collect(stream):
            chunks = bytearray()
            while chunk := await stream.read(8192):
                chunks.extend(chunk[:max(0, self.max_output_bytes - len(chunks))])
            return bytes(chunks).decode('utf-8', errors='replace')

        async def finish():
            stdout, stderr = await asyncio.gather(collect(process.stdout), collect(process.stderr))
            return stdout, stderr, await process.wait()

        task = asyncio.create_task(finish())
        try:
            stdout, stderr, exit_code = await asyncio.wait_for(asyncio.shield(task), min(timeout_seconds, self.command_timeout_seconds))
        except (TimeoutError, asyncio.CancelledError) as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr, _ = await task
            if isinstance(exc, asyncio.CancelledError):
                raise
            return SandboxRunOutput(stdout=stdout, stderr=stderr + '\nCommand timed out.', exit_code=124)
        return SandboxRunOutput(stdout=stdout, stderr=stderr, exit_code=exit_code)


class DockerSandboxRunner(LocalSubprocessSandboxRunner):
    """Run commands in a resource-limited container with frozen tests."""

    def __init__(self, workspace_root: Path, *, image: str = 'python:3.11',
                 network_mode: str = 'none', cpu_limit: float = 1.0, memory_limit_mb: int = 1024,
                 command_timeout_seconds: int = 60, docker_executable: str = 'docker',
                 max_output_bytes: int = 65536, dependency_site: Path | None = None,
                 run_as_owner: bool = False):
        super().__init__(workspace_root, max_output_bytes, command_timeout_seconds=command_timeout_seconds)
        self.workspace_root = self.workspace_root.resolve()
        self.run_as_owner = run_as_owner
        self.read_only_workspace = False
        self.dependency_site = None
        if dependency_site is not None:
            site = dependency_site.resolve(strict=True)
            if network_mode != 'none' or not site.is_dir() or ':' in str(site):
                raise ValueError('Managed dependencies require an offline runner and a valid directory')
            if site.is_relative_to(self.workspace_root) or self.workspace_root.is_relative_to(site):
                raise ValueError('Keep the environment cache outside the workspace')
            self.dependency_site = site
        self.image, self.network, self.docker_executable = image, network_mode, docker_executable
        self.cpu_limit, self.memory_limit_mb = cpu_limit, memory_limit_mb

    def build_docker_command(self, command: str) -> list[str]:
        args = [self.docker_executable, 'run', '--rm', '--read-only',
                f'--network={self.network}', '--cap-drop=ALL',
                '--security-opt=no-new-privileges', '--pids-limit=128',
                f'--memory={self.memory_limit_mb}m', f'--cpus={self.cpu_limit:g}', '--tmpfs',
                '/tmp:rw,noexec,nosuid,size=256m', '-v',
                f'{self.workspace_root}:/workspace:{"ro" if self.read_only_workspace else "rw"}', '-w', '/workspace',
                '--env', 'HOME=/tmp', '--env', 'PYTHONDONTWRITEBYTECODE=1']
        if self.run_as_owner or self.dependency_site is not None:
            args.append('--pull=never')
        if self.run_as_owner:
            args.extend(['--user', f'{os.getuid()}:{os.getgid()}'])
        if self.dependency_site is not None:
            args.extend(['-v', f'{self.dependency_site}:/opt/deps:ro',
                         '--env', 'PYTHONPATH=/opt/deps'])
        tests = self.workspace_root / 'tests'
        if tests.is_dir():
            args.extend(['-v', f'{tests}:/workspace/tests:ro'])
        return args + [self.image, '/bin/sh', '-c', command]

    async def run(self, command: str, timeout_seconds: int) -> SandboxRunOutput:
        if timeout_seconds < 1:
            raise ValueError('timeout_seconds must be positive')
        from uuid import uuid4

        name = f'react-{uuid4().hex}'
        args = self.build_docker_command(command)
        args[3:3] = ['--name', name]
        process = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )

        async def collect(stream):
            output = bytearray()
            while chunk := await stream.read(8192):
                output.extend(chunk[:max(0, self.max_output_bytes - len(output))])
            return output.decode('utf-8', errors='replace')

        async def finish():
            stdout, stderr = await asyncio.gather(collect(process.stdout), collect(process.stderr))
            return stdout, stderr, await process.wait()

        task = asyncio.create_task(finish())
        try:
            stdout, stderr, code = await asyncio.wait_for(asyncio.shield(task), min(timeout_seconds, self.command_timeout_seconds))
        except (TimeoutError, asyncio.CancelledError) as exc:
            cleanup = await asyncio.create_subprocess_exec(
                self.docker_executable, 'rm', '--force', name,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            await cleanup.wait()
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            stdout, stderr, _ = await task
            if isinstance(exc, asyncio.CancelledError):
                raise
            return SandboxRunOutput(stdout=stdout, stderr=stderr + '\nCommand timed out.', exit_code=124)
        return SandboxRunOutput(stdout=stdout, stderr=stderr, exit_code=code)
