import re
import shlex
from pathlib import Path
from typing import Any, ClassVar, Protocol
from pydantic import BaseModel
from module_agent.react.domain.tools import ToolResult
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.working_memory import WorkingMemory

ENV_FAULT_MARKERS: tuple[str, ...] = (
    'no space left on device',
    'docker daemon',
    'cannot connect to the docker',
    'permission denied while trying to connect to the docker',
    'is the docker daemon running',
    'no such image',
    'pull access denied',
    'container runtime',
    'sandbox unavailable',
    'docker executable',
    'cuda driver',
    'temporary failure in name resolution',
)

EMPTY_TEST_RUN_MARKERS: tuple[str, ...] = (
    'collected 0 items',
    'no tests ran',
    'ran 0 tests',
    '0 tests ran',
)


def detect_env_fault(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in ENV_FAULT_MARKERS)


def detect_timeout(stderr: str, exit_code: int) -> bool:
    return exit_code == 124 or 'command timed out.' in stderr.lower()


def _runner_family(command: str) -> str | None:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if not tokens:
        return None
    head = Path(tokens[0]).name.lower()
    if head in {'pytest', 'pytest.exe'}:
        return 'pytest'
    if head.startswith('python') and len(tokens) >= 3 and tokens[1] == '-m':
        if tokens[2] == 'pytest':
            return 'pytest'
        if tokens[2] == 'unittest':
            return 'unittest'
    return None


def evaluate_acceptance_output(
    command: str,
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    env_fault: bool,
    timed_out: bool,
) -> tuple[bool, str]:
    """Evaluate sandbox output strictly against non-empty acceptance criteria."""
    if env_fault:
        return False, 'env_fault'
    if timed_out:
        return False, 'timeout'
    if exit_code != 0:
        return False, f'exit_code:{exit_code}'

    combined = f'{stdout}\n{stderr}'
    lowered = combined.lower()
    if any(marker in lowered for marker in EMPTY_TEST_RUN_MARKERS):
        return False, 'empty_test_run'

    family = _runner_family(command)
    if family == 'pytest':
        if re.search(r'\b[1-9]\d*\s+(?:failed|errors?)\b', combined, re.IGNORECASE):
            return False, 'pytest_reported_failures'
        if not re.search(r'\b[1-9]\d*\s+passed\b', combined, re.IGNORECASE):
            return False, 'missing_pytest_pass_summary'
    elif family == 'unittest':
        has_ran = bool(re.search(r'\bRan\s+[1-9]\d*\s+test', combined))
        has_ok = bool(re.search(r'\bOK\b', combined))
        has_failed = bool(re.search(r'\bFAILED\b', combined))
        if not (has_ran and has_ok and not has_failed):
            return False, 'empty_or_invalid_unittest_run'
    return True, 'passed'


def _resolve_safe_path(workspace_root: Path, rel_path: str) -> Path:
    root = workspace_root.resolve()
    path = Path(rel_path)
    if path.is_absolute():
        raise ValueError('Absolute paths are not allowed')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('Path traversal outside workspace is forbidden')
    return resolved


def _invalidate_pycache(workspace_root: Path, path: Path) -> None:
    """Remove sibling bytecode cache for a modified Python file so re-verification reads fresh source."""
    if path.suffix != '.py':
        return
    root = workspace_root.resolve()
    pycache = path.parent / '__pycache__'
    if not pycache.is_dir() or pycache.is_symlink():
        return
    for cached in pycache.glob(f'{path.stem}.*.pyc'):
        if cached.is_symlink():
            continue
        try:
            if cached.resolve().is_relative_to(root):
                cached.unlink(missing_ok=True)
        except OSError:
            continue


class _Tool:
    name: ClassVar[str]
    input_schema: dict[str, Any] = {'type': 'object', 'properties': {}}
    def result(self, output: str, success: bool = True, **kwargs: Any) -> ToolResult:
        return ToolResult(tool_name=self.name, success=success, output=output, **kwargs)


class ListDirTool(_Tool):
    name, description = 'list_dir', 'List entries in a workspace directory.'
    input_schema = {'type': 'object', 'properties': {'path': {'type': 'string'}}}
    def __init__(self, workspace_root: Path, max_entries: int = 200):
        self.root, self.max_entries = Path(workspace_root), max_entries
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        path = _resolve_safe_path(self.root, args.get('path', '.'))
        entries = sorted(path.iterdir(), key=lambda p: p.name)
        return self.result('\n'.join(p.name + ('/' if p.is_dir() else '') for p in entries[:self.max_entries]) + ('\n[truncated]' if len(entries) > self.max_entries else ''))


class ReadFileTool(_Tool):
    name, description = 'read_file', 'Read a workspace file, optionally by line range.'
    input_schema = {'type': 'object', 'properties': {'path': {'type': 'string'}, 'start_line': {'type': 'integer'}, 'end_line': {'type': 'integer'}}, 'required': ['path']}
    def __init__(self, workspace_root: Path, max_chars: int = 8000):
        self.root, self.max_chars = Path(workspace_root), max_chars
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        path = _resolve_safe_path(self.root, args['path'])
        start, end = int(args.get('start_line', 1)), args.get('end_line')
        if start < 1 or (end is not None and int(end) < start): raise ValueError('Invalid line range')
        with path.open(encoding='utf-8') as f:
            import itertools
            content = ''.join(itertools.islice(f, start - 1, int(end) if end is not None else None))
        return self.result(content[:self.max_chars] + ('\n[truncated]' if len(content) > self.max_chars else ''))


class SearchCodeTool(_Tool):
    name, description = 'search_code', 'Search workspace text using a literal or regex.'
    input_schema = {'type': 'object', 'properties': {'query': {'type': 'string'}, 'regex': {'type': 'boolean'}, 'path': {'type': 'string'}}, 'required': ['query']}
    def __init__(self, workspace_root: Path, max_matches: int = 100):
        self.root, self.max_matches = Path(workspace_root), max_matches
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        base = _resolve_safe_path(self.root, args.get('path', '.'))
        pattern = re.compile(args['query'] if args.get('regex') else re.escape(args['query']))
        matches = []
        for path in sorted(base.rglob('*')) if base.is_dir() else [base]:
            if not path.is_file() or path.is_symlink(): continue
            try:
                _resolve_safe_path(self.root, str(path.relative_to(self.root.resolve())))
                with path.open(encoding='utf-8') as f:
                    for number, line in enumerate(f, 1):
                        if pattern.search(line):
                            matches.append(f'{path.relative_to(self.root.resolve())}:{number}: {line.rstrip()[:1000]}')
                            if len(matches) >= self.max_matches: return self.result('\n'.join(matches) + '\n[match limit reached]')
            except (OSError, UnicodeError, ValueError): continue
        return self.result('\n'.join(matches))


class EditFileTool(_Tool):
    name, description = 'edit_file', 'Replace one exact occurrence in a non-test workspace file.'
    input_schema = {'type': 'object', 'properties': {'path': {'type': 'string'}, 'target': {'type': 'string'}, 'replacement': {'type': 'string'}}, 'required': ['path', 'target', 'replacement']}
    def __init__(self, workspace_root: Path, frozen_patterns: tuple[str, ...] = ('tests/', 'test_', '_test.py')):
        self.root, self.frozen_patterns = Path(workspace_root), frozen_patterns
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        path = _resolve_safe_path(self.root, args['path'])
        relative = path.relative_to(self.root.resolve()).as_posix()
        raw = Path(args['path']).as_posix()
        if any(pattern in relative or pattern in raw for pattern in self.frozen_patterns):
            return self.result('', False, error='Anti-cheat: frozen test files cannot be edited')
        target, replacement = args['target'], args['replacement']
        content = path.read_text(encoding='utf-8')
        if not target or content.count(target) != 1: raise ValueError('Target must occur exactly once')
        path.write_text(content.replace(target, replacement, 1), encoding='utf-8')
        _invalidate_pycache(self.root, path)
        return self.result(f'Patched {relative}')


class WriteFileTool(_Tool):
    name, description = 'write_file', 'Create or overwrite a workspace file; existing frozen tests cannot be overwritten.'
    input_schema = {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}}, 'required': ['path', 'content']}
    def __init__(self, workspace_root: Path, frozen_patterns: tuple[str, ...] = ('tests/', 'test_', '_test.py')):
        self.root, self.frozen_patterns = Path(workspace_root), frozen_patterns
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        path = _resolve_safe_path(self.root, args['path'])
        relative = path.relative_to(self.root.resolve()).as_posix()
        raw = Path(args['path']).as_posix()
        if path.exists() and any(pattern in relative or pattern in raw for pattern in self.frozen_patterns):
            return self.result('', False, error='Anti-cheat: frozen test files cannot be edited')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args['content'], encoding='utf-8')
        _invalidate_pycache(self.root, path)
        return self.result(f'Wrote {relative}')


class SandboxRunOutput(BaseModel):
    stdout: str = ''
    stderr: str = ''
    exit_code: int


class SandboxCommandRunner(Protocol):
    async def run(self, command: str, timeout_seconds: int) -> SandboxRunOutput: ...


class RunInSandboxTool(_Tool):
    name, description = 'run_in_sandbox', 'Run an ordinary command in the configured sandbox.'
    input_schema = {'type': 'object', 'properties': {'command': {'type': 'string'}, 'timeout_seconds': {'type': 'integer'}}, 'required': ['command']}
    def __init__(self, runner: SandboxCommandRunner, max_chars: int = 8000, *, command_timeout_seconds: int = 60):
        self.runner, self.max_chars = runner, max_chars
        self.command_timeout_seconds = command_timeout_seconds
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        timeout = int(args.get('timeout_seconds', self.command_timeout_seconds))
        if not 1 <= timeout <= 3600: raise ValueError('Invalid timeout')
        command = args['command']
        try:
            result = await self.runner.run(command, timeout)
        except OSError as exc:
            msg = str(exc) or type(exc).__name__
            return self.result(
                f'Environment fault: {msg}',
                False,
                error=msg,
                metadata={'env_fault': True, 'exit_code': -1, 'timed_out': False},
            )
        output = f'stdout:\n{result.stdout[:self.max_chars]}\nstderr:\n{result.stderr[:self.max_chars]}\nexit_code: {result.exit_code}'
        fault = result.exit_code != 0 and detect_env_fault(result.stdout + '\n' + result.stderr)
        timed_out = detect_timeout(result.stderr, result.exit_code)
        return self.result(
            output,
            result.exit_code == 0 and not fault and not timed_out,
            metadata={
                'env_fault': fault,
                'exit_code': result.exit_code,
                'timed_out': timed_out,
            },
        )


class RunAcceptanceTool(_Tool):
    name, description = 'run_acceptance', 'Run the executor-configured trusted acceptance verification suite.'
    input_schema = {'type': 'object', 'properties': {'timeout_seconds': {'type': 'integer'}}}

    def __init__(
        self,
        runner: SandboxCommandRunner | None = None,
        acceptance_command: str | None = None,
        max_chars: int = 8000,
        *,
        command_timeout_seconds: int = 60,
    ):
        self.runner = runner
        self.acceptance_command = acceptance_command.strip() if isinstance(acceptance_command, str) and acceptance_command.strip() else None
        self.max_chars = max_chars
        self.command_timeout_seconds = command_timeout_seconds

    async def execute(self, args: dict[str, Any]) -> ToolResult:
        timeout = int(args.get('timeout_seconds', self.command_timeout_seconds))
        if not 1 <= timeout <= 3600:
            raise ValueError('Invalid timeout')
        if self.runner is None or not self.acceptance_command:
            return self.result(
                'No trusted acceptance verification criteria are configured or found in this workspace.',
                False,
                error='No trusted acceptance criteria',
                metadata={
                    'acceptance_available': False,
                    'acceptance_ok': False,
                    'acceptance_status': 'no_trusted_acceptance',
                    'env_fault': False,
                    'timed_out': False,
                },
            )
        try:
            result = await self.runner.run(self.acceptance_command, timeout)
        except OSError as exc:
            msg = str(exc) or type(exc).__name__
            return self.result(
                f'Environment fault: {msg}',
                False,
                error=msg,
                metadata={
                    'acceptance_available': True,
                    'acceptance_ok': False,
                    'acceptance_status': 'env_fault',
                    'env_fault': True,
                    'exit_code': -1,
                    'timed_out': False,
                },
            )
        output = f'stdout:\n{result.stdout[:self.max_chars]}\nstderr:\n{result.stderr[:self.max_chars]}\nexit_code: {result.exit_code}'
        fault = result.exit_code != 0 and detect_env_fault(result.stdout + '\n' + result.stderr)
        timed_out = detect_timeout(result.stderr, result.exit_code)
        acceptance_ok, acceptance_status = evaluate_acceptance_output(
            self.acceptance_command,
            result.stdout,
            result.stderr,
            result.exit_code,
            env_fault=fault,
            timed_out=timed_out,
        )
        return self.result(
            output,
            acceptance_ok,
            error=None if acceptance_ok else f'Acceptance verification failed ({acceptance_status})',
            metadata={
                'acceptance_available': True,
                'acceptance_ok': acceptance_ok,
                'acceptance_status': acceptance_status,
                'env_fault': fault,
                'exit_code': result.exit_code,
                'timed_out': timed_out,
            },
        )


class RecallMemoryTool(_Tool):
    name, description = 'recall_memory', 'Recall past verified fixes.'
    input_schema = {'type': 'object', 'properties': {'query': {'type': 'string'}, 'error_category': {'type': 'string'}, 'limit': {'type': 'integer'}}, 'required': ['query']}
    def __init__(self, memory_service: MemoryService): self.service = memory_service
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        entries = await self.service.recall_verified_episodes(
            query=args['query'],
            error_category=args.get('error_category'),
            limit=min(100, max(1, int(args.get('limit', 5)))),
        )
        return self.result('\n'.join(e.model_dump_json(exclude={'embedding'}) for e in entries if e.verified) or 'No verified fixes found.')


class PinFactTool(_Tool):
    name, description = 'pin_fact', 'Pin a concise fact in working memory.'
    input_schema = {'type': 'object', 'properties': {'fact': {'type': 'string'}}, 'required': ['fact']}
    def __init__(self, working_memory: WorkingMemory): self.memory = working_memory
    async def execute(self, args: dict[str, Any]) -> ToolResult:
        fact = args['fact'].strip()
        if not fact or len(fact) > 500: raise ValueError('Fact must contain 1–500 characters')
        if fact not in self.memory.pinned_facts: self.memory.pinned_facts.append(fact)
        return self.result('Fact pinned: ' + fact)
