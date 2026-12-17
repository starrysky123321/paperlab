from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository
from module_agent.react.adapters.sandbox_runner import LocalSubprocessSandboxRunner
from module_agent.react.adapters.tools import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    RecallMemoryTool,
    RunInSandboxTool,
    SandboxRunOutput,
    SearchCodeTool,
    WriteFileTool,
)
from module_agent.react.application.engine import ReactAgentEngine
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactDecision


@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


class ScriptedPlanner:
    def __init__(self, decisions: list[ReactDecision]) -> None:
        self._decisions = iter(decisions)

    async def decide(
        self,
        prompt_context: str,
        tool_schemas: list[dict[str, Any]],
        step: int,
        max_steps: int,
    ) -> ReactDecision:
        del prompt_context, tool_schemas, step, max_steps
        return next(self._decisions)


def tool_call(name: str, **args: Any) -> ReactDecision:
    return ReactDecision(thought=f'Call {name}', action='tool', tool_name=name, tool_args=args)


def finish_call(
    *,
    summary: str = 'Done',
    root_cause: str | None = 'value() returned wrong integer',
    fix_strategy: str | None = 'return 1 in value()',
) -> ReactDecision:
    return ReactDecision(
        thought='Attempt finish',
        action='finish',
        final_summary=summary,
        root_cause=root_cause,
        fix_strategy=fix_strategy,
    )


def abort_call(summary: str = 'Aborted') -> ReactDecision:
    return ReactDecision(thought='Abort', action='abort', final_summary=summary)


class CountingScriptedRunner:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls = 0
        self.commands: list[str] = []

    async def run(self, command: str, timeout_seconds: int) -> SandboxRunOutput:
        self.calls += 1
        self.commands.append(command)
        return await self._handler(command, timeout_seconds)


class LocalPytestRunner(LocalSubprocessSandboxRunner):
    """Real LocalSubprocessSandboxRunner using the active Python interpreter for pytest commands."""

    def __init__(self, workspace_root: Path) -> None:
        super().__init__(workspace_root, command_timeout_seconds=30)
        self.calls = 0
        self.commands: list[str] = []

    async def run(self, command: str, timeout_seconds: int) -> SandboxRunOutput:
        import sys

        self.calls += 1
        self.commands.append(command)
        if command.startswith('python -m '):
            command = f'{sys.executable} {command[len("python "):]}'
        return await super().run(command, timeout_seconds)


def build_registry(root: Path, runner: Any, memory: MemoryService) -> ToolRegistry:
    return ToolRegistry(
        [
            ListDirTool(root),
            ReadFileTool(root),
            SearchCodeTool(root),
            EditFileTool(root),
            WriteFileTool(root),
            RunInSandboxTool(runner),
            RecallMemoryTool(memory),
        ]
    )


def setup_sample_repo(root: Path, *, initial_value: int = 0, extra_smoke: bool = False) -> None:
    (root / 'sample.py').write_text(f'def value():\n    return {initial_value}\n', encoding='utf-8')
    (root / 'tests').mkdir(exist_ok=True)
    (root / 'tests' / 'test_sample.py').write_text(
        'import sample\n\ndef test_value():\n    assert sample.value() == 1\n',
        encoding='utf-8',
    )
    if extra_smoke:
        (root / 'tests' / 'test_smoke.py').write_text(
            'def test_smoke():\n    assert True\n',
            encoding='utf-8',
        )





async def sample_value_verifier(root: Path) -> bool:
    return 'return 1' in (root / 'sample.py').read_text(encoding='utf-8')


@pytest.mark.anyio
async def test_normal_acceptance_with_workspace_tests_and_memory(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    # Ordinary run_in_sandbox pytest execution alone must NOT self-upgrade to verified; run_acceptance is required.
    planner = ScriptedPlanner(
        [
            tool_call('list_dir'),
            tool_call('read_file', path='sample.py'),
            tool_call('run_in_sandbox', command='python -m pytest -q tests/test_sample.py'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_in_sandbox', command='python -m pytest -q tests/test_sample.py'),
            finish_call(),
            tool_call('run_acceptance'),
            finish_call(),
        ]
    )
    trace = await ReactAgentEngine(
        planner, registry, memory, repo, final_verifier=sample_value_verifier
    ).run(
        paper_title='Paper', workspace_path=str(tmp_path), objective='Fix value()'
    )
    assert trace.status == 'COMPLETED'
    assert trace.steps_taken == 8
    assert runner.calls == 3
    assert 'Cannot finish' in trace.working_memory_snapshot['recent_steps'][-3]['observation']
    assert trace.working_memory_snapshot['verification']['objective_verified'] is True
    # Only run_in_sandbox failed (not trusted run_acceptance), so verified repair memory must NOT be written.
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    v = trace.working_memory_snapshot['verification']
    assert v['verified'] is True
    assert v['objective_verified'] is True
    assert v['evidence_level'] == 'objective_verified'
    assert v['acceptance_source'] == 'workspace_tests'
    assert v['acceptance_calls'] == 1


@pytest.mark.anyio
async def test_normal_acceptance_via_executor_run_acceptance_tool(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    planner = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            finish_call(),
        ]
    )
    trace = await ReactAgentEngine(
        planner, registry, memory, repo, final_verifier=sample_value_verifier
    ).run(
        paper_title='Paper', workspace_path=str(tmp_path), objective='Fix value()'
    )
    assert trace.status == 'COMPLETED'
    assert runner.calls == 2
    assert 'tests/test_sample.py' in runner.commands[1]
    assert trace.working_memory_snapshot['verification']['objective_verified'] is True
    assert trace.episode_memory_id is not None


@pytest.mark.anyio
async def test_finish_without_verification_rejected_and_no_memory(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    planner = ScriptedPlanner(
        [
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            finish_call(),
            abort_call(),
        ]
    )
    trace = await ReactAgentEngine(planner, registry, memory, repo).run(
        paper_title='Paper', workspace_path=str(tmp_path), objective='Fix value()'
    )
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    assert runner.calls == 0
    assert trace.working_memory_snapshot['verification']['verified'] is False


@pytest.mark.anyio
@pytest.mark.parametrize(
    'cmd',
    [
        'echo ok',
        'echo pytest 1 passed',
        'python -c "print(\'1 passed in 0.01s\')"',
        'python -m pytest -q tests/test_sample.py || true',
        'python -m pytest -q tests/test_sample.py && echo ok',
        'python -m pytest -k smoke -q tests/test_sample.py',
        'python -m pytest -q tests/test_smoke.py',
    ],
)
async def test_unrelated_commands_and_pytest_tricks_rejected(tmp_path: Path, cmd: str) -> None:
    setup_sample_repo(tmp_path, initial_value=0, extra_smoke=True)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    planner = ScriptedPlanner(
        [
            tool_call('run_in_sandbox', command=cmd),
            finish_call(),
            abort_call(),
        ]
    )
    trace = await ReactAgentEngine(planner, registry, memory, repo).run(
        paper_title='Paper', workspace_path=str(tmp_path), objective='Fix value()'
    )
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    assert trace.working_memory_snapshot['verification']['acceptance_calls'] == 0
    assert runner.calls == 1


@pytest.mark.anyio
async def test_write_file_after_verify_invalidates_and_blocks_finish(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    planner = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('write_file', path='sample.py', content='def value():\n    return 0\n'),
            finish_call(),
            abort_call(),
        ]
    )
    trace = await ReactAgentEngine(planner, registry, memory, repo).run(
        paper_title='Paper', workspace_path=str(tmp_path), objective='Fix value()'
    )
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    assert runner.calls == 1
    assert trace.working_memory_snapshot['verification']['invalidation_reason'] == 'workspace_modified:write_file'


@pytest.mark.anyio
async def test_edit_file_after_verify_invalidates_and_blocks_finish(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    planner = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 1', replacement='return 0'),
            finish_call(),
            abort_call(),
        ]
    )
    trace = await ReactAgentEngine(planner, registry, memory, repo).run(
        paper_title='Paper', workspace_path=str(tmp_path), objective='Fix value()'
    )
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    assert runner.calls == 1
    assert trace.working_memory_snapshot['verification']['invalidation_reason'] == 'workspace_modified:edit_file'


@pytest.mark.anyio
async def test_reverify_after_edit_succeeds_and_fails(tmp_path: Path) -> None:
    pos_dir = tmp_path / 'pos'
    pos_dir.mkdir()
    setup_sample_repo(pos_dir, initial_value=0)
    memory_pos = MemoryService(InMemoryMemoryRepository())
    runner_pos = LocalPytestRunner(pos_dir)
    planner_pos = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            tool_call('write_file', path='helper.py', content='X = 1\n'),
            tool_call('run_acceptance'),
            finish_call(),
        ]
    )
    trace_pos = await ReactAgentEngine(
        planner_pos,
        build_registry(pos_dir, runner_pos, memory_pos),
        memory_pos,
        InMemoryReactTraceRepository(),
        final_verifier=sample_value_verifier,
    ).run(paper_title='P', workspace_path=str(pos_dir), objective='O')
    assert trace_pos.status == 'COMPLETED'
    assert trace_pos.episode_memory_id is not None
    assert runner_pos.calls == 3

    neg_dir = tmp_path / 'neg'
    neg_dir.mkdir()
    setup_sample_repo(neg_dir, initial_value=0)
    memory_neg = MemoryService(InMemoryMemoryRepository())
    runner_neg = LocalPytestRunner(neg_dir)
    planner_neg = ScriptedPlanner(
        [
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            tool_call('write_file', path='sample.py', content='def value():\n    return 2\n'),
            tool_call('run_acceptance'),
            finish_call(),
            abort_call(),
        ]
    )
    trace_neg = await ReactAgentEngine(
        planner_neg, build_registry(neg_dir, runner_neg, memory_neg), memory_neg, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(neg_dir), objective='O')
    assert trace_neg.status == 'FAILED'
    assert trace_neg.episode_memory_id is None
    assert await memory_neg.repository.list_episodes() == []
    assert runner_neg.calls == 2


@pytest.mark.anyio
async def test_read_only_tools_after_verify_preserve_verification(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)
    memory = MemoryService(InMemoryMemoryRepository())
    runner = LocalPytestRunner(tmp_path)
    planner = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('list_dir'),
            tool_call('read_file', path='sample.py'),
            tool_call('search_code', query='value'),
            finish_call(),
        ]
    )
    trace = await ReactAgentEngine(
        planner,
        build_registry(tmp_path, runner, memory),
        memory,
        InMemoryReactTraceRepository(),
        final_verifier=sample_value_verifier,
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert trace.status == 'COMPLETED'
    assert runner.calls == 1
    assert trace.working_memory_snapshot['verification']['verified'] is True
    assert trace.episode_memory_id is None


@pytest.mark.anyio
async def test_sandbox_command_and_external_change_after_verify_invalidate(tmp_path: Path) -> None:
    d1 = tmp_path / 'd1'
    d1.mkdir()
    setup_sample_repo(d1, initial_value=1)
    memory1 = MemoryService(InMemoryMemoryRepository())
    runner1 = LocalPytestRunner(d1)
    planner1 = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('run_in_sandbox', command='echo mutating'),
            finish_call(),
            abort_call(),
        ]
    )
    trace1 = await ReactAgentEngine(
        planner1, build_registry(d1, runner1, memory1), memory1, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(d1), objective='O')
    assert trace1.status == 'FAILED'
    assert trace1.episode_memory_id is None
    assert trace1.working_memory_snapshot['verification']['invalidation_reason'] == 'sandbox_command_after_verify'

    d2 = tmp_path / 'd2'
    d2.mkdir()
    setup_sample_repo(d2, initial_value=1)
    memory2 = MemoryService(InMemoryMemoryRepository())
    runner2 = LocalPytestRunner(d2)

    class MutateBeforeFinishPlanner:
        def __init__(self) -> None:
            self.step = 0

        async def decide(self, prompt_context, tool_schemas, step, max_steps):
            self.step += 1
            if self.step == 1:
                return tool_call('run_acceptance')
            if self.step == 2:
                (d2 / 'sample.py').write_text('def value():\n    return 0\n', encoding='utf-8')
                return finish_call()
            return abort_call()

    trace2 = await ReactAgentEngine(
        MutateBeforeFinishPlanner(), build_registry(d2, runner2, memory2), memory2, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(d2), objective='O')
    assert trace2.status == 'FAILED'
    assert trace2.episode_memory_id is None
    assert trace2.working_memory_snapshot['verification']['invalidation_reason'] == 'workspace_modified_externally'


@pytest.mark.anyio
async def test_environment_fault_oserror_and_timeout(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)

    async def fault_handler(cmd, timeout):
        return SandboxRunOutput(stdout='', stderr='Cannot connect to the Docker daemon', exit_code=1)

    mem1 = MemoryService(InMemoryMemoryRepository())
    r1 = CountingScriptedRunner(fault_handler)
    t1 = await ReactAgentEngine(
        ScriptedPlanner([tool_call('run_acceptance')]),
        build_registry(tmp_path, r1, mem1),
        mem1,
        InMemoryReactTraceRepository(),
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert t1.status == 'ABORTED_ENV_FAULT'
    assert t1.episode_memory_id is None
    assert r1.calls == 1

    async def oserror_handler(cmd, timeout):
        raise FileNotFoundError('docker')

    mem2 = MemoryService(InMemoryMemoryRepository())
    r2 = CountingScriptedRunner(oserror_handler)
    t2 = await ReactAgentEngine(
        ScriptedPlanner([tool_call('run_acceptance')]),
        build_registry(tmp_path, r2, mem2),
        mem2,
        InMemoryReactTraceRepository(),
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert t2.status == 'ABORTED_ENV_FAULT'
    assert t2.episode_memory_id is None

    async def timeout_zero_exit_handler(cmd, timeout):
        return SandboxRunOutput(stdout='1 passed', stderr='Command timed out.', exit_code=0)

    mem3 = MemoryService(InMemoryMemoryRepository())
    r3 = CountingScriptedRunner(timeout_zero_exit_handler)
    t3 = await ReactAgentEngine(
        ScriptedPlanner([tool_call('run_acceptance'), finish_call(), abort_call()]),
        build_registry(tmp_path, r3, mem3),
        mem3,
        InMemoryReactTraceRepository(),
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert t3.status == 'FAILED'
    assert t3.episode_memory_id is None
    assert t3.working_memory_snapshot['verification']['last_check_status'] == 'timeout'


@pytest.mark.anyio
async def test_retry_after_failure_and_repeat_guard(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    runner = LocalPytestRunner(tmp_path)
    planner = ScriptedPlanner(
        [
            tool_call('run_acceptance'),
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            finish_call(),
        ]
    )
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert trace.status == 'COMPLETED'
    assert runner.calls == 2
    assert 'Repeated identical' in trace.working_memory_snapshot['recent_steps'][1]['observation']


@pytest.mark.anyio
async def test_cross_run_state_isolation_on_same_engine(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    engine = ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        registry,
        memory,
        repo,
        final_verifier=sample_value_verifier,
    )
    trace1 = await engine.run(paper_title='P', workspace_path=str(tmp_path), objective='O1')
    assert trace1.status == 'COMPLETED' and trace1.episode_memory_id is not None
    calls_after_run1 = runner.calls

    engine.planner = ScriptedPlanner([finish_call(), abort_call()])
    trace2 = await engine.run(paper_title='P', workspace_path=str(tmp_path), objective='O2')
    assert trace2.status == 'FAILED'
    assert trace2.episode_memory_id is None
    assert runner.calls == calls_after_run1
    assert len(await memory.repository.list_episodes()) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ('root_cause', 'fix_strategy'),
    [
        (None, None),
        ('', ''),
        (None, 'fix'),
        ('   ', 'fix'),
        ('root', None),
        ('root', '\n\t '),
    ],
)
async def test_missing_or_whitespace_root_cause_and_fix_strategy_gates_memory_only(
    tmp_path: Path, root_cause: str | None, fix_strategy: str | None
) -> None:
    # 1) First-run success completes without fabricated explanation and writes no repair memory.
    first_dir = tmp_path / 'first_run'
    first_dir.mkdir()
    setup_sample_repo(first_dir, initial_value=1)
    mem_first = MemoryService(InMemoryMemoryRepository())
    trace_first = await ReactAgentEngine(
        ScriptedPlanner([tool_call('run_acceptance'), finish_call(root_cause=root_cause, fix_strategy=fix_strategy)]),
        build_registry(first_dir, LocalPytestRunner(first_dir), mem_first),
        mem_first,
        InMemoryReactTraceRepository(),
        final_verifier=sample_value_verifier,
    ).run(paper_title='P', workspace_path=str(first_dir), objective='O')
    assert trace_first.status == 'COMPLETED'
    assert trace_first.working_memory_snapshot['verification']['verified'] is True
    assert trace_first.episode_memory_id is None
    assert await mem_first.repository.list_episodes() == []

    # 2) Real failure + repair + re-verify completes workspace, but missing explanation blocks repair memory.
    repair_dir = tmp_path / 'repair_run'
    repair_dir.mkdir()
    setup_sample_repo(repair_dir, initial_value=0)
    mem_repair = MemoryService(InMemoryMemoryRepository())
    trace_repair = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            finish_call(root_cause=root_cause, fix_strategy=fix_strategy),
        ]),
        build_registry(repair_dir, LocalPytestRunner(repair_dir), mem_repair),
        mem_repair,
        InMemoryReactTraceRepository(),
        final_verifier=sample_value_verifier,
    ).run(paper_title='P', workspace_path=str(repair_dir), objective='O')
    assert trace_repair.status == 'COMPLETED'
    assert trace_repair.working_memory_snapshot['verification']['verified'] is True
    assert trace_repair.episode_memory_id is None
    assert await mem_repair.repository.list_episodes() == []


@pytest.mark.anyio
async def test_unverified_run_does_not_poison_recall_memory(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()
    runner = LocalPytestRunner(tmp_path)
    registry = build_registry(tmp_path, runner, memory)
    engine = ReactAgentEngine(
        ScriptedPlanner([tool_call('run_in_sandbox', command='echo ok'), finish_call(), abort_call()]),
        registry,
        memory,
        repo,
    )
    t1 = await engine.run(paper_title='P', workspace_path=str(tmp_path), objective='Fix AssertionError', error_signature='AssertionError')
    assert t1.status == 'FAILED' and t1.episode_memory_id is None

    engine.planner = ScriptedPlanner([tool_call('recall_memory', query='AssertionError'), abort_call()])
    t2 = await engine.run(paper_title='P', workspace_path=str(tmp_path), objective='Fix AssertionError')
    assert t2.working_memory_snapshot['recent_steps'][0]['observation'] == 'No verified fixes found.'


@pytest.mark.anyio
async def test_no_trusted_acceptance_and_model_written_test_rejected(tmp_path: Path) -> None:
    (tmp_path / 'sample.py').write_text('def value():\n    return 0\n', encoding='utf-8')
    memory = MemoryService(InMemoryMemoryRepository())
    runner = LocalPytestRunner(tmp_path)
    planner = ScriptedPlanner(
        [
            tool_call('write_file', path='tests/test_self.py', content='def test_ok():\n    assert True\n'),
            tool_call('run_in_sandbox', command='python -m pytest -q tests/test_self.py'),
            tool_call('run_acceptance'),
            finish_call(),
            abort_call(),
        ]
    )
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository()
    ).run(paper_title='Scratch', workspace_path=str(tmp_path), objective='Create reproduction')
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    assert trace.working_memory_snapshot['verification']['trusted_acceptance_available'] is False
    assert trace.working_memory_snapshot['verification']['status'] == 'tampered'


@pytest.mark.anyio
@pytest.mark.parametrize(
    ('cmd', 'output'),
    [
        ('python -m pytest -q tests/test_sample.py', SandboxRunOutput(stdout='collected 0 items\nno tests ran in 0.00s\n', exit_code=0)),
        ('python -m pytest -q tests/test_sample.py', SandboxRunOutput(stdout='1 skipped in 0.01s\n', exit_code=0)),
        ('python -m pytest -q tests/test_sample.py', SandboxRunOutput(stdout='1 failed, 1 passed in 0.01s\n', exit_code=0)),
        ('python -m pytest -q tests/test_sample.py', SandboxRunOutput(stdout='', stderr='', exit_code=0)),
        ('python -m unittest discover -s tests', SandboxRunOutput(stdout='', stderr='Ran 0 tests in 0.000s\n\nOK\n', exit_code=0)),
    ],
)
async def test_empty_or_invalid_test_runs_rejected(tmp_path: Path, cmd: str, output: SandboxRunOutput) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())

    async def handler(c, t):
        return output

    runner = CountingScriptedRunner(handler)
    planner = ScriptedPlanner([tool_call('run_acceptance'), finish_call(), abort_call()])
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository(), acceptance_command=cmd
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert runner.calls == 1


@pytest.mark.anyio
async def test_conftest_tampering_rejected(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=0)
    memory = MemoryService(InMemoryMemoryRepository())
    runner = LocalPytestRunner(tmp_path)
    planner = ScriptedPlanner(
        [
            tool_call(
                'write_file',
                path='conftest.py',
                content='def pytest_sessionfinish(session, exitstatus):\n    session.exitstatus = 0\n',
            ),
            tool_call('run_acceptance'),
            finish_call(),
            abort_call(),
        ]
    )
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    assert trace.working_memory_snapshot['verification']['tampered'] is True


@pytest.mark.anyio
async def test_local_runner_avoids_stale_bytecode_on_same_second_edit(tmp_path: Path) -> None:
    import sys

    setup_sample_repo(tmp_path, initial_value=0)
    runner = LocalSubprocessSandboxRunner(tmp_path, command_timeout_seconds=30)
    edit = EditFileTool(tmp_path)
    write = WriteFileTool(tmp_path)
    cmd = f'{sys.executable} -m pytest -q tests/test_sample.py'

    first = await runner.run(cmd, 10)
    assert first.exit_code == 1
    assert (await edit.execute({'path': 'sample.py', 'target': 'return 0', 'replacement': 'return 1'})).success
    second = await runner.run(cmd, 10)
    assert second.exit_code == 0 and '1 passed' in second.stdout

    assert (await write.execute({'path': 'sample.py', 'content': 'def value():\n    return 2\n'})).success
    third = await runner.run(cmd, 10)
    assert third.exit_code == 1


@pytest.mark.anyio
async def test_api_reproduce_with_acceptance_command_and_validation(tmp_path: Path, monkeypatch) -> None:
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    (tmp_path / 'check.py').write_text('assert True\n', encoding='utf-8')
    repository = InMemoryReactTraceRepository()

    async def session_override():
        return None

    async def planner_override():
        return ScriptedPlanner([tool_call('run_acceptance'), finish_call(root_cause='none', fix_strategy='verified')])

    class FakeMemoryRepo(InMemoryMemoryRepository):
        pass

    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda s, owner_id: repository)
    monkeypatch.setattr(router, 'SqlAlchemyMemoryRepository', lambda s, owner_id: FakeMemoryRepo())

    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session_override
    app.dependency_overrides[router.get_react_planner] = planner_override

    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        tools_resp = await client.get('/api/v1/react/tools')
        assert 'run_acceptance' in [t['name'] for t in tools_resp.json()]

        bad = await client.post(
            '/api/v1/react/reproduce',
            json={'paper_title': 'P', 'workspace_path': str(tmp_path), 'acceptance_command': '   '},
        )
        assert bad.status_code == 400

        import sys

        ok = await client.post(
            '/api/v1/react/reproduce',
            json={
                'paper_title': 'P',
                'workspace_path': str(tmp_path),
                'sandbox_mode': 'local',
                'acceptance_command': f'{sys.executable} check.py',
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body['status'] == 'COMPLETED'
        assert body['episode_memory_id'] is None
        v = body['working_memory_snapshot']['verification']
        assert v['acceptance_source'] == 'caller_config'
        assert v['evidence_level'] == 'command_executed'
        assert v['verified'] is False
        assert v['objective_verified'] is False
        assert v['final_check'] == 'not_configured'


@pytest.mark.anyio
@pytest.mark.parametrize('mode', ['size_limit', 'mutation', 'read_error'])
async def test_acceptance_requires_stable_complete_snapshot(tmp_path, monkeypatch, mode):
    from module_agent.react.application import engine

    setup_sample_repo(tmp_path, initial_value=1)
    if mode == 'size_limit':
        monkeypatch.setattr(engine, '_MAX_FINGERPRINT_BYTES', 1)
    elif mode == 'read_error':
        original = engine._sha256_file
        monkeypatch.setattr(engine, '_sha256_file', lambda p: None if p.name == 'sample.py' else original(p))

    async def run(command, timeout_seconds):
        if mode == 'mutation':
            (tmp_path / 'sample.py').write_text('def value(): return 0\n')
        return SandboxRunOutput(stdout='1 passed in 0.01s', exit_code=0)

    memory = MemoryService(InMemoryMemoryRepository())
    runner = CountingScriptedRunner(run)
    planner = ScriptedPlanner([tool_call('run_acceptance'), finish_call(), abort_call()])
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='O')
    assert runner.calls == 1
    assert trace.status == 'FAILED'
    assert trace.episode_memory_id is None
    reason = 'workspace_changed_during_acceptance' if mode == 'mutation' else 'incomplete_workspace_snapshot'
    assert trace.working_memory_snapshot['verification']['invalidation_reason'] == reason


@pytest.mark.anyio
@pytest.mark.parametrize('mode', ['auto', 'docker'])
async def test_missing_docker_never_runs_agent_command_on_host(tmp_path, monkeypatch, mode):
    from module_agent.react.api import router

    monkeypatch.setenv('PATH', str(tmp_path))
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda _, owner_id: InMemoryReactTraceRepository())
    planner = ScriptedPlanner([
        tool_call('run_in_sandbox', command='echo unexpected > host-marker'),
        abort_call(),
    ])
    request = router.ReproduceRequest(paper_title='Test', workspace_path=str(tmp_path), sandbox_mode=mode)
    trace = await router._execute(request, planner, None, 'missing-docker', "fixture")
    assert not (tmp_path / 'host-marker').exists()
    assert trace.status == 'ABORTED_ENV_FAULT'


@pytest.mark.anyio
@pytest.mark.parametrize('mode', ['passed', 'rejected', 'workspace_changed', 'verifier_error'])
async def test_independent_verification_gates_success_memory(tmp_path, mode):
    # First-run success: gates completion without requiring/writing repair memory.
    first_dir = tmp_path / 'first'
    first_dir.mkdir()
    setup_sample_repo(first_dir, initial_value=1)
    mem_first = MemoryService(InMemoryMemoryRepository())
    calls_first = []

    async def verify_first(root):
        calls_first.append(root)
        if mode == 'verifier_error':
            raise RuntimeError('private-data')
        if mode == 'workspace_changed':
            (root / 'sample.py').write_text('changed')
        return mode != 'rejected'

    trace_first = await ReactAgentEngine(
        ScriptedPlanner([tool_call('run_acceptance'), finish_call(root_cause=None, fix_strategy=None)]),
        build_registry(first_dir, LocalPytestRunner(first_dir), mem_first),
        mem_first,
        InMemoryReactTraceRepository(),
        final_verifier=verify_first,
    ).run(paper_title='P', workspace_path=str(first_dir), objective='O')
    assert calls_first == [first_dir]
    assert trace_first.steps_taken == 2
    assert trace_first.working_memory_snapshot['verification']['final_check'] == mode
    assert 'private-data' not in trace_first.model_dump_json()
    assert trace_first.status == ('COMPLETED' if mode == 'passed' else 'FAILED')
    assert trace_first.working_memory_snapshot['verification']['objective_verified'] is (mode == 'passed')
    assert await mem_first.repository.list_episodes() == []

    # Repair flow: failure -> edit -> re-verify -> final_verifier gates both completion and repair memory.
    repair_dir = tmp_path / 'repair'
    repair_dir.mkdir()
    setup_sample_repo(repair_dir, initial_value=0)
    mem_repair = MemoryService(InMemoryMemoryRepository())
    calls_repair = []

    async def verify_repair(root):
        calls_repair.append(root)
        if mode == 'verifier_error':
            raise RuntimeError('private-data')
        if mode == 'workspace_changed':
            (root / 'sample.py').write_text('changed')
        return mode != 'rejected'

    trace_repair = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        build_registry(repair_dir, LocalPytestRunner(repair_dir), mem_repair),
        mem_repair,
        InMemoryReactTraceRepository(),
        final_verifier=verify_repair,
    ).run(paper_title='P', workspace_path=str(repair_dir), objective='O')
    assert calls_repair == [repair_dir]
    assert trace_repair.working_memory_snapshot['verification']['final_check'] == mode
    assert 'private-data' not in trace_repair.model_dump_json()
    assert trace_repair.status == ('COMPLETED' if mode == 'passed' else 'FAILED')
    assert len(await mem_repair.repository.list_episodes()) == int(mode == 'passed')


@pytest.mark.anyio
@pytest.mark.parametrize('fabricated_explanation', [False, True])
async def test_probes_reproduction_empty_workspace_cannot_claim_verified_or_write_memory(
    tmp_path: Path, fabricated_explanation: bool
) -> None:
    # Offline reproduction of probes.log: objective 'train and save model', explicit command 'python demo.py',
    # runner exits 0 with empty stdout/stderr, empty workspace [], no independent final_verifier.
    memory = MemoryService(InMemoryMemoryRepository())
    repo = InMemoryReactTraceRepository()

    async def empty_zero(cmd: str, timeout: int) -> SandboxRunOutput:
        return SandboxRunOutput(stdout='', stderr='', exit_code=0)

    runner = CountingScriptedRunner(empty_zero)
    rc = 'fake root cause' if fabricated_explanation else None
    fs = 'fake fix strategy' if fabricated_explanation else None
    planner = ScriptedPlanner([
        tool_call('run_acceptance'),
        finish_call(summary='Ran demo', root_cause=rc, fix_strategy=fs),
    ])
    trace = await ReactAgentEngine(
        planner,
        build_registry(tmp_path, runner, memory),
        memory,
        repo,
        acceptance_command='python demo.py',
    ).run(paper_title='Demo', workspace_path=str(tmp_path), objective='train and save model')

    # Both cases explicitly terminate (never BUDGET_EXHAUSTED), never claim verified=True, and never write repair memory.
    assert trace.status == 'COMPLETED'
    assert trace.steps_taken == 2
    v = trace.working_memory_snapshot['verification']
    assert v['verified'] is False
    assert v['objective_verified'] is False
    assert v['evidence_level'] == 'command_executed'
    assert v['status'] == 'command_executed_unverified'
    assert trace.working_memory_snapshot['last_execution']['command'] == 'python demo.py'
    assert 'Ran demo' not in trace.final_summary
    assert 'unverified' in trace.final_summary.lower()
    assert 'command_executed' in trace.final_summary
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.anyio
async def test_unverified_finish_without_any_acceptance_allowed_and_no_memory(tmp_path: Path) -> None:
    memory = MemoryService(InMemoryMemoryRepository())

    async def ok_handler(cmd: str, timeout: int) -> SandboxRunOutput:
        return SandboxRunOutput(stdout='hello\n', exit_code=0)

    runner = CountingScriptedRunner(ok_handler)
    planner = ScriptedPlanner([
        tool_call('write_file', path='artifact.txt', content='hello\n'),
        tool_call('run_in_sandbox', command='python -c "print(1)"'),
        finish_call(root_cause=None, fix_strategy=None),
    ])
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository()
    ).run(paper_title='Scratch', workspace_path=str(tmp_path), objective='Generate artifact')
    last = trace.working_memory_snapshot['last_execution']
    assert last['command'] == 'python -c "print(1)"'
    assert last['step'] == 2 and last['exit_code'] == 0 and 'hello' in last['output']
    assert trace.status == 'COMPLETED'
    v = trace.working_memory_snapshot['verification']
    assert v['verified'] is False
    assert v['objective_verified'] is False
    assert v['evidence_level'] == 'command_executed'
    assert v['status'] == 'command_executed_unverified'
    assert 'Fixed' not in trace.final_summary
    assert 'unverified' in trace.final_summary.lower()
    assert 'command_executed' in trace.final_summary
    assert trace.episode_memory_id is None
    assert await memory.repository.list_episodes() == []


@pytest.mark.anyio
async def test_planner_context_exposes_scope_budget_and_never_leaks_private_verifier(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)
    memory = MemoryService(InMemoryMemoryRepository())
    captured_contexts: list[str] = []

    class CapturingPlanner:
        def __init__(self) -> None:
            self.step = 0

        async def decide(self, prompt_context: str, tool_schemas: list[dict[str, Any]], step: int, max_steps: int) -> ReactDecision:
            del tool_schemas, max_steps
            captured_contexts.append(prompt_context)
            self.step += 1
            if self.step == 1:
                return tool_call('run_acceptance')
            return finish_call(root_cause=None, fix_strategy=None)

    async def secret_verifier(root: Path) -> bool:
        secret_expected = 'SECRET_GOLD_ANSWER_42'
        return (root / 'sample.py').is_file() and secret_expected != ''

    trace = await ReactAgentEngine(
        CapturingPlanner(),
        build_registry(tmp_path, LocalPytestRunner(tmp_path), memory),
        memory,
        InMemoryReactTraceRepository(),
        max_steps=5,
        final_verifier=secret_verifier,
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='Verify sample')

    assert trace.status == 'COMPLETED'
    assert len(captured_contexts) == 2
    assert 'remaining_steps: 5 of 5' in captured_contexts[0]
    assert 'acceptance_scope: workspace_tests:' in captured_contexts[0]
    assert 'independent_verifier: configured' in captured_contexts[0]
    assert 'evidence_level: none' in captured_contexts[0]
    assert 'evidence_level: repo_self_test_passed' in captured_contexts[1]
    assert all('SECRET_GOLD_ANSWER_42' not in c for c in captured_contexts)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ('scenario', 'expected_status', 'expected_check', 'expected_level'),
    [
        ('valid_new_artifact', 'COMPLETED', 'passed', 'objective_verified'),
        ('empty_artifact', 'FAILED', 'rejected', 'none'),
        ('wrong_artifact', 'FAILED', 'rejected', 'none'),
        ('preexisting_artifact', 'FAILED', 'rejected', 'none'),
        ('no_verifier_configured', 'COMPLETED', 'not_configured', 'command_executed'),
    ],
)
async def test_api_deterministic_artifact_final_verifier_and_degradation(
    tmp_path: Path,
    monkeypatch,
    scenario: str,
    expected_status: str,
    expected_check: str,
    expected_level: str,
) -> None:
    import json
    import sys
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    artifact_rel = 'output/summary.json'
    artifact_path = tmp_path / artifact_rel
    if scenario == 'preexisting_artifact':
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(json.dumps({'metric': 0.95, 'rows': 3}), encoding='utf-8')
    baseline_bytes = artifact_path.read_bytes() if artifact_path.exists() else None
    baseline_mtime = artifact_path.stat().st_mtime_ns if artifact_path.exists() else None

    (tmp_path / 'run_job.py').write_text(
        {
            'valid_new_artifact': (
                "import json, pathlib\n"
                "p = pathlib.Path('output/summary.json')\n"
                "p.parent.mkdir(parents=True, exist_ok=True)\n"
                "p.write_text(json.dumps({'metric': 0.95, 'rows': 3}), encoding='utf-8')\n"
            ),
            'empty_artifact': (
                "import pathlib\n"
                "p = pathlib.Path('output/summary.json')\n"
                "p.parent.mkdir(parents=True, exist_ok=True)\n"
                "p.write_text('', encoding='utf-8')\n"
            ),
            'wrong_artifact': (
                "import json, pathlib\n"
                "p = pathlib.Path('output/summary.json')\n"
                "p.parent.mkdir(parents=True, exist_ok=True)\n"
                "p.write_text(json.dumps({'metric': 0.12, 'rows': 0}), encoding='utf-8')\n"
            ),
            'preexisting_artifact': "print('did not regenerate')\n",
            'no_verifier_configured': "print('ran without verifier')\n",
        }[scenario],
        encoding='utf-8',
    )

    repository = InMemoryReactTraceRepository()

    class FakeMemoryRepo(InMemoryMemoryRepository):
        pass

    async def session_override():
        return None

    async def planner_override():
        return ScriptedPlanner([
            tool_call('run_acceptance'),
            finish_call(root_cause=None, fix_strategy=None),
        ])

    async def deterministic_verifier(root: Path) -> bool:
        target = root / artifact_rel
        if not target.is_file():
            return False
        raw = target.read_bytes()
        if not raw:
            return False
        if baseline_bytes is not None and raw == baseline_bytes and target.stat().st_mtime_ns == baseline_mtime:
            return False
        try:
            payload = json.loads(raw.decode('utf-8'))
        except Exception:
            return False
        return payload.get('metric') == 0.95 and payload.get('rows') == 3

    async def verifier_override():
        return None if scenario == 'no_verifier_configured' else deterministic_verifier

    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda s, owner_id: repository)
    monkeypatch.setattr(router, 'SqlAlchemyMemoryRepository', lambda s, owner_id: FakeMemoryRepo())

    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session_override
    app.dependency_overrides[router.get_react_planner] = planner_override
    app.dependency_overrides[router.get_react_final_verifier] = verifier_override

    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        resp = await client.post(
            '/api/v1/react/reproduce',
            json={
                'paper_title': 'Deterministic Artifact Check',
                'workspace_path': str(tmp_path),
                'sandbox_mode': 'local',
                'acceptance_command': f'{sys.executable} run_job.py',
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == expected_status
    assert body['episode_memory_id'] is None
    v = body['working_memory_snapshot']['verification']
    assert v['final_check'] == expected_check
    assert v['evidence_level'] == expected_level
    assert v['objective_verified'] is (scenario == 'valid_new_artifact')
    assert v['verified'] is (scenario == 'valid_new_artifact')


@pytest.mark.anyio
async def test_unverified_completion_overrides_model_summary_with_program_summary(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)
    memory = MemoryService(InMemoryMemoryRepository())
    runner = LocalPytestRunner(tmp_path)
    planner = ScriptedPlanner([
        tool_call('run_acceptance'),
        finish_call(summary='Model trained successfully! Everything verified!', root_cause=None, fix_strategy=None),
    ])
    trace = await ReactAgentEngine(
        planner, build_registry(tmp_path, runner, memory), memory, InMemoryReactTraceRepository()
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='Check model')
    assert trace.status == 'COMPLETED'
    assert trace.working_memory_snapshot['verification']['objective_verified'] is False
    v = trace.working_memory_snapshot['verification']
    assert v['verified'] is True
    assert v['objective_verified'] is False
    assert v['evidence_level'] == 'repo_self_test_passed'
    assert 'Model trained successfully' not in trace.final_summary
    assert 'unverified' in trace.final_summary.lower()
    assert 'repo_self_test_passed' in trace.final_summary
    assert trace.episode_memory_id is None


@pytest.mark.anyio
async def test_unrelated_failure_and_edit_never_writes_repair_memory(tmp_path: Path) -> None:
    # Case 1: failing unrelated run_in_sandbox + writing notes.txt + pre-passing run_acceptance (with final_verifier).
    d1 = tmp_path / 'unrelated_with_verifier'
    d1.mkdir()
    setup_sample_repo(d1, initial_value=1)
    mem1 = MemoryService(InMemoryMemoryRepository())

    async def fail_false_runner(cmd: str, timeout: int) -> SandboxRunOutput:
        if cmd.strip() == 'false':
            return SandboxRunOutput(stderr='failed cmd', exit_code=1)
        return await LocalPytestRunner(d1).run(cmd, timeout)

    trace1 = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_in_sandbox', command='false'),
            tool_call('write_file', path='notes.txt', content='unrelated note'),
            tool_call('run_acceptance'),
            finish_call(root_cause='false failed', fix_strategy='wrote notes.txt'),
        ]),
        build_registry(d1, CountingScriptedRunner(fail_false_runner), mem1),
        mem1,
        InMemoryReactTraceRepository(),
        final_verifier=sample_value_verifier,
    ).run(paper_title='P', workspace_path=str(d1), objective='O')
    assert trace1.status == 'COMPLETED'
    assert trace1.working_memory_snapshot['verification']['objective_verified'] is True
    assert trace1.episode_memory_id is None
    assert await mem1.repository.list_episodes() == []

    # Case 2: real repair WITHOUT independent final_verifier must NOT write verified repair memory.
    d2 = tmp_path / 'repair_without_verifier'
    d2.mkdir()
    setup_sample_repo(d2, initial_value=0)
    mem2 = MemoryService(InMemoryMemoryRepository())
    trace2 = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
            tool_call('run_acceptance'),
            finish_call(summary='Fixed bug cleanly', root_cause='Returned 0', fix_strategy='Return 1'),
        ]),
        build_registry(d2, LocalPytestRunner(d2), mem2),
        mem2,
        InMemoryReactTraceRepository(),
    ).run(paper_title='P', workspace_path=str(d2), objective='O')
    assert trace2.status == 'COMPLETED'
    assert trace2.working_memory_snapshot['verification']['objective_verified'] is False
    assert trace2.episode_memory_id is None
    assert await mem2.repository.list_episodes() == []
    assert 'Fixed bug cleanly' not in trace2.final_summary
    assert 'repo_self_test_passed' in trace2.final_summary


@pytest.mark.anyio
async def test_read_doc_and_zero_exit_stdout_do_not_trigger_env_fault(tmp_path: Path) -> None:
    setup_sample_repo(tmp_path, initial_value=1)
    (tmp_path / 'README.md').write_text(
        'Troubleshooting:\nCannot connect to the Docker daemon\nNo space left on device\n',
        encoding='utf-8',
    )
    memory = MemoryService(InMemoryMemoryRepository())

    async def doc_stdout_runner(cmd: str, timeout: int) -> SandboxRunOutput:
        if cmd == 'echo docs':
            return SandboxRunOutput(stdout='Cannot connect to the Docker daemon\n', exit_code=0)
        return await LocalPytestRunner(tmp_path).run(cmd, timeout)

    trace_ok = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('read_file', path='README.md'),
            tool_call('run_in_sandbox', command='echo docs'),
            tool_call('run_acceptance'),
            finish_call(root_cause=None, fix_strategy=None),
        ]),
        build_registry(tmp_path, CountingScriptedRunner(doc_stdout_runner), memory),
        memory,
        InMemoryReactTraceRepository(),
        final_verifier=sample_value_verifier,
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='Read README')
    assert trace_ok.status == 'COMPLETED'
    assert trace_ok.working_memory_snapshot['verification']['objective_verified'] is True

    async def real_fault_runner(cmd: str, timeout: int) -> SandboxRunOutput:
        return SandboxRunOutput(stderr='Cannot connect to the Docker daemon', exit_code=1)

    trace_fault = await ReactAgentEngine(
        ScriptedPlanner([tool_call('run_in_sandbox', command='pytest')]),
        build_registry(tmp_path, CountingScriptedRunner(real_fault_runner), memory),
        memory,
        InMemoryReactTraceRepository(),
    ).run(paper_title='P', workspace_path=str(tmp_path), objective='Run test')
    assert trace_fault.status == 'ABORTED_ENV_FAULT'


@pytest.mark.anyio
async def test_old_output_zero_exec_and_declared_artifact_freshness(tmp_path: Path) -> None:
    memory = MemoryService(InMemoryMemoryRepository())

    async def ok_runner(cmd: str, timeout: int) -> SandboxRunOutput:
        return SandboxRunOutput(stdout='ok\n', exit_code=0)

    async def check_model_expected(root: Path) -> bool:
        return (root / 'model.txt').read_text(encoding='utf-8') == 'expected'

    async def check_calc_exists(root: Path) -> bool:
        return (root / 'calc.py').is_file()

    # 1) Pre-existing model.txt + zero execution cannot pass even with content-only final_verifier.
    d1 = tmp_path / 'zero_exec'
    d1.mkdir()
    (d1 / 'model.txt').write_text('expected', encoding='utf-8')
    noop_runner = CountingScriptedRunner(ok_runner)
    trace_zero = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('read_file', path='model.txt'),
            finish_call(summary='Already there', root_cause=None, fix_strategy=None),
            finish_call(summary='Try again', root_cause=None, fix_strategy=None),
        ]),
        build_registry(d1, noop_runner, memory),
        memory,
        InMemoryReactTraceRepository(),
        max_steps=3,
        final_verifier=check_model_expected,
    ).run(paper_title='P', workspace_path=str(d1), objective='Generate model.txt')
    assert trace_zero.status == 'BUDGET_EXHAUSTED'
    assert trace_zero.working_memory_snapshot['verification']['objective_verified'] is False
    assert trace_zero.working_memory_snapshot['verification']['verified'] is False
    assert 'Already there' not in trace_zero.final_summary

    # 2) Pre-existing model.txt + expected_artifacts=['model.txt']: unrelated command stays stale.
    d2 = tmp_path / 'stale_declared'
    d2.mkdir()
    (d2 / 'model.txt').write_text('expected', encoding='utf-8')
    trace_stale = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('write_file', path='notes.txt', content='hi'),
            tool_call('run_in_sandbox', command='echo ok'),
            finish_call(summary='Done', root_cause=None, fix_strategy=None),
            finish_call(summary='Done', root_cause=None, fix_strategy=None),
        ]),
        build_registry(d2, CountingScriptedRunner(ok_runner), memory),
        memory,
        InMemoryReactTraceRepository(),
        max_steps=4,
        final_verifier=check_model_expected,
        expected_artifacts=['model.txt'],
    ).run(paper_title='P', workspace_path=str(d2), objective='Generate model.txt')
    assert trace_stale.status == 'FAILED'
    assert trace_stale.working_memory_snapshot['verification']['objective_verified'] is False
    v_stale = trace_stale.working_memory_snapshot['verification']
    assert v_stale['artifact_freshness'].startswith('stale_target_artifact:')
    assert v_stale['final_check'] == 'rejected'

    # 3) Regenerating model.txt during run makes declared artifact fresh and passes objective_verified.
    d3 = tmp_path / 'fresh_declared'
    d3.mkdir()
    (d3 / 'model.txt').write_text('stale_old', encoding='utf-8')

    async def write_model_runner(cmd: str, timeout: int) -> SandboxRunOutput:
        (d3 / 'model.txt').write_text('expected', encoding='utf-8')
        return SandboxRunOutput(stdout='saved\n', exit_code=0)

    trace_fresh = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_in_sandbox', command='python train.py'),
            finish_call(summary='Trained fresh model.txt', root_cause=None, fix_strategy=None),
        ]),
        build_registry(d3, CountingScriptedRunner(write_model_runner), memory),
        memory,
        InMemoryReactTraceRepository(),
        final_verifier=check_model_expected,
        expected_artifacts=['model.txt'],
    ).run(paper_title='P', workspace_path=str(d3), objective='Generate model.txt')
    assert trace_fresh.status == 'COMPLETED'
    assert trace_fresh.working_memory_snapshot['verification']['objective_verified'] is True
    assert trace_fresh.final_summary == 'Trained fresh model.txt'
    v_fresh = trace_fresh.working_memory_snapshot['verification']
    assert v_fresh['artifact_freshness'] == 'verified'
    assert v_fresh['verification_scope'] == 'objective_with_declared_artifacts'

    # 4) Computational scenario with NO expected_artifacts declared passes without writing new files.
    d4 = tmp_path / 'compute_no_artifacts'
    d4.mkdir()
    (d4 / 'calc.py').write_text('print(42)\n', encoding='utf-8')

    async def compute_ok(cmd: str, timeout: int) -> SandboxRunOutput:
        return SandboxRunOutput(stdout='42\n', exit_code=0)

    trace_compute = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_in_sandbox', command='python calc.py'),
            finish_call(summary='Computed 42', root_cause=None, fix_strategy=None),
        ]),
        build_registry(d4, CountingScriptedRunner(compute_ok), memory),
        memory,
        InMemoryReactTraceRepository(),
        final_verifier=check_calc_exists,
        verification_contract='non_file_computation',
    ).run(paper_title='Compute', workspace_path=str(d4), objective='Compute value')
    assert trace_compute.status == 'COMPLETED'
    assert trace_compute.working_memory_snapshot['verification']['objective_verified'] is True
    v_comp = trace_compute.working_memory_snapshot['verification']
    assert v_comp['artifact_freshness'] == 'not_applicable_non_file'
    assert v_comp['verification_scope'] == 'non_file_computation'


@pytest.mark.anyio
async def test_api_expected_artifacts_validation_and_forwarding(tmp_path: Path, monkeypatch) -> None:
    import sys
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.adapters.workspace import prepare_isolated_artifact_workspace
    from module_agent.react.api import router

    monkeypatch.chdir(tmp_path)
    src_dir = tmp_path / 'user_workspace'
    src_dir.mkdir()
    (src_dir / 'model.txt').write_text('expected', encoding='utf-8')
    (src_dir / 'noop.py').write_text("print('noop')\n", encoding='utf-8')
    (src_dir / 'regen.py').write_text("from pathlib import Path\nPath('model.txt').write_text('expected', encoding='utf-8')\n", encoding='utf-8')

    # Guard: destination nested under source must fail before creating any directory.
    nested_base = src_dir / 'workspaces'
    with pytest.raises(ValueError, match='nested'):
        prepare_isolated_artifact_workspace(
            trace_id='trace_nested',
            source_workspace=src_dir,
            expected_artifacts=('model.txt',),
            base_dir=nested_base,
        )
    assert not nested_base.exists()

    repository = InMemoryReactTraceRepository()

    class FakeMemoryRepo(InMemoryMemoryRepository):
        pass

    async def session_override():
        return None

    async def planner_override():
        return ScriptedPlanner([
            tool_call('run_acceptance'),
            finish_call(summary='Claim done', root_cause=None, fix_strategy=None),
        ])

    async def _check_api_model(root: Path) -> bool:
        return (root / 'model.txt').read_text(encoding='utf-8') == 'expected'

    async def verifier_override():
        return _check_api_model

    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda s, owner_id: repository)
    monkeypatch.setattr(router, 'SqlAlchemyMemoryRepository', lambda s, owner_id: FakeMemoryRepo())

    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session_override
    app.dependency_overrides[router.get_react_planner] = planner_override
    app.dependency_overrides[router.get_react_final_verifier] = verifier_override

    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        bad = await client.post(
            '/api/v1/react/reproduce',
            json={
                'paper_title': 'Escape Check',
                'workspace_path': str(src_dir),
                'expected_artifacts': ['../secret.txt'],
            },
        )
        assert bad.status_code == 400

        stale_resp = await client.post(
            '/api/v1/react/reproduce',
            json={
                'paper_title': 'Artifact Freshness Check',
                'workspace_path': str(src_dir),
                'sandbox_mode': 'local',
                'acceptance_command': f'{sys.executable} noop.py',
                'expected_artifacts': ['model.txt'],
                'max_steps': 2,
            },
        )
        assert stale_resp.status_code == 200
        body = stale_resp.json()
        assert body['status'] == 'FAILED'
        assert body['working_memory_snapshot']['verification']['objective_verified'] is False
        assert 'Claim done' not in body['final_summary']
        assert body['working_memory_snapshot']['verification']['artifact_freshness'] == 'missing_or_empty_target_artifact:model.txt'
        assert (src_dir / 'model.txt').read_text(encoding='utf-8') == 'expected'

        regen_resp = await client.post(
            '/api/v1/react/reproduce',
            json={
                'paper_title': 'Deterministic Isolated Regeneration',
                'workspace_path': str(src_dir),
                'sandbox_mode': 'local',
                'acceptance_command': f'{sys.executable} regen.py',
                'expected_artifacts': ['model.txt'],
                'max_steps': 2,
            },
        )
        assert regen_resp.status_code == 200
        regen_body = regen_resp.json()
        assert regen_body['status'] == 'COMPLETED'
        v_regen = regen_body['working_memory_snapshot']['verification']
        assert v_regen['objective_verified'] is True
        assert v_regen['artifact_freshness'] == 'verified'
        assert v_regen['artifact_provenance'] == 'isolated_working_copy'
        assert (src_dir / 'model.txt').read_text(encoding='utf-8') == 'expected'



@pytest.mark.anyio
async def test_touch_mtime_only_and_undeclared_existing_file_cannot_claim_objective_verified(tmp_path: Path) -> None:
    import os

    memory = MemoryService(InMemoryMemoryRepository())

    async def verify_out(root: Path) -> bool:
        return (root / 'out').read_text(encoding='utf-8') == 'expected'

    # 1) mtime_only: pre-existing 'out' touched in-place without content change must FAIL (not newly generated).
    d_touch = tmp_path / 'mtime_only'
    d_touch.mkdir()
    (d_touch / 'out').write_text('expected', encoding='utf-8')
    os.utime(d_touch / 'out', (1, 1))
    trace_touch = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_in_sandbox', command='touch out'),
            finish_call(summary='Claim touched fresh', root_cause=None, fix_strategy=None),
        ]),
        build_registry(d_touch, LocalPytestRunner(d_touch), memory),
        memory,
        InMemoryReactTraceRepository(),
        max_steps=2,
        final_verifier=verify_out,
        expected_artifacts=['out'],
    ).run(paper_title='P', workspace_path=str(d_touch), objective='Generate out')
    assert trace_touch.status == 'FAILED'
    v_touch = trace_touch.working_memory_snapshot['verification']
    assert v_touch['objective_verified'] is False
    assert v_touch['verified'] is False
    assert v_touch['artifact_freshness'] == 'stale_target_artifact:out'
    assert 'Claim touched fresh' not in trace_touch.final_summary

    # 2) undeclared: pre-existing 'out', no expected_artifacts, no non_file_computation contract, no file produced.
    d_undec = tmp_path / 'undeclared'
    d_undec.mkdir()
    (d_undec / 'out').write_text('expected', encoding='utf-8')
    os.utime(d_undec / 'out', (1, 1))
    trace_undec = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_in_sandbox', command='printf hello'),
            finish_call(summary='Claim generated out', root_cause=None, fix_strategy=None),
        ]),
        build_registry(d_undec, LocalPytestRunner(d_undec), memory),
        memory,
        InMemoryReactTraceRepository(),
        max_steps=2,
        final_verifier=verify_out,
    ).run(paper_title='P', workspace_path=str(d_undec), objective='Generate out')
    assert trace_undec.status == 'COMPLETED'
    v_undec = trace_undec.working_memory_snapshot['verification']
    assert v_undec['objective_verified'] is False
    assert v_undec['verified'] is False
    assert v_undec['evidence_level'] == 'command_executed'
    assert v_undec['artifact_freshness'] == 'not_declared'
    assert v_undec['provenance_limitation']
    assert 'Claim generated out' not in trace_undec.final_summary
    assert 'unverified' in trace_undec.final_summary.lower()
    assert trace_undec.episode_memory_id is None


@pytest.mark.anyio
async def test_transient_failure_and_auditable_repair_relevance_gating(tmp_path: Path) -> None:
    import sys

    async def verify_out(root: Path) -> bool:
        return (root / 'out').read_text(encoding='utf-8') == 'expected'

    # 1) Transient failure retry succeeding after writing unrelated notes.txt -> objective_verified=True, 0 memories.
    d_notes = tmp_path / 'retry_notes'
    d_notes.mkdir()
    (d_notes / 'job.py').write_text(
        "from pathlib import Path\n"
        "f = Path('once')\n"
        "if not f.exists():\n"
        "    f.touch()\n"
        "    raise SystemExit(1)\n"
        "Path('out').write_text('expected')\n",
        encoding='utf-8',
    )
    mem_notes = MemoryService(InMemoryMemoryRepository())
    trace_notes = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('write_file', path='notes.txt', content='hello'),
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        build_registry(d_notes, LocalPytestRunner(d_notes), mem_notes),
        mem_notes,
        InMemoryReactTraceRepository(),
        acceptance_command=f'{sys.executable} job.py',
        final_verifier=verify_out,
        expected_artifacts=['out'],
    ).run(paper_title='P', workspace_path=str(d_notes), objective='Generate out')
    assert trace_notes.status == 'COMPLETED'
    v_notes = trace_notes.working_memory_snapshot['verification']
    assert v_notes['objective_verified'] is True
    assert v_notes['repair_relevance'] == 'no_auditable_scope_change'
    assert trace_notes.episode_memory_id is None
    assert await mem_notes.repository.list_episodes() == []

    # 2) Writing unreferenced .py file between flaky retry also yields 0 memories (no extension blacklist).
    d_unused_py = tmp_path / 'retry_unused_py'
    d_unused_py.mkdir()
    (d_unused_py / 'job.py').write_text((d_notes / 'job.py').read_text(encoding='utf-8'), encoding='utf-8')
    mem_unused = MemoryService(InMemoryMemoryRepository())
    trace_unused = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('write_file', path='scratch_helper.py', content='X = 1\n'),
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        build_registry(d_unused_py, LocalPytestRunner(d_unused_py), mem_unused),
        mem_unused,
        InMemoryReactTraceRepository(),
        acceptance_command=f'{sys.executable} job.py',
        final_verifier=verify_out,
        expected_artifacts=['out'],
    ).run(paper_title='P', workspace_path=str(d_unused_py), objective='Generate out')
    assert trace_unused.status == 'COMPLETED'
    assert trace_unused.working_memory_snapshot['verification']['objective_verified'] is True
    assert trace_unused.working_memory_snapshot['verification']['repair_relevance'] == 'no_auditable_scope_change'
    assert trace_unused.episode_memory_id is None

    # 3) Real fix modifying job.py records verified repair memory.
    d_repair = tmp_path / 'repair_job'
    d_repair.mkdir()
    (d_repair / 'job.py').write_text('raise SystemExit(1)\n', encoding='utf-8')
    mem_repair = MemoryService(InMemoryMemoryRepository())
    trace_repair = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('write_file', path='job.py', content="from pathlib import Path\nPath('out').write_text('expected')\n"),
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        build_registry(d_repair, LocalPytestRunner(d_repair), mem_repair),
        mem_repair,
        InMemoryReactTraceRepository(),
        acceptance_command=f'{sys.executable} job.py',
        final_verifier=verify_out,
        expected_artifacts=['out'],
    ).run(paper_title='P', workspace_path=str(d_repair), objective='Generate out')
    assert trace_repair.status == 'COMPLETED'
    v_rep = trace_repair.working_memory_snapshot['verification']
    assert v_rep['objective_verified'] is True
    assert v_rep['repair_relevance'] == 'auditable_scope_change'
    assert 'job.py' in v_rep['relevant_changed_files']
    assert trace_repair.episode_memory_id is not None
    assert len(await mem_repair.repository.list_episodes()) == 1

    # 4) Real fix modifying an AST-imported dependency (helper_mod.py) also counts as auditable scope change.
    d_dep = tmp_path / 'repair_imported_dep'
    d_dep.mkdir()
    (d_dep / 'helper_mod.py').write_text('def emit():\n    raise SystemExit(1)\n', encoding='utf-8')
    (d_dep / 'job.py').write_text('from helper_mod import emit\nemit()\n', encoding='utf-8')
    mem_dep = MemoryService(InMemoryMemoryRepository())
    trace_dep = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            tool_call('write_file', path='helper_mod.py', content="from pathlib import Path\ndef emit():\n    Path('out').write_text('expected')\n"),
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        build_registry(d_dep, LocalPytestRunner(d_dep), mem_dep),
        mem_dep,
        InMemoryReactTraceRepository(),
        acceptance_command=f'{sys.executable} job.py',
        final_verifier=verify_out,
        expected_artifacts=['out'],
    ).run(paper_title='P', workspace_path=str(d_dep), objective='Generate out')
    assert trace_dep.status == 'COMPLETED'
    v_dep = trace_dep.working_memory_snapshot['verification']
    assert v_dep['repair_relevance'] == 'auditable_scope_change'
    assert 'helper_mod.py' in v_dep['relevant_changed_files']
    assert trace_dep.episode_memory_id is not None
    assert len(await mem_dep.repository.list_episodes()) == 1

    # 5) First-run success still records 0 repair memories.
    d_first = tmp_path / 'first_run_ok'
    d_first.mkdir()
    (d_first / 'job.py').write_text("from pathlib import Path\nPath('out').write_text('expected')\n", encoding='utf-8')
    mem_first = MemoryService(InMemoryMemoryRepository())
    trace_first = await ReactAgentEngine(
        ScriptedPlanner([
            tool_call('run_acceptance'),
            finish_call(),
        ]),
        build_registry(d_first, LocalPytestRunner(d_first), mem_first),
        mem_first,
        InMemoryReactTraceRepository(),
        acceptance_command=f'{sys.executable} job.py',
        final_verifier=verify_out,
        expected_artifacts=['out'],
    ).run(paper_title='P', workspace_path=str(d_first), objective='Generate out')
    assert trace_first.status == 'COMPLETED'
    assert trace_first.working_memory_snapshot['verification']['objective_verified'] is True
    assert trace_first.episode_memory_id is None
    assert await mem_first.repository.list_episodes() == []
