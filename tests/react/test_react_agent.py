import pytest
from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository
from module_agent.react.adapters.tools import ListDirTool, ReadFileTool, EditFileTool, WriteFileTool, RunInSandboxTool, RecallMemoryTool, SandboxRunOutput
from module_agent.react.application.engine import ReactAgentEngine
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactDecision


@pytest.fixture
def anyio_backend(): return "asyncio"


class Planner:
    def __init__(self, decisions): self.decisions = iter(decisions)
    async def decide(self, prompt_context, tool_schemas, step, max_steps): return next(self.decisions)


def call(name, **args): return ReactDecision(thought='Investigate', action='tool', tool_name=name, tool_args=args)


class Runner:
    def __init__(self, root): self.root = root; self.calls = 0
    async def run(self, command, timeout_seconds):
        self.calls += 1
        namespace = {}
        try:
            exec((self.root / 'sample.py').read_text(), namespace)
            assert namespace['value']() == 1
            return SandboxRunOutput(stdout='1 passed in 0.01s\n', exit_code=0)
        except AssertionError:
            return SandboxRunOutput(stderr='AssertionError', exit_code=1)


@pytest.mark.anyio
async def test_full_reproduction(tmp_path):
    (tmp_path / 'sample.py').write_text('def value():\n    return 0\n')
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 'test_sample.py').write_text('import sample\n\ndef test_value():\n    assert sample.value() == 1\n')
    service = MemoryService(InMemoryMemoryRepository())
    await service.remember_episode(paper_title='Previous', error_signature='AssertionError', error_category='assertion', root_cause='wrong value', fix_strategy='correct value')
    runner = Runner(tmp_path)
    registry = ToolRegistry([ListDirTool(tmp_path), ReadFileTool(tmp_path), RunInSandboxTool(runner), RecallMemoryTool(service), EditFileTool(tmp_path)])
    command = 'python -m pytest -q tests/test_sample.py'
    planner = Planner([
        call('list_dir'),
        call('read_file', path='sample.py'),
        call('run_acceptance'),
        call('recall_memory', query='AssertionError'),
        call('edit_file', path='sample.py', target='return 0', replacement='return 1'),
        call('run_acceptance'),
        ReactDecision(thought='verified', action='finish', final_summary='Fixed', root_cause='Wrong value', fix_strategy='Return one'),
    ])
    repository = InMemoryReactTraceRepository()
    async def final_verifier(root):
        return 'return 1' in (root / 'sample.py').read_text()
    engine = ReactAgentEngine(planner, registry, service, repository, acceptance_command=command, final_verifier=final_verifier)
    trace = await engine.run(paper_title='Paper', workspace_path=str(tmp_path), objective='Fix assertion')
    assert trace.status == 'COMPLETED' and trace.steps_taken == 7
    assert 'return 1' in (tmp_path / 'sample.py').read_text()
    assert (await repository.get(trace.trace_id)) == trace
    episode = await service.repository.get_episode(trace.episode_memory_id)
    assert trace.working_memory_snapshot['verification']['objective_verified'] is True and trace.final_summary == 'Fixed'
    assert episode.verified and episode.root_cause == 'Wrong value'


@pytest.mark.anyio
async def test_frozen_and_traversal(tmp_path):
    (tmp_path / 'tests').mkdir()
    path = tmp_path / 'tests/test_sample.py'
    path.write_text('original')
    registry = ToolRegistry([EditFileTool(tmp_path), WriteFileTool(tmp_path), ReadFileTool(tmp_path)])
    result = await registry.dispatch('edit_file', {'path': 'tests/test_sample.py', 'target': 'original', 'replacement': 'cheat'})
    assert not result.success and 'Anti-cheat' in result.error and path.read_text() == 'original'
    result = await registry.dispatch('write_file', {'path': 'tests/test_sample.py', 'content': 'cheat'})
    assert not result.success and 'Anti-cheat' in result.error and path.read_text() == 'original'
    result = await registry.dispatch('write_file', {'path': '../secret.txt', 'content': 'escape'})
    assert not result.success and 'traversal' in result.error
    result = await registry.dispatch('write_file', {'path': 'tests/test_new.py', 'content': 'new'})
    assert result.success and (tmp_path / 'tests/test_new.py').read_text() == 'new'
    result = await registry.dispatch('read_file', {'path': '../secret.txt'})
    assert not result.success and 'traversal' in result.error


@pytest.mark.anyio
async def test_repeat_guard_and_environment_fault(tmp_path):
    class FaultRunner:
        calls = 0
        async def run(self, command, timeout_seconds):
            self.calls += 1
            return SandboxRunOutput(stdout='', stderr='Docker daemon unavailable', exit_code=1)
    service = MemoryService(InMemoryMemoryRepository())
    runner = FaultRunner()
    registry = ToolRegistry([ListDirTool(tmp_path), RunInSandboxTool(runner)])
    planner = Planner([call('list_dir'), call('list_dir'), call('run_in_sandbox', command='test')])
    trace = await ReactAgentEngine(planner, registry, service, InMemoryReactTraceRepository()).run(paper_title='P', workspace_path=str(tmp_path), objective='Fix')
    assert trace.status == 'ABORTED_ENV_FAULT' and trace.steps_taken == 3 and runner.calls == 1
    assert 'Repeated identical' in trace.working_memory_snapshot['recent_steps'][1]['observation']


@pytest.mark.anyio
async def test_reproduce_route(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    async def planner_override():
        return Planner([ReactDecision(thought='Done', action='abort', final_summary='Stopped')])

    async def session_override():
        return None

    app.dependency_overrides[router.get_react_planner] = planner_override
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session_override
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda session, owner_id: InMemoryReactTraceRepository())
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        assert 'post' in (await client.get('/openapi.json')).json()['paths']['/api/v1/react/reproduce']
        response = await client.post('/api/v1/react/reproduce', json={'paper_title': 'P', 'workspace_path': str(tmp_path / 'missing')})
        assert response.status_code == 400
        response = await client.post('/api/v1/react/reproduce', json={'paper_title': 'P', 'workspace_path': str(tmp_path)})
        assert response.status_code == 200
        assert response.json()['status'] == 'FAILED'


def test_docker_command_security(tmp_path):
    from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner

    (tmp_path / 'tests').mkdir()
    command = DockerSandboxRunner(tmp_path).build_docker_command('pytest')
    for flag in ('--read-only', '--network=none', '--cap-drop=ALL',
                 '--security-opt=no-new-privileges', '--pids-limit=128',
                 '--memory=1024m', '--cpus=1', '--tmpfs'):
        assert flag in command
    assert f'{tmp_path}/tests:/workspace/tests:ro' in command


def test_github_url_validation():
    from module_agent.react.adapters.workspace import validate_github_url

    assert validate_github_url('https://github.com/org/repo')
    assert validate_github_url('https://github.com/org/repo.git')
    for url in ('file:///etc/passwd', 'http://127.0.0.1/x', 'https://github.com/org/repo;echo'):
        with pytest.raises(ValueError):
            validate_github_url(url)


@pytest.mark.anyio
async def test_repo_route_persists_each_step(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    class RecordingRepository(InMemoryReactTraceRepository):
        def __init__(self):
            super().__init__()
            self.saved = []
        async def save(self, trace):
            self.saved.append(trace.model_copy(deep=True))
            return await super().save(trace)

    repository = RecordingRepository()
    async def prepare(**kwargs):
        assert kwargs['repo_url'] == 'https://github.com/org/repo'
        return tmp_path
    async def planner():
        return Planner([call('list_dir'), ReactDecision(thought='Done', action='abort')])
    async def session():
        return None
    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_react_planner] = planner
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session
    monkeypatch.setattr(router, 'prepare_reproduction_workspace', prepare)
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda session, owner_id: repository)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/v1/react/reproduce', json={'paper_title': 'P', 'repo_url': 'https://github.com/org/repo', 'sandbox_mode': 'local'})
    assert response.status_code == 200
    assert [(trace.status, trace.steps_taken) for trace in repository.saved] == [('RUNNING', 1), ('RUNNING', 2), ('FAILED', 2)]
    assert all(trace.trace_id == response.json()['trace_id'] for trace in repository.saved)
    assert repository.saved[0].working_memory_snapshot['recent_steps'][0]['action_name'] == 'list_dir'


@pytest.mark.anyio
async def test_async_route_creates_running_trace(tmp_path, monkeypatch):
    import asyncio
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    repository = InMemoryReactTraceRepository()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def background(request, planner, trace, owner_id, **kwargs):
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=5)

    async def planner():
        return Planner([])

    async def session():
        return None

    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_react_planner] = planner
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda session, owner_id: repository)
    monkeypatch.setattr(router, '_run_background', background)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/v1/react/reproduce', json={'paper_title': 'P', 'workspace_path': str(tmp_path), 'async_mode': True})
        assert response.status_code == 200
        assert response.json()['status'] == 'RUNNING'
        assert (await repository.get(response.json()['trace_id'])).steps_taken == 0
        await asyncio.wait_for(entered.wait(), timeout=5)
        release.set()
        await asyncio.wait_for(asyncio.gather(*router._background_tasks), timeout=5)


@pytest.mark.anyio
async def test_scratch_reproduction_route(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda session, owner_id: InMemoryReactTraceRepository())
    async def planner():
        return Planner([call('write_file', path='prototype/main.py', content='print(42)\n'),
                        ReactDecision(thought='Done', action='abort')])
    async def session():
        return None
    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_react_planner] = planner
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        assert 'write_file' in [tool['name'] for tool in (await client.get('/api/v1/react/tools')).json()]
        response = await client.post('/api/v1/react/reproduce', json={'paper_title': 'Scratch paper'})
    assert response.status_code == 200
    workspace = tmp_path / 'workspaces/reproduction/fixture' / response.json()['trace_id']
    context = (workspace / 'PAPER_CONTEXT.md').read_text()
    assert 'Scratch paper' in context and 'write_file' in context and 'run_in_sandbox' in context
    assert (workspace / 'prototype/main.py').read_text() == 'print(42)\n'


@pytest.mark.anyio
async def test_cancel_running_trace(tmp_path, monkeypatch):
    import asyncio
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router

    repository = InMemoryReactTraceRepository()
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def background(request, planner, trace, owner_id, **kwargs):
        entered.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=5)
        finally:
            cancelled.set()

    class Session:
        async def rollback(self): pass

    async def session(): return Session()
    async def planner(): return Planner([])
    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session
    app.dependency_overrides[router.get_react_planner] = planner
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda session, owner_id: repository)
    monkeypatch.setattr(router, '_run_background', background)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/v1/react/reproduce', json={'paper_title': 'P', 'workspace_path': str(tmp_path), 'async_mode': True})
        trace_id = response.json()['trace_id']
        await asyncio.wait_for(entered.wait(), timeout=5)
        response = await client.post(f'/api/v1/react/traces/{trace_id}/cancel')
        assert response.status_code == 200
        assert response.json()['status'] == 'CANCELLED'
        assert response.json()['final_summary'] == 'Cancelled by user'
        assert cancelled.is_set() and trace_id not in router._active_tasks
        assert (await client.post('/api/v1/react/traces/missing/cancel')).status_code == 404


@pytest.mark.anyio
async def test_cleanup_route_skips_running_and_outside(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from module_agent.react.api import router
    from module_agent.react.domain.trace import ReactRunTrace

    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'workspaces/reproduction/fixture'
    for name in ('finished', 'active'):
        (root / name).mkdir(parents=True)
        (root / name / 'file').write_bytes(b'1234')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'keep').write_text('keep')
    (root / 'link').symlink_to(outside, target_is_directory=True)
    repository = InMemoryReactTraceRepository()
    await repository.save(ReactRunTrace(trace_id='active', paper_title='P', workspace_path=str(root / 'active'), status='RUNNING', steps_taken=0, max_steps=10, working_memory_snapshot={}, created_at=datetime.now(timezone.utc)))
    async def session(): return None
    app = FastAPI()
    app.include_router(router.react_router, prefix='/api/v1')
    app.dependency_overrides[router.get_owner_id] = lambda: "fixture"
    monkeypatch.setattr(router, "authorize_execution", lambda request, owner_id: None)
    app.dependency_overrides[router.get_react_session] = session
    monkeypatch.setattr(router, 'SqlAlchemyReactTraceRepository', lambda session, owner_id: repository)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/v1/react/workspaces/cleanup')
        assert response.json() == {'removed_count': 1, 'freed_bytes': 4}
        assert (root / 'active/file').exists() and (outside / 'keep').exists()
        assert (await client.post('/api/v1/react/workspaces/cleanup', json={'trace_id': '../outside'})).json()['removed_count'] == 0


def test_custom_docker_settings(tmp_path):
    from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
    from module_agent.react.api.router import ReproduceRequest

    request = ReproduceRequest(paper_title='P', network_mode='bridge', cpu_limit=2.0, memory_limit_mb=2048, command_timeout_seconds=120)
    runner = DockerSandboxRunner(tmp_path, network_mode=request.network_mode, cpu_limit=request.cpu_limit, memory_limit_mb=request.memory_limit_mb, command_timeout_seconds=request.command_timeout_seconds)
    command = runner.build_docker_command('pytest')
    assert {'--network=bridge', '--cpus=2', '--memory=2048m'} <= set(command)
    assert runner.command_timeout_seconds == 120
