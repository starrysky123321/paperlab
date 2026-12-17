import asyncio
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from module_agent.auth.api.dependencies import CurrentUser
from module_agent.memory.adapters.database.repository import SqlAlchemyMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.working_memory import WorkingMemory
from module_agent.react.adapters.database.repository import SqlAlchemyReactTraceRepository
from module_agent.react.adapters.environment_tools import ENVIRONMENT_TOOLS, EnvironmentSession
from module_agent.react.adapters.llm_planner import build_llm_react_planner
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner, LocalSubprocessSandboxRunner
from module_agent.react.adapters.tools import (
    EditFileTool,
    ListDirTool,
    PinFactTool,
    ReadFileTool,
    RecallMemoryTool,
    RunAcceptanceTool,
    RunInSandboxTool,
    SearchCodeTool,
    WriteFileTool,
)
import os
import tempfile
from module_agent.react.adapters.workspace import (
    cleanup_managed_workspaces,
    prepare_isolated_artifact_workspace,
    prepare_reproduction_workspace,
    validate_github_url,
)
from module_agent.react.application.engine import ReactAgentEngine
from module_agent.react.application.experiment import IndependentReplay, plan_experiment
from module_agent.react.application.verification import VerificationContract, normalize_expected_artifacts
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactPlanner, ReactRunTrace
from module_agent.shared.config import app_settings
from module_agent.shared.database.session import async_session_factory

react_router = APIRouter(prefix='/react', tags=['react'])
_background_tasks: set[asyncio.Task] = set()
_active_tasks: dict[str, asyncio.Task[Any]] = {}


async def get_react_session():
    async with async_session_factory() as session:
        yield session


def get_owner_id(user: CurrentUser) -> str:
    return user.id


Owner = Annotated[str, Depends(get_owner_id)]


def account_root(section: str, owner_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", owner_id):
        raise HTTPException(status_code=403, detail="Invalid workspace owner")
    root = Path("workspaces", section, owner_id).absolute()
    if root.resolve() != root:
        raise HTTPException(status_code=403, detail="Invalid workspace root")
    return root


@react_router.get('/tools')
async def list_tools():
    return [
        {'name': t.name, 'description': t.description, 'input_schema': t.input_schema}
        for t in (
            ListDirTool,
            ReadFileTool,
            SearchCodeTool,
            EditFileTool,
            WriteFileTool,
            RunInSandboxTool,
            RunAcceptanceTool,
            RecallMemoryTool,
            PinFactTool,
            *(ENVIRONMENT_TOOLS if app_settings.react_environment_root else ()),
        )
    ]


@react_router.get('/traces', response_model=list[ReactRunTrace])
async def list_traces(owner_id: Owner, session: Annotated[AsyncSession, Depends(get_react_session)], limit: int = Query(20, ge=1, le=100)):
    return await SqlAlchemyReactTraceRepository(session, owner_id).list_recent(limit)


@react_router.get('/traces/{trace_id}', response_model=ReactRunTrace)
async def get_trace(trace_id: str, owner_id: Owner, session: Annotated[AsyncSession, Depends(get_react_session)]):
    trace = await SqlAlchemyReactTraceRepository(session, owner_id).get(trace_id)
    if trace is None: raise HTTPException(status_code=404, detail='Trace not found')
    return trace


@react_router.post('/traces/{trace_id}/cancel', response_model=ReactRunTrace)
async def cancel_trace(trace_id: str, owner_id: Owner, session: Annotated[AsyncSession, Depends(get_react_session)]):
    repository = SqlAlchemyReactTraceRepository(session, owner_id)
    trace = await repository.get(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail='Trace not found')
    task = _active_tasks.get(trace_id)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await session.rollback()
        trace = await repository.get(trace_id) or trace
    if trace.status == 'RUNNING':
        trace = await repository.save(trace.model_copy(update={'status': 'CANCELLED', 'final_summary': 'Cancelled by user', 'finished_at': datetime.now(timezone.utc)}))
    return trace


class CleanupRequest(BaseModel):
    trace_id: str | None = None


@react_router.post('/workspaces/cleanup')
async def cleanup_workspaces(owner_id: Owner, session: Annotated[AsyncSession, Depends(get_react_session)], request: CleanupRequest | None = None):
    active = await SqlAlchemyReactTraceRepository(session, owner_id).running_ids()
    active.update(_active_tasks)
    return cleanup_managed_workspaces(account_root('reproduction', owner_id), active_trace_ids=active, trace_id=request.trace_id if request else None)


class ReproduceRequest(BaseModel):
    paper_title: str
    repo_url: str | None = None
    pdf_url: str | None = None
    workspace_path: str | None = None
    objective: str | None = None
    acceptance_command: str | None = None
    expected_artifacts: list[str] | None = None
    max_steps: int = Field(default=10, ge=1, le=25)
    sandbox_mode: Literal['auto', 'docker', 'local'] = 'auto'
    network_mode: Literal['none', 'bridge'] = 'none'
    cpu_limit: float = Field(default=1.0, ge=0.25, le=8.0)
    memory_limit_mb: int = Field(default=1024, ge=256, le=16384)
    command_timeout_seconds: int = Field(default=60, ge=10, le=600)
    async_mode: bool = False
    selected_source_id: str | None = Field(default=None, min_length=1, max_length=255)
    experiment_protocol: Literal['levenshtein-distance-v1'] | None = None

    def check_protocol(self) -> None:
        if not self.experiment_protocol:
            return
        if not app_settings.react_environment_root or self.sandbox_mode == 'local' or self.network_mode != 'none':
            raise ValueError('Independent replay requires managed offline Docker')
        if self.acceptance_command is not None or self.expected_artifacts is not None:
            raise ValueError('The experiment protocol owns the acceptance command and output contract')


def authorize_execution(request: ReproduceRequest, owner_id: str) -> None:
    if request.sandbox_mode == "local":
        raise HTTPException(status_code=403, detail="Account executions require Docker")
    if request.workspace_path:
        root = account_root("inputs", owner_id)
        path = (root / request.workspace_path).resolve()
        if path == root or not path.is_relative_to(root):
            raise HTTPException(status_code=403, detail="Choose a folder inside your own inputs directory")
        request.workspace_path = str(path)


async def validate_workspace(request: ReproduceRequest) -> None:
    try:
        request.check_protocol()
        if app_settings.react_environment_root:
            storage = app_settings.react_environment_root.resolve()
            work = Path(request.workspace_path or 'workspaces/reproduction').expanduser().resolve()
            if work.is_relative_to(storage) or storage.is_relative_to(work):
                raise ValueError('Environment storage must be outside the workspace')
        if request.repo_url:
            validate_github_url(request.repo_url)
        if request.workspace_path and not Path(request.workspace_path).expanduser().resolve().is_dir():
            raise ValueError('workspace_path must be an existing directory')
        if request.acceptance_command is not None and not request.acceptance_command.strip():
            raise ValueError('acceptance_command cannot be blank')
        if request.expected_artifacts is not None:
            base = Path(request.workspace_path).expanduser().resolve() if request.workspace_path else Path('workspaces/reproduction/_check').resolve()
            normalize_expected_artifacts(base, request.expected_artifacts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def get_react_planner() -> ReactPlanner:
    if not app_settings.qwen_api_key.strip():
        raise HTTPException(status_code=503, detail='Set QWEN_API_KEY or QWEN_API_KEY_FILE to use ReAct reproduction')
    if not app_settings.qwen_base_url.strip():
        raise HTTPException(status_code=503, detail='Set QWEN_BASE_URL to use ReAct reproduction')
    return build_llm_react_planner()


async def get_react_final_verifier() -> Callable[[Path], Awaitable[bool]] | None:
    """Inject an optional trusted blind verifier for independent objective checks."""
    return None


async def get_react_verifier_contract() -> VerificationContract:
    """Server-trusted verification contract distinguishing artifact-producing vs explicit non-file computational runs."""
    return 'default'


async def _execute(
    request: ReproduceRequest,
    planner: ReactPlanner,
    session: AsyncSession,
    trace_id: str,
    owner_id: str,
    final_verifier: Callable[[Path], Awaitable[bool]] | None = None,
    verification_contract: VerificationContract = 'default',
) -> ReactRunTrace:
    request.check_protocol()
    objective = request.objective or f'Reproduce {request.paper_title}'
    acceptance_command = request.acceptance_command
    artifact_provenance = 'in_place'
    workspace = await prepare_reproduction_workspace(trace_id=trace_id, repo_url=request.repo_url, workspace_path=request.workspace_path, base_dir=account_root('reproduction', owner_id), paper_title=request.paper_title, objective=objective, pdf_url=request.pdf_url)
    if request.workspace_path and request.expected_artifacts:
        expected_rels = normalize_expected_artifacts(workspace, request.expected_artifacts)
        if any((workspace / rel).exists() for rel in expected_rels):
            default_base = account_root('reproduction', owner_id)
            candidate_dest = (default_base / trace_id).resolve()
            isolated_base = (
                Path(tempfile.gettempdir()) / f'react_isolated_{os.getpid()}'
                if (candidate_dest.is_relative_to(workspace) or workspace.is_relative_to(candidate_dest))
                else default_base
            )
            workspace = prepare_isolated_artifact_workspace(
                trace_id=trace_id,
                source_workspace=workspace,
                expected_artifacts=expected_rels,
                base_dir=isolated_base,
            )
            artifact_provenance = 'isolated_working_copy'
    memory = MemoryService(SqlAlchemyMemoryRepository(session, owner_id=owner_id))
    use_docker = request.sandbox_mode != 'local'
    runner = DockerSandboxRunner(workspace, image=app_settings.validation_sandbox_image or 'python:3.11', network_mode=request.network_mode, cpu_limit=request.cpu_limit, memory_limit_mb=request.memory_limit_mb, command_timeout_seconds=request.command_timeout_seconds) if use_docker else LocalSubprocessSandboxRunner(workspace, command_timeout_seconds=request.command_timeout_seconds)
    environment_tools = []
    root = app_settings.react_environment_root
    if root and isinstance(runner, DockerSandboxRunner) and request.network_mode == 'none':
        runner = EnvironmentSession(root, runner)
        environment_tools = [tool(runner) for tool in ENVIRONMENT_TOOLS]
    if request.experiment_protocol:
        if not isinstance(runner, EnvironmentSession) or final_verifier is not None or verification_contract != 'default':
            raise ValueError('Conflicting independent verification configuration')
        planning = build_llm_react_planner(stage='experiment_planning')
        plan = await plan_experiment(workspace, objective, planning.completion)
        final_verifier = IndependentReplay(plan, runner)
        verification_contract = 'non_file_computation'
        acceptance_command = plan.command
        objective = plan.objective
    registry = ToolRegistry([
        *environment_tools,
        ListDirTool(workspace), ReadFileTool(workspace), SearchCodeTool(workspace),
        EditFileTool(workspace), WriteFileTool(workspace), RunInSandboxTool(runner, command_timeout_seconds=request.command_timeout_seconds), RecallMemoryTool(memory),
        PinFactTool(WorkingMemory(objective=objective)),
    ])
    engine = ReactAgentEngine(
        planner,
        registry,
        memory,
        SqlAlchemyReactTraceRepository(session, owner_id),
        max_steps=request.max_steps,
        acceptance_command=acceptance_command,
        final_verifier=final_verifier,
        expected_artifacts=request.expected_artifacts,
        verification_contract=verification_contract,
        artifact_provenance=artifact_provenance,
    )
    trace = await engine.run(
        paper_title=request.paper_title, workspace_path=str(workspace), objective=objective,
        repo_url=request.repo_url, trace_id=trace_id,
    )
    snapshot = trace.working_memory_snapshot
    experiment = snapshot.get("experiment", {})
    if (
        request.selected_source_id and request.experiment_protocol
        and trace.status == "COMPLETED"
        and snapshot.get("verification", {}).get("objective_verified") is True
        and experiment.get("protocol") == request.experiment_protocol
        and experiment.get("status") == "passed"
    ):
        # The trace is already durable. A feedback outage must not turn it into a failed run.
        try:
            async with session.begin():
                await memory.record_verified_objective(
                    owner_id, request.selected_source_id, trace.paper_title,
                    request.experiment_protocol, trace.trace_id,
                )
        except Exception:
            logging.getLogger(__name__).exception("Failed to record verified objective for %s", trace.trace_id)
    return trace


async def _run_background(
    request: ReproduceRequest,
    planner: ReactPlanner,
    trace: ReactRunTrace,
    owner_id: str,
    final_verifier: Callable[[Path], Awaitable[bool]] | None = None,
    verification_contract: VerificationContract = 'default',
) -> None:
    async with async_session_factory() as session:
        try:
            await _execute(
                request,
                planner,
                session,
                trace.trace_id,
                owner_id,
                final_verifier=final_verifier,
                verification_contract=verification_contract,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception('Background ReAct reproduction failed')
            await session.rollback()
            repository = SqlAlchemyReactTraceRepository(session, owner_id)
            latest = await repository.get(trace.trace_id) or trace
            await repository.save(latest.model_copy(update={'status': 'FAILED', 'final_summary': str(exc), 'finished_at': datetime.now(timezone.utc)}))


@react_router.post('/reproduce', response_model=ReactRunTrace)
async def reproduce(
    request: ReproduceRequest,
    owner_id: Owner,
    planner: Annotated[ReactPlanner, Depends(get_react_planner)],
    session: Annotated[AsyncSession, Depends(get_react_session)],
    final_verifier: Annotated[Callable[[Path], Awaitable[bool]] | None, Depends(get_react_final_verifier)] = None,
    verification_contract: Annotated[VerificationContract, Depends(get_react_verifier_contract)] = 'default',
):
    authorize_execution(request, owner_id)
    await validate_workspace(request)
    trace_id = str(uuid4())
    if request.async_mode:
        objective = request.objective or f'Reproduce {request.paper_title}'
        trace = ReactRunTrace(trace_id=trace_id, paper_title=request.paper_title, workspace_path=str(Path(request.workspace_path).expanduser().resolve()) if request.workspace_path else str(account_root('reproduction', owner_id) / trace_id), status='RUNNING', steps_taken=0, max_steps=request.max_steps, working_memory_snapshot=WorkingMemory(objective=objective).to_checkpoint_dict(), created_at=datetime.now(timezone.utc))
        await SqlAlchemyReactTraceRepository(session, owner_id).save(trace)
        async def run_registered():
            try:
                await _run_background(
                    request, planner, trace, owner_id,
                    final_verifier=final_verifier, verification_contract=verification_contract,
                )
            finally:
                _active_tasks.pop(trace_id, None)

        task = asyncio.create_task(run_registered())
        _active_tasks[trace_id] = task
        task.add_done_callback(lambda _: _active_tasks.pop(trace_id, None))
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        return trace
    try:
        return await _execute(
            request,
            planner,
            session,
            trace_id,
            owner_id,
            final_verifier=final_verifier,
            verification_contract=verification_contract,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
