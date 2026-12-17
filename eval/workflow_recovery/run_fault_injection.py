"""Deterministic offline fault-injection runner for production workflow, workers, and outbox relays.

Exercises real production state machine, workers, outbox relays, and RabbitMQ consumer
message-processing logic against controllable in-memory stores and synthetic clocks.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

from module_agent.bootstrap.factories.validation_agent import build_validation_agent
from module_agent.code.adapters.messaging.completion import (
    RabbitMQCodeCompletionConsumer,
)
from module_agent.code.adapters.messaging.job_consumer import RabbitMQCodeJobConsumer
from module_agent.code.application.run import CodeRunService
from module_agent.code.domain.artifact import (
    CodeArtifact,
    CodeArtifactOrigin,
    CodeArtifactStatus,
    ReproductionPlan,
)
from module_agent.code.domain.events import CodeCompletedEvent
from module_agent.code.domain.jobs import CodeJob, ComputeTarget
from module_agent.code.domain.request import CodeAgentRequest, CodePaperInput
from module_agent.code.domain.run import CodeRun
from module_agent.code.workers.code import CodeWorker
from module_agent.code.workers.completion import CodeCompletionWorker
from module_agent.code.workers.outbox import CodeOutboxRelay
from module_agent.literature.adapters.messaging.completion_consumer import (
    RabbitMQLiteratureCompletionConsumer,
)
from module_agent.literature.application.selection import PaperSelectionService
from module_agent.literature.domain.events import LiteratureCompletedEvent
from module_agent.literature.domain.jobs import LiteratureJob
from module_agent.literature.domain.run import LiteratureRunStatus
from module_agent.literature.domain.selection import PaperSelection
from module_agent.literature.workers.completion import LiteratureCompletionWorker
from module_agent.literature.workers.outbox import LiteratureOutboxRelay
from module_agent.validation.application.run import ValidationRunService
from module_agent.validation.domain import ValidationRun, ValidationRunRepository
from module_agent.workflow.coordinator import ModuleWorkflowCoordinator
from module_agent.workflow.domain import PaperSelectionRequest
from module_agent.workflow.graph import ModuleBuildWorkflow
from module_agent.workflow.lifecycle import ModuleWorkflowRun
from module_agent.workflow.lifecycle_service import ModuleWorkflowLifecycleService
from module_agent.workflow.service import ModuleWorkflowService
from module_agent.workflow.state_store import (
    InMemoryWorkflowStateStore,
    WorkflowNode,
    WorkflowSnapshot,
)

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS_PATH = ROOT / "eval" / "workflow_recovery" / "scenarios.json"

SELECTION = PaperSelectionRequest(
    selected_paper_ids=[51],
    code_requirements="Use PyTorch",
)
PAPER = CodePaperInput(
    paper_id=51,
    source="openalex",
    source_id="W51",
    title="Paper 51",
)
ARTIFACT = CodeArtifact(
    paper_id=51,
    origin=CodeArtifactOrigin.REPRODUCTION_PLAN,
    status=CodeArtifactStatus.REPRODUCTION_PLANNED,
    reproduction_plan=ReproductionPlan(
        research_problem="Problem 51",
        implementation_steps=["Implement method"],
    ),
)


class SimulatedCrash(BaseException):
    """Deterministic process-exit fault."""


class ControllableClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 15, 8, 0, 0, tzinfo=timezone.utc)

    def advance(self, seconds: int) -> None:
        self.now = self.now + timedelta(seconds=seconds)


@dataclass
class _OutboxRow:
    message_id: str
    payload: Any
    available_at: datetime
    published_at: datetime | None = None


class InMemoryCodeJobOutbox:
    """Controllable in-memory mirror of SqlAlchemyCodeJobOutbox with 30s lease."""

    def __init__(self, clock: ControllableClock) -> None:
        self.clock = clock
        self._by_key: dict[tuple[int, int], _OutboxRow] = {}
        self._by_msg: dict[str, _OutboxRow] = {}
        self.fail_mark_published_once = False

    async def enqueue(
        self,
        request: CodeAgentRequest,
        *,
        attempt: int,
        trace_id: UUID,
        compute_target: ComputeTarget = ComputeTarget.CPU,
        message_id: str | None = None,
    ) -> str:
        key = (request.literature_run_id, attempt)
        if key in self._by_key:
            return self._by_key[key].message_id
        mid = message_id or uuid4().hex
        job = CodeJob(
            request=request,
            attempt=attempt,
            trace_id=trace_id,
            compute_target=compute_target,
            message_id=mid,
        )
        row = _OutboxRow(message_id=mid, payload=job, available_at=self.clock.now)
        self._by_key[key] = row
        self._by_msg[mid] = row
        return mid

    async def claim_next(
        self,
        *,
        compute_target: ComputeTarget | None = None,
    ) -> CodeJob | None:
        eligible = [
            row
            for row in self._by_msg.values()
            if row.published_at is None
            and row.available_at <= self.clock.now
            and (
                compute_target is None
                or row.payload.compute_target is compute_target
            )
        ]
        if not eligible:
            return None
        eligible.sort(key=lambda r: (r.available_at, r.message_id))
        chosen = eligible[0]
        chosen.available_at = self.clock.now + timedelta(seconds=30)
        return chosen.payload

    async def mark_published(self, message_id: str) -> None:
        if self.fail_mark_published_once:
            self.fail_mark_published_once = False
            raise SimulatedCrash("Crash after broker publish before mark_published")
        row = self._by_msg.get(message_id)
        if row is not None and row.published_at is None:
            row.published_at = self.clock.now


class InMemoryLiteratureJobOutbox:
    """Controllable in-memory mirror of SqlAlchemyLiteratureJobOutbox with 30s lease."""

    def __init__(self, clock: ControllableClock) -> None:
        self.clock = clock
        self._by_run: dict[int, _OutboxRow] = {}
        self._by_msg: dict[str, _OutboxRow] = {}

    async def dispatch(
        self,
        run_id: int,
        resume_workflow: bool = True,
        trace_id: UUID | None = None,
    ) -> str:
        if run_id in self._by_run:
            return self._by_run[run_id].message_id
        mid = f"lit-msg-{run_id}"
        job = LiteratureJob(
            run_id=run_id,
            resume_workflow=resume_workflow,
            trace_id=trace_id,
            message_id=mid,
        )
        row = _OutboxRow(message_id=mid, payload=job, available_at=self.clock.now)
        self._by_run[run_id] = row
        self._by_msg[mid] = row
        return mid

    async def claim_next(self) -> LiteratureJob | None:
        eligible = [
            row
            for row in self._by_msg.values()
            if row.published_at is None and row.available_at <= self.clock.now
        ]
        if not eligible:
            return None
        eligible.sort(key=lambda r: (r.available_at, r.message_id))
        chosen = eligible[0]
        chosen.available_at = self.clock.now + timedelta(seconds=30)
        return chosen.payload

    async def mark_published(self, message_id: str) -> None:
        row = self._by_msg.get(message_id)
        if row is not None and row.published_at is None:
            row.published_at = self.clock.now


class InMemoryCodeJobInbox:
    def __init__(self) -> None:
        self._seen: set[tuple[int, str]] = set()

    async def has_processed(self, literature_run_id: int, message_id: str) -> bool:
        return (literature_run_id, message_id) in self._seen

    async def record_processed(
        self,
        literature_run_id: int,
        message_id: str,
        *,
        attempt: int,
    ) -> bool:
        key = (literature_run_id, message_id)
        if key in self._seen:
            return False
        self._seen.add(key)
        return True


class InMemoryCodeRunRepository:
    def __init__(self, *, read_delay_seconds: float = 0.0) -> None:
        self._by_id: dict[int, CodeRun] = {}
        self._by_exec: dict[tuple[int, int], CodeRun] = {}
        self._seq = 100
        self._read_delay_seconds = read_delay_seconds

    async def get_by_execution(
        self, literature_run_id: int, attempt: int
    ) -> CodeRun | None:
        if self._read_delay_seconds > 0:
            await asyncio.sleep(self._read_delay_seconds)
        return self._by_exec.get((literature_run_id, attempt))

    async def get_by_id(self, run_id: int) -> CodeRun | None:
        return self._by_id.get(run_id)

    async def list_by_literature_run(self, literature_run_id: int) -> list[CodeRun]:
        return [
            r for r in self._by_id.values() if r.literature_run_id == literature_run_id
        ]

    async def save(self, run: CodeRun) -> CodeRun:
        if run.id is None:
            self._seq += 1
            run = run.model_copy(update={"id": self._seq})
        assert run.id is not None
        self._by_id[run.id] = run
        self._by_exec[(run.literature_run_id, run.attempt)] = run
        return run


class ScenarioEnv:
    """Durable backing stores + factory methods that rebuild fresh service/worker instances."""

    def __init__(
        self,
        run_id: int,
        tmp_dir: Path,
        *,
        fail_first_validation_attempt: bool = False,
        code_delay_seconds: float = 0.0,
        repo_read_delay_seconds: float = 0.0,
    ) -> None:
        self.run_id = run_id
        self.tmp_dir = tmp_dir
        self.clock = ControllableClock()
        self.state_store = InMemoryWorkflowStateStore()
        self.lifecycles: dict[int, ModuleWorkflowRun] = {}
        self.selections: dict[int, PaperSelection] = {}
        self.lit_outbox = InMemoryLiteratureJobOutbox(self.clock)
        self.code_outbox = InMemoryCodeJobOutbox(self.clock)
        self.code_inbox = InMemoryCodeJobInbox()
        self.code_repo = InMemoryCodeRunRepository(
            read_delay_seconds=repo_read_delay_seconds
        )
        self.validation_runs: dict[int, ValidationRun] = {}

        # Brokers capturing published jobs/events
        self.lit_broker_queue: list[LiteratureJob] = []
        self.code_broker_queue: list[CodeJob] = []
        self.code_completed_events: list[CodeCompletedEvent] = []

        # Logical side-effect & delivery counters
        self.code_agent_executions = 0
        self.validation_agent_executions = 0
        self.selection_writes = 0
        self.code_job_deliveries = 0
        self.code_completion_deliveries = 0
        self.lit_completion_deliveries = 0
        self.rejected_deliveries = 0
        self.lit_status = LiteratureRunStatus.QUEUED

        self._fail_first_validation_attempt = fail_first_validation_attempt
        self._code_delay_seconds = code_delay_seconds

        # Repositories backed by durable dicts
        self.lifecycle_repo = AsyncMock()
        self.lifecycle_repo.get.side_effect = self.lifecycles.get

        async def _save_lifecycle(run: ModuleWorkflowRun) -> ModuleWorkflowRun:
            self.lifecycles[run.literature_run_id] = run
            return run

        self.lifecycle_repo.save.side_effect = _save_lifecycle

        self.selection_repo = AsyncMock()
        self.selection_repo.get_by_run_id.side_effect = self.selections.get

        async def _create_selection(selection: PaperSelection) -> PaperSelection:
            self.selection_writes += 1
            self.selections[selection.run_id] = selection
            return selection

        self.selection_repo.create.side_effect = _create_selection

        self.validation_repo = AsyncMock(spec=ValidationRunRepository)
        self.validation_repo.get_by_execution.side_effect = lambda _, attempt: (
            self.validation_runs.get(attempt)
        )
        self.validation_repo.list_by_literature_run.side_effect = lambda _: list(
            self.validation_runs.values()
        )

        async def _save_validation(run: ValidationRun) -> ValidationRun:
            saved = run.model_copy(update={"id": run.attempt})
            self.validation_runs[run.attempt] = saved
            return saved

        self.validation_repo.save.side_effect = _save_validation

        # Real validation agent wrapped to count logical executions
        self._base_validation_agent = build_validation_agent(workspace_root=tmp_dir)

    def make_code_agent(self) -> Any:
        env = self

        class _CountingCodeAgent:
            async def run(self, request: CodeAgentRequest) -> list[CodeArtifact]:
                env.code_agent_executions += 1
                if env._code_delay_seconds > 0:
                    await asyncio.sleep(env._code_delay_seconds)
                return [ARTIFACT]

        return _CountingCodeAgent()

    def make_validation_agent(self) -> Any:
        env = self

        class _CountingValidationAgent:
            async def run(self, request: Any) -> Any:
                env.validation_agent_executions += 1
                if (
                    env._fail_first_validation_attempt
                    and env.validation_agent_executions == 1
                ):
                    raise TimeoutError("Transient downstream validation timeout")
                return await env._base_validation_agent.run(request)

        return _CountingValidationAgent()

    def build_service(self) -> ModuleWorkflowService:
        """Rebuild fresh production workflow engine & service (simulates process restart)."""
        lifecycle = ModuleWorkflowLifecycleService(
            self.lifecycle_repo, default_timeout_seconds=120
        )
        code_agent = self.make_code_agent()
        code_run_service = CodeRunService(code_agent, self.code_repo)
        val_agent = self.make_validation_agent()
        val_run_service = ValidationRunService(val_agent, self.validation_repo)
        engine = ModuleBuildWorkflow(
            literature_dispatcher=self.lit_outbox,
            code_agent=code_agent,
            code_input_loader=AsyncMock(load=AsyncMock(return_value=[PAPER])),
            validation_agent=val_agent,
            code_run_service=code_run_service,
            code_job_queue=self.code_outbox,
            validation_run_service=val_run_service,
            lifecycle_service=lifecycle,
            state_store=self.state_store,
        )
        return ModuleWorkflowService(engine)

    def build_coordinator(
        self, service: ModuleWorkflowService | None = None
    ) -> ModuleWorkflowCoordinator:
        env = self
        lit_repo = AsyncMock()
        lit_repo.get_by_id.side_effect = lambda _: SimpleNamespace(
            status=env.lit_status
        )
        lit_repo.get_run_papers.return_value = [
            SimpleNamespace(paper_id=51, integrity=None)
        ]
        run_service = AsyncMock()
        run_service.get_run.side_effect = lambda _: SimpleNamespace(
            status=env.lit_status
        )
        selection_service = PaperSelectionService(lit_repo, self.selection_repo)
        return ModuleWorkflowCoordinator(
            service or self.build_service(),
            run_service,
            selection_service,
        )

    def build_lit_relay(self, *, fail_broker_once: bool = False) -> LiteratureOutboxRelay:
        env = self
        state = {"fail": fail_broker_once}

        class _BrokerQueue:
            async def enqueue(
                self,
                run_id: int,
                *,
                resume_workflow: bool = True,
                trace_id: UUID | None = None,
                message_id: str | None = None,
            ) -> str:
                if state["fail"]:
                    state["fail"] = False
                    raise SimulatedCrash("Broker publish failed before enqueue")
                job = LiteratureJob(
                    run_id=run_id,
                    resume_workflow=resume_workflow,
                    trace_id=trace_id,
                    message_id=message_id,
                )
                env.lit_broker_queue.append(job)
                return message_id or ""

        return LiteratureOutboxRelay(self.lit_outbox, _BrokerQueue())

    def build_code_relay(self) -> CodeOutboxRelay:
        env = self

        class _BrokerQueue:
            async def enqueue(
                self,
                request: CodeAgentRequest,
                *,
                attempt: int,
                trace_id: UUID,
                compute_target: ComputeTarget = ComputeTarget.CPU,
                message_id: str | None = None,
            ) -> str:
                job = CodeJob(
                    request=request,
                    attempt=attempt,
                    trace_id=trace_id,
                    compute_target=compute_target,
                    message_id=message_id,
                )
                env.code_broker_queue.append(job)
                return message_id or ""

        return CodeOutboxRelay(self.code_outbox, _BrokerQueue())

    def build_code_worker(self) -> tuple[RabbitMQCodeJobConsumer, CodeWorker]:
        env = self
        consumer = RabbitMQCodeJobConsumer(
            AsyncMock(), compute_target=ComputeTarget.CPU
        )
        code_run_service = CodeRunService(self.make_code_agent(), self.code_repo)

        class _CompletionPub:
            async def publish(self, event: CodeCompletedEvent) -> str:
                env.code_completed_events.append(event)
                return uuid4().hex

        worker = CodeWorker(
            consumer=consumer,
            run_service=code_run_service,
            completion_publisher=_CompletionPub(),
            inbox=self.code_inbox,
        )
        return consumer, worker

    async def deliver_code_job(
        self,
        job: CodeJob,
        *,
        worker_pair: tuple[RabbitMQCodeJobConsumer, CodeWorker] | None = None,
    ) -> AsyncMock:
        consumer, worker = worker_pair or self.build_code_worker()
        self.code_job_deliveries += 1
        msg = AsyncMock(
            body=job.model_dump_json().encode("utf-8"),
            message_id=job.message_id,
        )
        await consumer._process_message(msg, worker._handle)
        return msg

    async def deliver_code_completion(
        self,
        event: CodeCompletedEvent,
        *,
        crash_on_ack: bool = False,
        service: ModuleWorkflowService | None = None,
    ) -> AsyncMock:
        consumer = RabbitMQCodeCompletionConsumer(AsyncMock())
        worker = CodeCompletionWorker(
            consumer=consumer,
            workflow_service=service or self.build_service(),
        )
        self.code_completion_deliveries += 1
        msg = AsyncMock(body=event.model_dump_json().encode("utf-8"))
        if crash_on_ack:
            msg.ack.side_effect = SimulatedCrash("Crash before RabbitMQ ack")
        await consumer._process_message(msg, worker._handle)
        return msg

    async def deliver_lit_completion(
        self,
        event: LiteratureCompletedEvent,
        *,
        coordinator: ModuleWorkflowCoordinator | None = None,
    ) -> AsyncMock:
        consumer = RabbitMQLiteratureCompletionConsumer(AsyncMock())
        worker = LiteratureCompletionWorker(
            consumer=consumer,
            coordinator=coordinator or self.build_coordinator(),
        )
        self.lit_completion_deliveries += 1
        msg = AsyncMock(body=event.model_dump_json().encode("utf-8"))
        await consumer._process_message(msg, worker._handle)
        return msg


async def run_scenario(spec: dict[str, Any], tmp_dir: Path, run_id: int) -> dict[str, Any]:
    sid = spec["id"]
    notes: list[str] = []

    if sid == "wf-01-normal-e2e":
        env = ScenarioEnv(run_id, tmp_dir)
        coord = env.build_coordinator()
        await coord.start_literature_workflow(run_id)
        assert await env.build_lit_relay().publish_next() is True
        env.lit_status = LiteratureRunStatus.COMPLETED
        lit_job = env.lit_broker_queue[-1]
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(run_id=run_id, job_message_id=lit_job.message_id)
        )
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        assert await env.build_code_relay().publish_next() is True
        await env.deliver_code_job(env.code_broker_queue[-1])
        await env.deliver_code_completion(env.code_completed_events[-1])

    elif sid == "wf-02-duplicate-delivery-code-job":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_coordinator().start_literature_workflow(run_id)
        await env.build_lit_relay().publish_next()
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(
                run_id=run_id, job_message_id=env.lit_broker_queue[-1].message_id
            )
        )
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        job = env.code_broker_queue[-1]
        # Deliver the same CodeJob twice sequentially
        m1 = await env.deliver_code_job(job)
        m2 = await env.deliver_code_job(job)
        m1.ack.assert_awaited_once()
        m2.ack.assert_awaited_once()
        for ev in list(env.code_completed_events):
            await env.deliver_code_completion(ev)

    elif sid == "wf-03-concurrent-duplicate-code-job":
        env = ScenarioEnv(
            run_id,
            tmp_dir,
            code_delay_seconds=0.05,
            repo_read_delay_seconds=0.01,
        )
        await env.build_coordinator().start_literature_workflow(run_id)
        await env.build_lit_relay().publish_next()
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(
                run_id=run_id, job_message_id=env.lit_broker_queue[-1].message_id
            )
        )
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        job = env.code_broker_queue[-1]
        worker_pair = env.build_code_worker()
        m1, m2 = await asyncio.gather(
            env.deliver_code_job(job, worker_pair=worker_pair),
            env.deliver_code_job(job, worker_pair=worker_pair),
        )
        env.rejected_deliveries += m1.reject.await_count + m2.reject.await_count
        notes.append(
            f"ack_counts=({m1.ack.await_count},{m2.ack.await_count}), "
            f"reject_counts=({m1.reject.await_count},{m2.reject.await_count})"
        )
        for ev in list(env.code_completed_events):
            await env.deliver_code_completion(ev)

    elif sid == "wf-04-concurrent-duplicate-completion":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_coordinator().start_literature_workflow(run_id)
        await env.build_lit_relay().publish_next()
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(
                run_id=run_id, job_message_id=env.lit_broker_queue[-1].message_id
            )
        )
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        ev = env.code_completed_events[-1]
        await asyncio.gather(
            env.deliver_code_completion(ev),
            env.deliver_code_completion(ev),
        )

    elif sid == "wf-05-stale-attempt-late-callback":
        env = ScenarioEnv(run_id, tmp_dir)
        svc = env.build_service()
        await svc.start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.build_coordinator(svc).confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        # Execute attempt 1
        await env.deliver_code_job(env.code_broker_queue[-1])
        stale_event = env.code_completed_events[-1]
        # Advance workflow to attempt 2 (simulating supervisor retry decision)
        async with env.state_store.lock(run_id) as writer:
            waiting = await writer.load()
            assert waiting is not None
            retry_state = {
                **waiting.state,
                "status": "preparing_code",
                "next_step": "code",
            }
            retry_snap = WorkflowSnapshot(retry_state, WorkflowNode.CODE)
            await writer.save(retry_snap)
            await svc.engine.drive(writer, retry_snap)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        current_event = env.code_completed_events[-1]
        # Deliver stale attempt 1 callback while attempt 2 waits
        await env.deliver_code_completion(stale_event)
        mid_snap = await env.state_store.load(run_id)
        assert mid_snap is not None and mid_snap.node is WorkflowNode.CODE_WAIT
        # Now deliver attempt 2 callback
        await env.deliver_code_completion(current_event)

    elif sid == "wf-06-out-of-order-events":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_coordinator().start_literature_workflow(run_id)
        await env.build_lit_relay().publish_next()
        env.lit_status = LiteratureRunStatus.COMPLETED
        lit_msg_id = env.lit_broker_queue[-1].message_id
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(run_id=run_id, job_message_id=lit_msg_id)
        )
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        code_ev = env.code_completed_events[-1]
        # Out-of-order stale literature completion while waiting for code
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(run_id=run_id, job_message_id=lit_msg_id)
        )
        # Roll back snapshot to CODE node (simulating code completion arriving before CODE_WAIT saved)
        async with env.state_store.lock(run_id) as writer:
            snap = await writer.load()
            assert snap is not None
            pre_wait = WorkflowSnapshot(
                {**snap.state, "attempts": {}, "status": "preparing_code"},
                WorkflowNode.CODE,
            )
            await writer.save(pre_wait)
        await env.deliver_code_completion(code_ev)

    elif sid == "wf-07-restart-before-selection":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_coordinator().start_literature_workflow(run_id)
        await env.build_lit_relay().publish_next()
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(
                run_id=run_id, job_message_id=env.lit_broker_queue[-1].message_id
            )
        )
        # Simulated full process restart: rebuild fresh coordinator & service
        restarted_coord = env.build_coordinator()
        await restarted_coord.confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        await env.deliver_code_completion(env.code_completed_events[-1])

    elif sid == "wf-08-restart-after-selection-before-advance":
        env = ScenarioEnv(run_id, tmp_dir)
        first_svc = env.build_service()
        await first_svc.start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        first_svc.resume_paper_selection = AsyncMock(  # type: ignore[method-assign]
            side_effect=SimulatedCrash("Process exited after selection commit")
        )
        try:
            await env.build_coordinator(first_svc).confirm_paper_selection(
                run_id, SELECTION
            )
        except SimulatedCrash:
            pass
        # Restart process and retry confirm_paper_selection
        restarted_coord = env.build_coordinator()
        await restarted_coord.confirm_paper_selection(run_id, SELECTION)
        await restarted_coord.confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        await env.deliver_code_completion(env.code_completed_events[-1])

    elif sid == "wf-09-crash-between-commit-and-publish":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_service().start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        # Outbox row committed; crash before relay ever runs -> fresh relay recovers
        restarted_relay = env.build_code_relay()
        assert await restarted_relay.publish_next() is True
        await env.deliver_code_job(env.code_broker_queue[-1])
        await env.deliver_code_completion(env.code_completed_events[-1])

    elif sid == "wf-10-crash-after-publish-before-mark":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_service().start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        env.code_outbox.fail_mark_published_once = True
        try:
            await env.build_code_relay().publish_next()
        except SimulatedCrash:
            pass
        assert len(env.code_broker_queue) == 1
        # Before 30s lease expires, restarted relay sees nothing
        assert await env.build_code_relay().publish_next() is False
        # Advance clock past 30s lease -> restarted relay re-publishes same message_id
        env.clock.advance(31)
        assert await env.build_code_relay().publish_next() is True
        assert len(env.code_broker_queue) == 2
        assert env.code_broker_queue[0].message_id == env.code_broker_queue[1].message_id
        for job in list(env.code_broker_queue):
            await env.deliver_code_job(job)
        for ev in list(env.code_completed_events):
            await env.deliver_code_completion(ev)

    elif sid == "wf-11-crash-after-consume-before-ack":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_service().start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        ev = env.code_completed_events[-1]
        try:
            await env.deliver_code_completion(ev, crash_on_ack=True)
        except SimulatedCrash:
            pass
        # Redelivery to restarted worker
        msg = await env.deliver_code_completion(ev)
        msg.ack.assert_awaited_once()

    elif sid == "wf-12-downstream-failure-and-retry":
        env = ScenarioEnv(run_id, tmp_dir, fail_first_validation_attempt=True)
        await env.build_service().start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        # Validation attempt 1 raises TimeoutError -> Supervisor retries attempt 2 -> COMPLETED
        await env.deliver_code_completion(env.code_completed_events[-1])

    elif sid == "wf-13-terminal-replay":
        env = ScenarioEnv(run_id, tmp_dir)
        svc = env.build_service()
        await svc.start_paper_selection(run_id)
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.build_coordinator(svc).confirm_paper_selection(run_id, SELECTION)
        await svc.cancel(run_id)
        cancelled_snap = await env.state_store.load(run_id)
        # Replay events against restarted service
        restarted = env.build_service()
        await restarted.resume_code_workflow(
            run_id, 999, trace_id=UUID(cancelled_snap.state["trace_id"])  # type: ignore[union-attr]
        )
        await restarted.resume_literature_workflow(run_id, job_message_id="lit-msg-late")
        await restarted.resume_paper_selection(run_id, SELECTION)

    elif sid == "wf-14-expired-lease-literature-outbox":
        env = ScenarioEnv(run_id, tmp_dir)
        await env.build_coordinator().start_literature_workflow(run_id)
        # Relay 1 claims (30s lease) then crashes before publishing to broker
        try:
            await env.build_lit_relay(fail_broker_once=True).publish_next()
        except SimulatedCrash:
            pass
        assert len(env.lit_broker_queue) == 0
        # At +10s lease still active -> Relay 2 cannot steal
        env.clock.advance(10)
        assert await env.build_lit_relay().publish_next() is False
        # At +31s lease expired -> Relay 2 reclaims and publishes
        env.clock.advance(21)
        assert await env.build_lit_relay().publish_next() is True
        assert len(env.lit_broker_queue) == 1
        env.lit_status = LiteratureRunStatus.COMPLETED
        await env.deliver_lit_completion(
            LiteratureCompletedEvent(
                run_id=run_id, job_message_id=env.lit_broker_queue[-1].message_id
            )
        )
        await env.build_coordinator().confirm_paper_selection(run_id, SELECTION)
        await env.build_code_relay().publish_next()
        await env.deliver_code_job(env.code_broker_queue[-1])
        await env.deliver_code_completion(env.code_completed_events[-1])

    else:
        raise ValueError(f"Unknown scenario id: {sid}")

    lifecycle = await env.build_service().get_lifecycle(run_id)
    final_snap = await env.state_store.load(run_id)
    actual_status = lifecycle.status.value

    passed = (
        actual_status == spec["expected_terminal_status"]
        and env.code_agent_executions == spec["expected_code_executions"]
        and env.validation_agent_executions == spec["expected_validation_executions"]
        and env.selection_writes == spec["expected_selection_writes"]
        and env.rejected_deliveries == 0
    )
    duplicate_side_effect = (
        env.code_agent_executions > spec["expected_code_executions"]
        or env.validation_agent_executions > spec["expected_validation_executions"]
        or env.selection_writes > spec["expected_selection_writes"]
    )
    state_overwrite = actual_status != spec["expected_terminal_status"]

    return {
        "id": sid,
        "category": spec["category"],
        "passed": passed,
        "expected_terminal_status": spec["expected_terminal_status"],
        "actual_terminal_status": actual_status,
        "final_node": final_snap.node.value if final_snap else None,
        "expected_recoverable": spec["expected_recoverable"],
        "expected_code_executions": spec["expected_code_executions"],
        "actual_code_executions": env.code_agent_executions,
        "expected_validation_executions": spec["expected_validation_executions"],
        "actual_validation_executions": env.validation_agent_executions,
        "expected_selection_writes": spec["expected_selection_writes"],
        "actual_selection_writes": env.selection_writes,
        "code_job_deliveries": env.code_job_deliveries,
        "code_completion_deliveries": env.code_completion_deliveries,
        "lit_completion_deliveries": env.lit_completion_deliveries,
        "duplicate_side_effect": duplicate_side_effect,
        "state_overwrite": state_overwrite,
        "notes": notes,
    }


async def run_all(phase: str, output: Path | None) -> dict[str, Any]:
    raw_bytes = SCENARIOS_PATH.read_bytes()
    scenarios: list[dict[str, Any]] = json.loads(raw_bytes.decode("utf-8"))
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="workflow-fault-eval-") as td:
        base = Path(td)
        for index, spec in enumerate(scenarios, start=1):
            scenario_dir = base / spec["id"]
            scenario_dir.mkdir(parents=True, exist_ok=True)
            res = await run_scenario(spec, scenario_dir, run_id=index)
            results.append(res)

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    dup_count = sum(1 for r in results if r["duplicate_side_effect"])
    overwrite_count = sum(1 for r in results if r["state_overwrite"])
    payload = {
        "phase": phase,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenarios_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "total_scenarios": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "duplicate_side_effect_scenarios": dup_count,
        "state_overwrite_scenarios": overwrite_count,
        "skipped": 0,
        "results": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["baseline", "post_fix"], required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    payload = asyncio.run(run_all(args.phase, args.output))
    print(
        json.dumps(
            {
                "phase": payload["phase"],
                "scenarios_sha256": payload["scenarios_sha256"],
                "passed": f"{payload['passed']}/{payload['total_scenarios']}",
                "failed": payload["failed"],
                "duplicate_side_effect_scenarios": payload[
                    "duplicate_side_effect_scenarios"
                ],
                "state_overwrite_scenarios": payload["state_overwrite_scenarios"],
                "failed_ids": [
                    (
                        r["id"],
                        f"status={r['actual_terminal_status']}",
                        f"code_exec={r['actual_code_executions']}/{r['expected_code_executions']}",
                        f"val_exec={r['actual_validation_executions']}/{r['expected_validation_executions']}",
                        r["notes"],
                    )
                    for r in payload["results"]
                    if not r["passed"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
