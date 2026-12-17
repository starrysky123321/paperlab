"""Regression tests for concurrent duplicate CodeWorker deliveries and outbox lease recovery."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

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


class _AsyncCodeRunRepo:
    def __init__(self) -> None:
        self._by_exec: dict[tuple[int, int], CodeRun] = {}
        self._seq = 10

    async def get_by_execution(
        self, literature_run_id: int, attempt: int
    ) -> CodeRun | None:
        await asyncio.sleep(0.01)
        return self._by_exec.get((literature_run_id, attempt))

    async def save(self, run: CodeRun) -> CodeRun:
        if run.id is None:
            self._seq += 1
            run = run.model_copy(update={"id": self._seq})
        self._by_exec[(run.literature_run_id, run.attempt)] = run
        return run


class _InMemoryInbox:
    def __init__(self) -> None:
        self._seen: set[tuple[int, str]] = set()

    async def has_processed(self, literature_run_id: int, message_id: str) -> bool:
        return (literature_run_id, message_id) in self._seen

    async def record_processed(
        self, literature_run_id: int, message_id: str, *, attempt: int
    ) -> bool:
        key = (literature_run_id, message_id)
        if key in self._seen:
            return False
        self._seen.add(key)
        return True


def test_code_worker_serializes_concurrent_duplicate_deliveries_without_requeue() -> None:
    async def verify() -> None:
        calls = 0
        published: list[CodeCompletedEvent] = []
        artifact = CodeArtifact(
            paper_id=51,
            origin=CodeArtifactOrigin.REPRODUCTION_PLAN,
            status=CodeArtifactStatus.REPRODUCTION_PLANNED,
            reproduction_plan=ReproductionPlan(
                research_problem="Problem 51",
                implementation_steps=["Step 1"],
            ),
        )

        class _SlowAgent:
            async def run(self, request: CodeAgentRequest) -> list[CodeArtifact]:
                nonlocal calls
                calls += 1
                await asyncio.sleep(0.05)
                return [artifact]

        class _Publisher:
            async def publish(self, event: CodeCompletedEvent) -> str:
                published.append(event)
                return uuid4().hex

        consumer = RabbitMQCodeJobConsumer(
            AsyncMock(), compute_target=ComputeTarget.CPU
        )
        worker = CodeWorker(
            consumer=consumer,
            run_service=CodeRunService(_SlowAgent(), _AsyncCodeRunRepo()),
            completion_publisher=_Publisher(),
            inbox=_InMemoryInbox(),
        )
        request = CodeAgentRequest(
            literature_run_id=7,
            papers=[
                CodePaperInput(
                    paper_id=51, source="openalex", source_id="W51", title="Paper 51"
                )
            ],
        )
        job = CodeJob(
            request=request,
            attempt=1,
            trace_id=uuid4(),
            compute_target=ComputeTarget.CPU,
            message_id="dup-msg-1",
        )
        m1 = AsyncMock(body=job.model_dump_json().encode("utf-8"), message_id="dup-msg-1")
        m2 = AsyncMock(body=job.model_dump_json().encode("utf-8"), message_id="dup-msg-1")

        await asyncio.gather(
            consumer._process_message(m1, worker._handle),
            consumer._process_message(m2, worker._handle),
        )

        assert calls == 1
        m1.ack.assert_awaited_once()
        m2.ack.assert_awaited_once()
        m1.reject.assert_not_awaited()
        m2.reject.assert_not_awaited()
        assert len(published) == 2
        assert published[0].code_run_id == published[1].code_run_id

    asyncio.run(verify())
