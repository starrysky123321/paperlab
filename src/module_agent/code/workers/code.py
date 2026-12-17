"""Independent worker that executes durable Code Agent jobs."""

import asyncio
from weakref import WeakValueDictionary

from module_agent.code.application.run import CodeRunService
from module_agent.code.domain.events import (
    CodeCompletedEvent,
    CodeCompletionPublisher,
)
from module_agent.code.domain.jobs import CodeJob, CodeJobConsumer, CodeJobInbox
from module_agent.code.domain.run import CodeRunStatus
from module_agent.shared.context import observability_context
from module_agent.shared.idempotency import IdempotencyOperation, idempotency_key
from module_agent.shared.logging import logger
from module_agent.shared.metrics import QUEUE_JOBS


class CodeWorker:
    """Execute CodeRunService outside the API process."""

    def __init__(
        self,
        *,
        consumer: CodeJobConsumer,
        run_service: CodeRunService,
        completion_publisher: CodeCompletionPublisher,
        inbox: CodeJobInbox | None = None,
    ) -> None:
        self.consumer = consumer
        self.run_service = run_service
        self.completion_publisher = completion_publisher
        self.inbox = inbox
        self._execution_locks: WeakValueDictionary[
            tuple[int, int], asyncio.Lock
        ] = WeakValueDictionary()

    async def run(self) -> None:
        await self.consumer.run(self._handle)

    async def _handle(self, job: CodeJob) -> None:
        queue_name = f"code.jobs.{job.compute_target.value}.v1"
        run_id = job.request.literature_run_id
        lock = self._execution_locks.setdefault((run_id, job.attempt), asyncio.Lock())
        async with lock:
            await self._handle_serialized(job, queue_name=queue_name, run_id=run_id)

    async def _handle_serialized(
        self,
        job: CodeJob,
        *,
        queue_name: str,
        run_id: int,
    ) -> None:
        with observability_context(
            trace_id=job.trace_id,
            workflow_id=run_id,
            message_id=job.message_id,
        ):
            if job.message_id is not None:
                logger.info(
                    "code delivery received | idempotency_key={}",
                    idempotency_key(
                        IdempotencyOperation.CODE_CONSUME,
                        run_id,
                        job.message_id,
                    ),
                )
            if (
                self.inbox is not None
                and job.message_id is not None
                and await self.inbox.has_processed(run_id, job.message_id)
            ):
                existing = await self.run_service.repository.get_by_execution(
                    run_id,
                    job.attempt,
                )
                if existing is not None and existing.id is not None:
                    await self.completion_publisher.publish(
                        CodeCompletedEvent(
                            literature_run_id=run_id,
                            code_run_id=existing.id,
                            trace_id=job.trace_id,
                        )
                    )
                return
            try:
                run = await self.run_service.execute(
                    job.request,
                    attempt=job.attempt,
                    trace_id=job.trace_id,
                )
                if run.id is None:
                    raise RuntimeError("Persisted CodeRun has no id")
                if self.inbox is not None and job.message_id is not None:
                    await self.inbox.record_processed(
                        run_id,
                        job.message_id,
                        attempt=job.attempt,
                    )
                await self.completion_publisher.publish(
                    CodeCompletedEvent(
                        literature_run_id=run_id,
                        code_run_id=run.id,
                        trace_id=job.trace_id,
                    )
                )
            except Exception:
                QUEUE_JOBS.labels(queue=queue_name, outcome="failed").inc()
                failed = await self.run_service.repository.get_by_execution(
                    run_id,
                    job.attempt,
                )
                if (
                    failed is None
                    or failed.id is None
                    or failed.status is not CodeRunStatus.FAILED
                ):
                    raise
                if self.inbox is not None and job.message_id is not None:
                    await self.inbox.record_processed(
                        run_id,
                        job.message_id,
                        attempt=job.attempt,
                    )
                await self.completion_publisher.publish(
                    CodeCompletedEvent(
                        literature_run_id=run_id,
                        code_run_id=failed.id,
                        trace_id=job.trace_id,
                    )
                )
                return
            QUEUE_JOBS.labels(
                queue=queue_name,
                outcome="cancelled"
                if run.status is CodeRunStatus.CANCELLED
                else "completed",
            ).inc()
