# Offline Workflow Fault-Injection & Recovery Suite (`eval/workflow_recovery/`)

Deterministic offline fault-injection benchmark exercising production workflow state machine, workers, outbox relays, and RabbitMQ consumer handlers against controllable in-memory stores and synthetic clocks (no PostgreSQL, no RabbitMQ, no Docker).

## Files

- `scenarios.json`: 14 frozen deterministic fault-injection scenarios (`sha256: 9f3b88718112...`) with pre-declared `expected_terminal_status`, `expected_code_executions`, `expected_validation_executions`, `expected_selection_writes`, and `expected_recoverable`.
- `run_fault_injection.py`: Replays all 14 scenarios through production `ModuleBuildWorkflow`, `ModuleWorkflowService`, `ModuleWorkflowCoordinator`, `ModuleWorkflowLifecycleService`, `CodeWorker`, `CodeCompletionWorker`, `CodeOutboxRelay`, `LiteratureOutboxRelay`, `LiteratureCompletionWorker`, `RabbitMQCodeJobConsumer._process_message`, `RabbitMQCodeCompletionConsumer._process_message`, and `RabbitMQLiteratureCompletionConsumer._process_message`.

## Replay Commands

```bash
cd /usr/agent/module-agent-v2
.venv/bin/python eval/workflow_recovery/run_fault_injection.py --phase post_fix --output /usr/agent/Antigravity-Workflow-results/post_fix_fault_injection.json
.venv/bin/python -m pytest -v tests/workflow tests/code/test_code_worker.py tests/code/test_code_completion_worker.py tests/code/test_code_outbox.py tests/code/test_code_dead_worker.py
.venv/bin/ruff check src/module_agent/code/workers/code.py tests/workflow/test_workflow_recovery_faults.py eval/workflow_recovery/run_fault_injection.py
```

## Caveat

In-memory simulation verifies state-machine transitions, attempt/trace checks, single-process concurrency serialization, and lease-expiry logic deterministically. It does **not** replace real PostgreSQL (`pg_advisory_lock`, `FOR UPDATE SKIP LOCKED`, unique constraints across processes) or real RabbitMQ (network partitions, publisher confirms, broker restarts) integration testing.
