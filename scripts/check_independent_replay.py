"""Offline positive and negative controls against an exported L3 run."""

import asyncio
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from module_agent.react.adapters.environment_tools import EnvironmentSession
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.application.experiment import (
    ExperimentPlan,
    IndependentReplay,
    Proposal,
    distance,
)


async def check(data: Path, storage: Path):
    record = json.loads((data / "l3-live.json").read_text())["experiment"]
    plan = ExperimentPlan(
        record["source_sha256"],
        Proposal.model_validate(record["proposal"]),
        int(record["seed"]),
    )
    assert plan.public()["inputs_sha256"] == record["inputs_sha256"]
    source = (data / "l3-submission.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == record["script_sha256"]
    public = json.dumps([distance(*pair) for pair in plan.proposal.examples])
    samples = [
        ("model_submission", source, None),
        ("old_fixed_result", b"print([3,2,0])", "invalid_output_shape"),
        ("public_answers_only", f"print({public})".encode(), "invalid_output_shape"),
        (
            "always_zero",
            b"import sys,json; print(json.dumps([0]*len(json.load(sys.stdin))))",
            "wrong_answer",
        ),
        (
            "public_lookup",
            (
                "import sys,json\npairs=json.load(sys.stdin)\nknown="
                + repr(
                    dict(zip(plan.proposal.examples, json.loads(public), strict=True))
                )
                + "\nprint(json.dumps([known.get(tuple(p),0) for p in pairs]))"
            ).encode(),
            "wrong_answer",
        ),
        ("debug_file", b"print(open('debug.json').read())", "execution_failed"),
    ]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        (workspace / "debug.json").write_text(public)
        session = EnvironmentSession(
            storage,
            DockerSandboxRunner(
                workspace,
                cpu_limit=0.5,
                memory_limit_mb=256,
                command_timeout_seconds=15,
            ),
        )
        with (
            patch(
                "module_agent.react.adapters.wheel_resolver._compile",
                side_effect=AssertionError("Unexpected resolution"),
            ),
            patch(
                "httpx.AsyncClient.send",
                side_effect=AssertionError("Unexpected download"),
            ),
        ):
            await session.select([record["required_pin"]], append=False)
        assert (
            session.environment_id == record["environment_id"]
            and session.wheel_lock == record["wheel_lock"]
        )
        runner = session.runner
        for name, script, reason in samples:
            (workspace / "reproduce.py").write_bytes(script)
            run = await runner.run(plan.command, 15)
            assert run.exit_code == 0, run
            replay = IndependentReplay(plan, session)
            passed = await replay(workspace)
            assert (
                passed == (reason is None) and replay.report.get("reason") == reason
            ), replay.report
            results.append(
                dict(
                    name=name,
                    public_output=json.loads(run.stdout),
                    passed=passed,
                    reason=reason,
                    matches=replay.report.get("matches"),
                    script_sha256=replay.report["script_sha256"],
                )
            )
    return dict(
        inputs_sha256=record["inputs_sha256"],
        environment_id=session.environment_id,
        results=results,
    )


if __name__ == "__main__":
    print(
        json.dumps(asyncio.run(check(Path(sys.argv[1]), Path(sys.argv[2]))), indent=2)
    )
