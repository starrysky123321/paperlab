"""Paired local repair study. No generated Python runs on the host."""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import httpx
from cases import CASES
from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.repository import InMemoryReactTraceRepository
from module_agent.react.adapters.sandbox_runner import DockerSandboxRunner
from module_agent.react.adapters.tools import (
    RunInSandboxTool,
    SandboxRunOutput,
    WriteFileTool,
)
from module_agent.react.application.engine import ReactAgentEngine
from module_agent.react.domain.tools import ToolRegistry
from module_agent.react.domain.trace import ReactDecision

MODEL = "qwen3:1.7b"
COMMAND = "public-check"
OPTIONS = dict(seed=42, temperature=0, num_ctx=4096, num_predict=192)
PREFIX = "import math, statistics\n\ndef solve(x):\n    return "
SCHEMA = {
    "type": "object",
    "required": ["expression"],
    "properties": {"expression": {"type": "string"}},
    "additionalProperties": False,
}


class ReadOnlyRunner(DockerSandboxRunner):
    def build_docker_command(self, command):
        return [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            "--pids-limit=32",
            "--cpus=1",
            "--memory=128m",
            "-v",
            f"{self.workspace_root}/solution.py:/solution.py:ro",
            self.image,
            "python",
            "-I",
            "-B",
            "-c",
            command,
        ]


async def predict(runner, inputs):
    # Only arguments are exposed to the container. The oracle stays outside.
    script = (
        "import json, runpy\nf = runpy.run_path('/solution.py')['solve']\n"
        f"print(json.dumps([f(x) for x in {inputs!r}], allow_nan=False))"
    )
    output = await runner.run(script, 8)
    if output.exit_code in (125, 126, 127):
        raise RuntimeError(output.stderr)
    if output.exit_code:
        return {"error": output.stderr[-400:] or f"exit {output.exit_code}"}
    try:
        values = json.loads(output.stdout)
        if (
            isinstance(values, list)
            and len(values) == len(inputs)
            and all(type(v) in (int, float) and math.isfinite(v) for v in values)
        ):
            return values
    except (ValueError, OverflowError):
        pass
    return {"error": "Invalid numeric output"}


def matches(got, expected):
    return (
        isinstance(got, list)
        and len(got) == len(expected)
        and all(
            math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8)
            for a, b in zip(got, expected, strict=True)
        )
    )


class PublicCheck:
    def __init__(self, runner, sample, expected):
        self.runner, self.sample, self.expected = runner, sample, expected
        self.history = []

    async def run(self, command, timeout_seconds):
        if command != COMMAND:
            raise ValueError("Only public-check allowed")
        got = await predict(self.runner, self.sample)
        ok = matches(got, self.expected)
        self.history.append({"passed": ok, "actual": got})
        return SandboxRunOutput(
            exit_code=0 if ok else 1, stdout=json.dumps(self.history[-1])
        )


class RepairPlanner:
    """The model supplies expressions. The controller enforces write -> check -> retry."""

    def __init__(self, client, check, spec, retry):
        self.spec, self.retry = spec, retry
        self.client, self.check = client, check
        self.calls = []

    async def decide(self, prompt_context, tool_schemas, step, max_steps):
        if step % 2 == 0:
            return ReactDecision(
                thought="Check public example",
                action="tool",
                tool_name="run_acceptance",
            )
        if self.check.history and self.check.history[-1]["passed"]:
            return ReactDecision(
                thought="Public check passed",
                action="finish",
                root_cause="Incorrect numerical expression",
                fix_strategy="Replace return expression",
            )
        if step == max_steps:
            return ReactDecision(thought="Out of attempts", action="abort")
        if self.retry == "spec" and self.check.history:
            prompt_context = (
                f"Implement this specification from scratch: {self.spec}. "
                "The argument is x. Use math, statistics or Python builtins. "
                f"Input {self.check.sample[0]!r} must yield {self.check.expected[0]}. "
                f"Previous attempt returned {self.check.history[-1]['actual']!r}. "
                "Derive the general formula, using a different approach."
            )
        if self.retry == "general" and self.check.history:
            prompt_context = (
                f"Write the return expression of def solve(x) for this requirement: {self.spec}. "
                "x is a Python list with arbitrary length and values. Use x, math, statistics, "
                "and Python builtins. Never use a fixed input or assume the list length."
            )
            if len(self.check.history) > 1:
                prompt_context += " Prior solution failed. Prefer standard library functions and comprehensions."
        response = await self.client.post(
            "/api/generate",
            json={
                "model": MODEL,
                "options": OPTIONS,
                "think": False,
                "stream": False,
                "format": SCHEMA,
                "system": 'You fix numerical Python bugs. Respond with exactly one JSON object like {"expression":"sum(x)"}. Never repeat a failed expression. No prose.',
                "prompt": prompt_context
                + "\nReturn JSON with expression only. No markdown.",
            },
        )
        response.raise_for_status()
        body = response.json()
        self.calls.append(
            dict(
                response=body["response"],
                input_tokens=body["prompt_eval_count"],
                output_tokens=body["eval_count"],
                reason=body.get("done_reason"),
            )
        )
        try:
            expression = json.loads(body["response"])["expression"].strip()
        except (ValueError, KeyError, AttributeError, TypeError):
            return ReactDecision(
                thought="Invalid output", action="abort", final_summary="invalid_output"
            )
        return ReactDecision(
            thought="Apply candidate",
            action="tool",
            tool_name="write_file",
            tool_args={"path": "solution.py", "content": PREFIX + expression + "\n"},
        )


async def evaluate(case, client, image, retry):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        file = root / "solution.py"
        runner = ReadOnlyRunner(root, image=image, max_output_bytes=4096)
        file.write_text(PREFIX + case.reference + "\n")
        oracle = await predict(runner, case.inputs)
        if not isinstance(oracle, list):
            raise RuntimeError((case.name, oracle))
        file.write_text(PREFIX + case.broken + "\n")
        initial = await predict(runner, case.inputs[:1])
        if matches(initial, oracle[:1]):
            raise RuntimeError(f"{case.name}: public test did not detect fault")
        objective = (
            f"Repair this Python 3.11 scientific function. {case.spec}. Return one Python expression "
            "using x, math, statistics and builtins. Handle all valid inputs.\n"
            f"{file.read_text()}Example x={case.inputs[0]!r} expected {oracle[0]}, actual {initial!r}."
        )
        check = PublicCheck(runner, case.inputs[:1], oracle[:1])
        planner = RepairPlanner(client, check, case.spec, retry)
        hidden = None

        async def verify(_root):
            nonlocal hidden
            hidden = await predict(runner, case.inputs[1:])
            return matches(hidden, oracle[1:])

        memory = MemoryService(InMemoryMemoryRepository())
        engine = ReactAgentEngine(
            planner,
            ToolRegistry([WriteFileTool(root), RunInSandboxTool(check)]),
            memory,
            InMemoryReactTraceRepository(),
            max_steps=7,
            final_verifier=verify,
            acceptance_command=COMMAND,
        )
        start = time.monotonic()
        trace = await engine.run(
            paper_title=case.name, workspace_path=folder, objective=objective
        )
        elapsed = time.monotonic() - start
        if (
            trace.status != "COMPLETED"
            and trace.working_memory_snapshot["verification"]["final_check"]
            != "rejected"
            and trace.final_summary != "invalid_output"
            and (len(check.history) != 3 or check.history[-1]["passed"])
        ):
            raise RuntimeError(
                (case.name, trace.final_summary, planner.calls, check.history)
            )
        completed = bool(check.history and check.history[-1]["passed"])
        passed = completed and matches(hidden, oracle[1:])
        saved = len(await memory.repository.list_episodes())
        if saved != int(passed) or (trace.status == "COMPLETED") != passed:
            raise RuntimeError(
                f"{case.name}: final status or memory disagrees with oracle"
            )
        return dict(
            name=case.name,
            saved=saved,
            status=trace.final_summary or trace.status,
            first_pass=passed and len(planner.calls) == 1,
            final_pass=passed,
            public_pass=completed,
            steps=trace.steps_taken,
            seconds=round(elapsed, 3),
            hidden=hidden,
            expected=oracle[1:],
            calls=planner.calls,
            checks=check.history,
        )


async def main(path, retry):
    image = await asyncio.create_subprocess_exec(
        "docker",
        "image",
        "inspect",
        "python:3.11",
        "--format",
        "{{.Id}}",
        stdout=asyncio.subprocess.PIPE,
    )
    digest = (await image.communicate())[0].decode().strip()
    if image.returncode or not digest.startswith("sha256:"):
        raise RuntimeError("Local python:3.11 required")
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11538", trust_env=False, timeout=120
    ) as client:
        manifest = (await client.get("/api/tags")).raise_for_status().json()["models"]
        model = next(m for m in manifest if m["name"] == MODEL)
        data = dict(
            image=digest,
            retry=retry,
            model=model,
            options=OPTIONS,
            cases_sha256=hashlib.sha256(
                Path(__file__).with_name("cases.py").read_bytes()
            ).hexdigest(),
            results=[],
        )
        with path.open("x") as stream:
            for case in CASES:
                row = await evaluate(case, client, digest, retry)
                data["results"].append(row)
                stream.seek(0)
                json.dump(data, stream, indent=2)
                stream.truncate()
                stream.flush()
                print(
                    case.name,
                    row["first_pass"],
                    row["final_pass"],
                    len(row["calls"]),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--retry", choices=["history", "spec", "general"], default="history"
    )
    args = parser.parse_args()
    asyncio.run(main(args.output, args.retry))
