"""Offline Docker blind replay, real PostgreSQL, controlled papers and scripted decisions."""

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import delete

from module_agent.auth.adapters.database.models import AgentUserModel
from module_agent.digest.adapters.database.models import AgentResearchDigestModel
from module_agent.digest.adapters.database.repository import SqlAlchemyDigestRepository
from module_agent.digest.application.service import ResearchDigestService
from module_agent.digest.domain.models import DigestPaperCandidate
from module_agent.memory.adapters.database.models import PaperFeedbackModel
from module_agent.memory.adapters.database.repository import SqlAlchemyMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.models import AgentReactTraceModel
from module_agent.react.api import router
from module_agent.react.application.engine import JsonLlmReactPlanner
from module_agent.react.application.experiment import PIN, PROTOCOL
from module_agent.react.domain.trace import ReactDecision
from module_agent.shared.database.session import async_session_factory, database_engine


class Planner:
    async def decide(self, context, schemas, step, max_steps):
        if step == 1:
            return ReactDecision(
                thought="prepare", action="tool", tool_name="prepare_environment",
                tool_args={"packages": [PIN, "rapidfuzz==3.13.0"]},
            )
        if step == 2:
            return ReactDecision(thought="check", action="tool", tool_name="run_acceptance")
        return ReactDecision(thought="done", action="finish")


class Feed:
    async def fetch_recent(self, queries, max_results=25):
        return [DigestPaperCandidate(
            arxiv_id=key, title=title, authors=["Fixture Author"], categories=[],
            published_at=datetime.now(UTC),
            abstract="We evaluate matching against baselines on three datasets.",
        ) for key, title in [
            ("target", "Levenshtein edit distance"), ("related", "Edit distance for retrieval"),
            ("control", "Dense vector comparison"),
        ]]


async def check_replay(work, owner):
    async with async_session_factory() as session:
        memory = MemoryService(SqlAlchemyMemoryRepository(session, owner_id=owner))
        digest = ResearchDigestService(memory, Feed(), SqlAlchemyDigestRepository(session))
        session.add(AgentUserModel(
            id=owner, username=owner, email=f"{owner}@example.invalid", display_name="test",
            password_hash="disabled", created_at=datetime.now(UTC), research_profile={"research_topics": ["matching"]},
        ))
        await session.commit()
        report = await digest.generate_digest(owner)
        item = await digest.select_paper_for_reproduction(report.digest_id, owner, "target")

        async def scores():
            report = await digest.generate_digest(owner, refresh=True)
            await session.commit()
            return {i.arxiv_id: i.relevance_score for i in report.items}

        before = await scores()
        request = router.ReproduceRequest(
            paper_title=item.title, selected_source_id=item.arxiv_id, experiment_protocol=PROTOCOL,
            workspace_path=str(work), max_steps=3, cpu_limit=0.5, memory_limit_mb=256,
        )
        for mode in ("wrong", "correct", "repeat"):
            script = (
                "import json,sys\nprint(json.dumps([3, 1] if len(json.load(sys.stdin)) == 2 else [99] * 32))"
                if mode == "wrong" else
                "import json,sys\nfrom Levenshtein import distance\n"
                "print(json.dumps([distance(a,b) for a,b in json.load(sys.stdin)]))"
            )
            (work / "reproduce.py").write_text(script)
            trace = await router._execute(request, Planner(), session, str(uuid4()), owner)
            result = trace.working_memory_snapshot["experiment"]
            print(mode, trace.status, result.get("matches"), result.get("case_count"))
            assert result.get("case_count") == 32, (result, trace.final_summary)
            events = await memory.repository.list_feedback(owner)
            if mode == "wrong":
                assert trace.status == "FAILED"
                assert [e.action for e in events] == ["SELECTED_FOR_REPRO"]
            else:
                assert trace.status == "COMPLETED" and result["matches"] == 32
                assert [e.action for e in events] == ["SELECTED_FOR_REPRO", "OBJECTIVE_VERIFIED"]
            await session.commit()
        after = await scores()
        print("scores", before, after)
        assert after["related"] > before["related"]
        assert after["control"] == before["control"]


@pytest.mark.skipif(
    os.getenv("RUN_DATABASE_INTEGRATION_TESTS") != "1" or not os.getenv("REPLAY_WHEELS"),
    reason="requires test PostgreSQL, local python:3.11 and REPLAY_WHEELS",
)
def test_verified_feedback(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    wheels = root / "wheels"
    wheels.mkdir(parents=True)
    hashes = {}
    for name in ("levenshtein-0.27.1", "rapidfuzz-3.13.0"):
        wheel, = Path(os.environ["REPLAY_WHEELS"]).glob(f"{name}-cp311-*.whl")
        shutil.copyfile(wheel, wheels / wheel.name)
        hashes[wheel.name] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    image = subprocess.check_output(
        ["docker", "image", "inspect", "python:3.11", "--format", "{{.Id}}"], text=True,
    ).strip()
    (root / "catalog.json").write_text(json.dumps(dict(image_id=image, python_version="3.11", wheels=hashes)))
    monkeypatch.setattr(router.app_settings, "react_environment_root", root)
    draft = dict(supported=True, line=1, examples=[["kitten", "sitting"], ["", "a"]])
    monkeypatch.setattr(router, "build_llm_react_planner",
                        lambda **kw: JsonLlmReactPlanner(AsyncMock(return_value=json.dumps(draft))))
    work = tmp_path / "workspace"
    work.mkdir()
    (work / "README.md").write_text("Levenshtein edit distance.")
    owner = str(uuid4())

    async def run():
        await database_engine.dispose()
        try:
            await check_replay(work, owner)
        finally:
            async with async_session_factory.begin() as session:
                await session.execute(delete(AgentReactTraceModel).where(AgentReactTraceModel.owner_id == owner))
                for model in (PaperFeedbackModel, AgentResearchDigestModel):
                    await session.execute(delete(model).where(model.user_id == owner))
                await session.execute(delete(AgentUserModel).where(AgentUserModel.id == owner))
            await database_engine.dispose()

    asyncio.run(run())
