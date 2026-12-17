"""Two-account ranking experiment using the API, PostgreSQL and a synthetic feed."""

import asyncio
import json
import os
from datetime import UTC, datetime
from typing import Annotated
from uuid import uuid4

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from module_agent.api.auth import register_api_auth_middleware
from module_agent.auth.adapters.database.models import AgentUserModel
from module_agent.auth.api.router import auth_router
from module_agent.digest.adapters.database.models import AgentResearchDigestModel
from module_agent.digest.adapters.database.repository import SqlAlchemyDigestRepository
from module_agent.digest.api.router import digest_router, get_digest_service
from module_agent.digest.application.service import ResearchDigestService
from module_agent.digest.domain.models import DigestPaperCandidate
from module_agent.memory.adapters.database.models import PaperFeedbackModel
from module_agent.memory.adapters.database.repository import SqlAlchemyMemoryRepository
from module_agent.memory.api.router import memory_router
from module_agent.memory.application.service import MemoryService
from module_agent.shared.config import AppSettings
from module_agent.shared.database.session import async_session_factory, database_engine, get_database_session

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DATABASE_INTEGRATION_TESTS") != "1", reason="requires PostgreSQL integration opt-in",
)

TITLES = {
    "A": "RAG with sparse retrieval",
    "B": "RAG with sparse retrieval for archives",
    "C": "RAG with dense embeddings",
    "D": "RAG with query rewriting",
    "E": "RAG with graph retrieval",
    "F": "RAG with graph retrieval for libraries",
}


class Feed:
    def __init__(self):
        self.published = datetime.now(UTC)

    async def fetch_recent(self, queries, max_results=25):
        return [
            DigestPaperCandidate(
                arxiv_id=key, title=title, authors=["Test Author"], categories=[],
                abstract="We evaluate RAG against baselines on three datasets.",
                published_at=self.published,
            )
            for key, title in TITLES.items()
        ]


async def experiment():
    feed = Feed()

    def service(session: Annotated[AsyncSession, Depends(get_database_session, scope="function")]):
        return ResearchDigestService(
            MemoryService(SqlAlchemyMemoryRepository(session)), feed, SqlAlchemyDigestRepository(session)
        )

    app = FastAPI()
    register_api_auth_middleware(app, AppSettings(
        _env_file=None, app_env="production", api_prefix="/api", api_auth_token="fixture-only"
    ))
    for router in (auth_router, digest_router, memory_router):
        app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_digest_service] = service
    users, headers, results = {}, {}, {}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/api/v1/") as client:
        async def generate(user, label, refresh=True):
            response = await client.post("digest/generate", headers=headers[user], json={"refresh": refresh})
            report = response.raise_for_status().json()
            results[label] = [item["arxiv_id"] for item in report["items"]]
            return report

        try:
            for user in ("sparse", "graph"):
                name = f"rank-{uuid4().hex}"
                response = await client.post("auth/register", json={
                    "username": name, "email": f"{name}@example.invalid", "password": uuid4().hex,
                    "research_profile": {
                        "research_topics": ["RAG"], "current_research": f"{user} retrieval",
                        "digest_per_topic_k": 6,
                    },
                })
                account = response.raise_for_status().json()
                users[user] = account["user"]["id"]
                headers[user] = {"Authorization": "Bearer " + account["access_token"]}

            initial = await generate("sparse", "sparse_before")
            await generate("graph", "graph_before")
            assert results["sparse_before"][:2] == ["A", "B"]
            assert results["graph_before"][:2] == ["E", "F"]
            target = next(item for item in initial["items"] if item["arxiv_id"] == "E")
            me = headers["sparse"]
            profile = f"memory/profiles/{users['sparse']}"
            feedback = f"{profile}/feedback"
            selection = f"digest/{initial['digest_id']}/select"
            body = {
                "paper_source_id": "E", "title": target["title"], "action": "LIKED",
                "keywords": list(dict.fromkeys([target["topic"], *target["feature_tags"], *target["matched_terms"]])),
            }
            assert (await client.post(feedback, headers=headers["graph"], json=body)).status_code == 404
            assert (await client.post(selection, headers=headers["graph"], json={"arxiv_id": "E"})).status_code == 404
            assert (await client.post(feedback, headers=me, json=body | {"action": "REPRODUCED"})).status_code == 422
            for _ in range(2):
                (await client.post(feedback, headers=me, json=body)).raise_for_status()
            await generate("sparse", "liked")
            assert results["liked"][:2] == ["E", "F"]
            async with async_session_factory() as session:
                events = await SqlAlchemyMemoryRepository(session).list_feedback(users["sparse"])
                assert [event.action for event in events] == ["LIKED"]
            (await client.put(profile, headers=me, json={"personalization_enabled": False})).raise_for_status()
            await generate("sparse", "disabled")
            assert results["disabled"] == results["sparse_before"]
            (await client.put(profile, headers=me, json={"personalization_enabled": True})).raise_for_status()
            (await client.delete(feedback, headers=me)).raise_for_status()
            for _ in range(2):
                (await client.post(selection, headers=me, json={"arxiv_id": "E"})).raise_for_status()
            await generate("sparse", "selected_for_repro")
            assert results["selected_for_repro"][:2] == ["E", "F"]
            (await client.post(feedback, headers=me, json=body | {"action": "DISMISSED"})).raise_for_status()
            for refresh in (False, True):
                label = "dismissed_refresh" if refresh else "dismissed_cached"
                report = await generate("sparse", label, refresh)
                assert "E" not in results[label] and len(results[label]) == 5
                assert "### " + target["title"] + "\n" not in report["markdown_summary"]
            await generate("graph", "graph_after")
            assert results["graph_after"] == results["graph_before"]
            async with async_session_factory() as session:
                repo = SqlAlchemyMemoryRepository(session)
                assert not await repo.list_feedback(users["graph"])
                events = await repo.list_feedback(users["sparse"])
                assert [event.action for event in events] == ["SELECTED_FOR_REPRO", "DISMISSED"]
            (await client.delete(feedback, headers=me)).raise_for_status()
            await generate("sparse", "cleared")
            assert results["cleared"] == results["sparse_before"]
            print(json.dumps(results, sort_keys=True))
        finally:
            async with async_session_factory.begin() as session:
                for model in (PaperFeedbackModel, AgentResearchDigestModel):
                    await session.execute(delete(model).where(model.user_id.in_(list(users.values()))))
                await session.execute(delete(AgentUserModel).where(AgentUserModel.id.in_(list(users.values()))))


def test_two_account_feedback_ranking():
    async def run():
        await database_engine.dispose()
        try:
            await experiment()
        finally:
            await database_engine.dispose()

    asyncio.run(run())
