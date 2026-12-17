import asyncio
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
from module_agent.memory.api.research_activity import record_search
from module_agent.memory.api.router import memory_router
from module_agent.memory.application.service import MemoryService
from module_agent.literature.adapters.database.models.run import LiteratureRunModel
from module_agent.literature.api.router import literature_router
from module_agent.literature.domain.search import SearchRequest
from module_agent.shared.config import AppSettings
from module_agent.shared.database.session import async_session_factory, get_database_session


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DATABASE_INTEGRATION_TESTS") != "1", reason="requires PostgreSQL integration opt-in",
)


def test_authenticated_profile_daily_generation_and_memory():
    class Feed:
        async def fetch_recent(self, queries, max_results=25):
            return [DigestPaperCandidate(
                arxiv_id="2612.08765", title="RAG with sparse retrieval",
                abstract="We evaluate RAG with sparse retrieval on three benchmark datasets and compare prior baselines.",
                authors=["A Researcher"], categories=[], published_at=datetime.now(UTC),
            )]

    def service(session: Annotated[AsyncSession, Depends(get_database_session, scope="function")]):
        return ResearchDigestService(MemoryService(SqlAlchemyMemoryRepository(session)), Feed(), SqlAlchemyDigestRepository(session))

    async def run():
        app = FastAPI()
        settings = AppSettings(_env_file=None, app_env="production", api_prefix="/api", api_auth_token="fixture-only")
        register_api_auth_middleware(app, settings)
        app.include_router(auth_router, prefix="/api/v1")
        app.include_router(digest_router, prefix="/api/v1")
        app.include_router(memory_router, prefix="/api/v1")
        app.include_router(literature_router, prefix="/api")
        app.dependency_overrides[get_digest_service] = service
        ids = []
        run_id = None
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                for _ in range(2):
                    account = f"test-{uuid4().hex}"
                    response = await client.post("/api/v1/auth/register", json={
                        "username": account, "email": f"{account}@example.invalid", "password": "fixture-test",
                        "research_profile": {"research_topics": ["RAG"], "occupation": "Researcher"},
                    })
                    assert response.status_code == 200
                    data = response.json()
                    ids.append(data["user"]["id"])
                    if len(ids) == 1:
                        headers = {"Authorization": f"Bearer {data['access_token']}"}
                me, other = ids
                profile_path = f"/api/v1/memory/profiles/{me}"
                assert (await client.get(profile_path, headers=headers)).json()["occupation"] == "Researcher"
                assert (await client.get(f"/api/v1/memory/profiles/{other}", headers=headers)).status_code == 404
                assert (await client.post("/api/v1/digest/generate", headers=headers, json={"user_id": other})).status_code == 404
                quotas_at_response_start = []

                async def observe_profile_commit(scope, receive, send):
                    async def observe(message):
                        if message["type"] == "http.response.start":
                            async with async_session_factory() as session:
                                profile = await SqlAlchemyMemoryRepository(session).get_profile(me)
                                quotas_at_response_start.append(profile.digest_per_topic_k)
                        await send(message)

                    await app(scope, receive, observe)

                async with AsyncClient(transport=ASGITransport(app=observe_profile_commit), base_url="http://test") as writer:
                    response = await writer.put(profile_path, headers=headers, json={"digest_per_topic_k": 2})
                assert response.status_code == 200
                assert quotas_at_response_start == [2]
                date = datetime.now(UTC).date()
                search = SearchRequest(
                    topic="RAG", description="RAG evaluation", start_date=date, end_date=date,
                    keywords=["sparse retrieval"], max_results=3,
                )
                response = await client.post(
                    "/api/literature/runs",
                    headers={"Authorization": "Bearer fixture-only", "X-Research-Authorization": headers["Authorization"].split()[1]},
                    json=search.model_dump(mode="json"),
                )
                assert response.status_code == 201
                run_id = response.json()["id"]
                await asyncio.gather(record_search(me, search, run_id), record_search(me, search, run_id))
                responses = await asyncio.gather(*(
                    client.post("/api/v1/digest/generate", headers=headers, json={}) for _ in range(2)
                ))
                assert all(response.status_code == 200 for response in responses)
                assert responses[0].json()["digest_id"] == responses[1].json()["digest_id"]
                report = responses[0].json()
                assert report["items"][0]["topic"] == "RAG"
                assert (await client.post(
                    f"/api/v1/digest/{report['digest_id']}/select", headers=headers,
                    json={"arxiv_id": report["items"][0]["arxiv_id"]},
                )).json()["selected_for_repro"]
                async with async_session_factory() as session:
                    events = await SqlAlchemyMemoryRepository(session).list_feedback(me)
                    assert [event.action for event in events] == ["SEARCHED", "SELECTED_FOR_REPRO"]
                response = await client.put(profile_path, headers=headers, json={"personalization_enabled": False})
                assert response.status_code == 200
                await record_search(me, search)
                async with async_session_factory() as session:
                    assert len(await SqlAlchemyMemoryRepository(session).list_feedback(me)) == 2
                item = report["items"][0]
                assert (await client.post(f"{profile_path}/feedback", headers=headers, json={
                    "paper_source_id": item["arxiv_id"], "title": item["title"], "action": "DISMISSED",
                })).status_code == 200
                listed = (await client.get(f"/api/v1/digest/users/{me}", headers=headers)).json()[0]
                assert listed["items"] == [] and item["title"] not in listed["markdown_summary"]
                assert (await client.delete(f"{profile_path}/feedback", headers=headers)).status_code == 204
                async with async_session_factory() as session:
                    assert await SqlAlchemyMemoryRepository(session).list_feedback(me) == []
        finally:
            async with async_session_factory.begin() as session:
                if run_id is not None:
                    await session.execute(delete(LiteratureRunModel).where(LiteratureRunModel.id == run_id))
                for model in (PaperFeedbackModel, AgentResearchDigestModel):
                    await session.execute(delete(model).where(model.user_id.in_(ids)))
                await session.execute(delete(AgentUserModel).where(AgentUserModel.id.in_(ids)))

    asyncio.run(run())
