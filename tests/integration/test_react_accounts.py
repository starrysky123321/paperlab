"""Real account authentication and database boundaries with a scripted planner."""

import asyncio
import os
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from module_agent.api.auth import register_api_auth_middleware
from module_agent.auth.adapters.database.models import AgentUserModel
from module_agent.auth.api.router import auth_router
from module_agent.memory.adapters.database.models import EpisodicMemoryModel
from module_agent.memory.adapters.database.repository import SqlAlchemyMemoryRepository
from module_agent.memory.api.router import memory_router
from module_agent.memory.application.service import MemoryService
from module_agent.react.adapters.database.models import AgentReactTraceModel
from module_agent.react.adapters.tools import RecallMemoryTool
from module_agent.react.api import router
from module_agent.react.domain.trace import ReactDecision
from module_agent.shared.config import AppSettings
from module_agent.shared.database.session import async_session_factory, database_engine

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DATABASE_INTEGRATION_TESTS") != "1", reason="requires PostgreSQL integration opt-in",
)


class Planner:
    async def decide(self, *args, **kwargs):
        return ReactDecision(thought="stop", action="abort")


async def check_accounts(tmp_path):
    app = FastAPI()
    register_api_auth_middleware(app, AppSettings(
        _env_file=None, app_env="production", api_prefix="/api", api_auth_token="fixture",
    ))
    for api in (auth_router, memory_router, router.react_router):
        app.include_router(api, prefix="/api/v1")
    app.dependency_overrides[router.get_react_planner] = Planner
    ids = []
    headers = []
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/api/v1/") as client:
        try:
            for _ in range(2):
                name = f"scope-{uuid4().hex}"
                response = await client.post("auth/register", json={
                    "username": name, "email": f"{name}@example.invalid", "password": uuid4().hex,
                })
                account = response.raise_for_status().json()
                ids.append(account["user"]["id"])
                headers.append({"Authorization": "Bearer " + account["access_token"]})
            alice, bob = headers
            assert (await client.get("react/traces")).status_code == 401
            body = {"paper_title": "Private paper", "owner_id": ids[1]}
            assert (await client.post("react/reproduce", headers=alice, json=body | {
                "sandbox_mode": "local",
            })).status_code == 403
            inputs = tmp_path / "workspaces" / "inputs"
            work = inputs / ids[0] / "sample"
            work.mkdir(parents=True)
            for denied in (str(work), "../" + ids[0] + "/sample"):
                assert (await client.post("react/reproduce", headers=bob, json=body | {
                    "workspace_path": denied,
                })).status_code == 403
            sync = await client.post("react/reproduce", headers=alice, json=body | {"workspace_path": "sample"})
            assert sync.raise_for_status().json()["workspace_path"] == str(work)
            job = await client.post("react/reproduce", headers=alice, json=body | {"async_mode": True})
            trace = job.raise_for_status().json()
            key = trace["trace_id"]
            path = f"react/traces/{key}"
            if key in router._active_tasks:
                await asyncio.wait_for(router._active_tasks[key], timeout=10)
            assert (await client.get(path, headers=alice)).json()["status"] == "FAILED"
            assert len((await client.get("react/traces", headers=alice)).json()) == 2
            assert (await client.get("react/traces", headers=bob)).json() == []
            assert (await client.get(path, headers=bob)).status_code == 404
            assert (await client.post(path + "/cancel", headers=bob)).status_code == 404
            cleanup = "react/workspaces/cleanup"
            assert (await client.post(cleanup, headers=bob)).json()["removed_count"] == 0
            managed = tmp_path / "workspaces" / "reproduction" / ids[0] / key
            assert managed.is_dir()
            assert (await client.post(cleanup, headers=alice)).json()["removed_count"] == 1
            assert not managed.exists() and work.is_dir()

            data = dict(paper_title="Private paper", error_signature="missing yaml",
                        error_category="dependency", root_cause="missing module", fix_strategy="install PyYAML")
            assert (await client.post("memory/episodes", headers=alice, json=data | {"verified": True})).status_code == 422
            manual = await client.post("memory/episodes", headers=alice, json=data)
            assert manual.raise_for_status().json()["verified"] is False
            async with async_session_factory.begin() as session:
                mine = SqlAlchemyMemoryRepository(session, owner_id=ids[0])
                other = SqlAlchemyMemoryRepository(session, owner_id=ids[1])
                episode = await MemoryService(mine).remember_episode(**data, verified=True)
                assert await other.get_episode(episode.id) is None
                with pytest.raises(LookupError):
                    await other.save_episode(episode)
                await other.delete_episode(episode.id)
                assert await mine.get_episode(episode.id)
                args = {"query": "missing yaml"}
                assert "PyYAML" in (await RecallMemoryTool(MemoryService(mine)).execute(args)).output
                assert "PyYAML" not in (await RecallMemoryTool(MemoryService(other)).execute(args)).output
            for auth, count in ((alice, 2), (bob, 0)):
                result = await client.post("memory/episodes/recall", headers=auth, json=args)
                assert len(result.raise_for_status().json()) == count
        finally:
            async with async_session_factory.begin() as session:
                for model in (AgentReactTraceModel, EpisodicMemoryModel):
                    await session.execute(delete(model).where(model.owner_id.in_(ids)))
                await session.execute(delete(AgentUserModel).where(AgentUserModel.id.in_(ids)))


def test_account_boundaries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        await database_engine.dispose()
        try:
            await check_accounts(tmp_path)
        finally:
            await database_engine.dispose()

    asyncio.run(run())
