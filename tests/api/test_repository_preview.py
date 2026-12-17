from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from module_agent.auth.api.dependencies import current_user
from module_agent.bootstrap.api_dependencies import get_code_agent
from module_agent.code.api.router import code_router
from module_agent.code.application.discovery import RepositoryDiscoveryResult
from module_agent.code.domain.artifact import DiscoveryAudit, RepositoryAssessment
from module_agent.code.domain.repository import RepositoryCandidate


@pytest.mark.parametrize("trusted,blocked", [(True, False), (False, False), (True, True)])
def test_preview_requires_account_and_only_recommends_usable_match(trusted, blocked):
    app = FastAPI()
    app.include_router(code_router)
    url = "https://github.com/team/graph"
    item = RepositoryCandidate(
        full_name="team/graph", repository_url=url, owner_login="team",
        readme_text="raw readme",
    )
    audit = DiscoveryAudit(
        decision="recommend" if trusted else "review",
        events=["internal event"],
        sources=["https://example.org/paper"],
        assessment=RepositoryAssessment(
            ownership="author", implementation_type="implementation",
            supports_requested_reproduction=not blocked,
            execution_blocker="missing dataset" if blocked else None,
        ),
    )
    agent = AsyncMock()
    agent.discover_repository.return_value = RepositoryDiscoveryResult(
        [item], [item] if trusted else [], item, trusted, audit=audit
    )
    app.dependency_overrides[get_code_agent] = lambda: agent
    with TestClient(app) as client:
        body = {"title": "Graph", "authors": ["Li"]}
        assert client.post("/code/discover", json=body).status_code == 401
        agent.discover_repository.assert_not_called()
        app.dependency_overrides[current_user] = lambda: object()
        for invalid in ({"paper_id": 2}, {"method_profile": {}}):
            assert client.post("/code/discover", json=body | invalid).status_code == 422
        response = client.post("/code/discover", json=body)
        assert response.status_code == 200
        assert response.json() == {
            "repository_url": url if trusted and not blocked else None,
            "candidates": [url],
            "sources": audit.sources,
            "reason": "missing dataset" if blocked else "",
        }
        agent.discover_repository.assert_awaited_once()
        assert agent.discover_repository.await_args.args[0].authors == ["Li"]
