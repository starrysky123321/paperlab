from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from module_agent.auth.api.dependencies import CurrentUser, require_owner
from module_agent.digest.adapters.recall import DigestSourcesUnavailable, SharedDigestFeed
from module_agent.digest.application.service import ResearchDigestService
from module_agent.digest.domain.models import DigestItem, ResearchDigestReport
from module_agent.digest.factory import build_digest_feed, build_digest_service
from module_agent.shared.database.session import get_database_session

digest_router = APIRouter(prefix="/digest", tags=["digest"])


@lru_cache(maxsize=1)
def get_digest_feed() -> SharedDigestFeed:
    return build_digest_feed()


def get_digest_service(
    session: Annotated[AsyncSession, Depends(get_database_session, scope="function")],
    feed: Annotated[SharedDigestFeed, Depends(get_digest_feed)],
) -> ResearchDigestService:
    return build_digest_service(session, feed)


Service = Annotated[ResearchDigestService, Depends(get_digest_service)]


class GenerateRequest(BaseModel):
    user_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=30)
    per_topic_k: int | None = Field(default=None, ge=1, le=10)
    require_code: bool | None = None
    max_fetch: int = Field(default=25, ge=1, le=1000)
    refresh: bool = False


class SelectRequest(BaseModel):
    user_id: str | None = None
    arxiv_id: str = Field(min_length=1, max_length=255)


@digest_router.post("/generate", response_model=ResearchDigestReport)
async def generate(request: GenerateRequest, service: Service, user: CurrentUser):
    require_owner(user, request.user_id)
    try:
        return await service.generate_digest(user.id, request.top_k, request.max_fetch, refresh=request.refresh, require_code=request.require_code, per_topic_k=request.per_topic_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DigestSourcesUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@digest_router.get("/users/{user_id}", response_model=list[ResearchDigestReport])
async def list_digests(user_id: str, service: Service, user: CurrentUser, limit: int = Query(10, ge=1, le=100)):
    require_owner(user, user_id)
    return await service.list_reports(user.id, limit)


@digest_router.post("/{digest_id}/select", response_model=DigestItem)
async def select(digest_id: str, request: SelectRequest, service: Service, user: CurrentUser):
    require_owner(user, request.user_id)
    try:
        return await service.select_paper_for_reproduction(digest_id, user.id, request.arxiv_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
