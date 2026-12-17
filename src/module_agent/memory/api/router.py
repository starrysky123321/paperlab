from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from module_agent.auth.api.dependencies import CurrentUser, require_owner
from module_agent.auth.domain.user import ResearchProfile
from module_agent.shared.database.session import get_database_session
from module_agent.memory.adapters.database.repository import SqlAlchemyMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.long_term import UserResearchProfile, PaperFeedbackRecord, EpisodicMemoryEntry, FeedbackAction

memory_router = APIRouter(prefix='/memory', tags=['memory'])


def get_memory_service(
    user: CurrentUser,
    session: Annotated[AsyncSession, Depends(get_database_session, scope="function")],
) -> MemoryService:
    return MemoryService(SqlAlchemyMemoryRepository(session, owner_id=user.id))


class ProfileUpdate(ResearchProfile):
    digest_top_k: int = Field(default=8, ge=1, le=30)
    digest_per_topic_k: int = Field(default=3, ge=1, le=10)
    digest_require_code: bool = False


class FeedbackRequest(BaseModel):
    paper_source_id: str = Field(min_length=1, max_length=255)
    title: str = Field(max_length=500)
    action: FeedbackAction
    keywords: list[str] = Field(default_factory=list, max_length=60)
    note: str | None = Field(default=None, max_length=500)


class EpisodeRequest(BaseModel):
    paper_title: str
    repo_url: str | None = None
    error_signature: str
    error_category: str
    root_cause: str
    fix_strategy: str
    verified: Literal[False] = False
    tags: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None


class RecallRequest(BaseModel):
    query: str
    error_category: str | None = None
    limit: int = Field(default=5, ge=1, le=100)


Service = Annotated[MemoryService, Depends(get_memory_service)]


@memory_router.get('/profiles/{user_id}', response_model=UserResearchProfile)
async def get_profile(user_id: str, service: Service, user: CurrentUser):
    require_owner(user, user_id)
    return await service.get_or_create_profile(user_id)


@memory_router.put('/profiles/{user_id}', response_model=UserResearchProfile)
async def update_profile(user_id: str, request: ProfileUpdate, service: Service, user: CurrentUser):
    require_owner(user, user_id)
    return await service.update_profile(user_id, **request.model_dump(exclude_unset=True, exclude_none=True))


@memory_router.post('/profiles/{user_id}/feedback', response_model=PaperFeedbackRecord)
async def record_feedback(user_id: str, request: FeedbackRequest, service: Service, user: CurrentUser):
    require_owner(user, user_id)
    if request.action not in {FeedbackAction.LIKED, FeedbackAction.DISMISSED}:
        raise HTTPException(status_code=422, detail="Unsupported paper feedback action")
    event_key = f"manual:{request.action.value}:{uuid5(NAMESPACE_URL, request.paper_source_id)}"
    return await service.record_feedback(user_id=user_id, event_key=event_key, **request.model_dump())


@memory_router.delete("/profiles/{user_id}/feedback", status_code=204)
async def clear_feedback(user_id: str, service: Service, user: CurrentUser):
    require_owner(user, user_id)
    await service.clear_feedback(user.id)
    return Response(status_code=204)


@memory_router.post('/episodes', response_model=EpisodicMemoryEntry)
async def remember_episode(request: EpisodeRequest, service: Service):
    return await service.remember_episode(**request.model_dump())


@memory_router.post('/episodes/recall', response_model=list[EpisodicMemoryEntry])
async def recall_episodes(request: RecallRequest, service: Service):
    return await service.recall_episodes(**request.model_dump())
