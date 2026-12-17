from datetime import datetime, timezone
from enum import Enum
from typing import Protocol

from pydantic import BaseModel, Field

from module_agent.auth.domain.user import ResearchProfile


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class FeedbackAction(str, Enum):
    SEARCHED = 'SEARCHED'
    SELECTED = 'SELECTED'
    LIKED = 'LIKED'
    DISMISSED = 'DISMISSED'
    SELECTED_FOR_REPRO = 'SELECTED_FOR_REPRO'
    OBJECTIVE_VERIFIED = 'OBJECTIVE_VERIFIED'
    REPRODUCED = 'REPRODUCED'


class UserResearchProfile(ResearchProfile):
    user_id: str
    digest_top_k: int = Field(default=8, ge=1, le=30)
    digest_per_topic_k: int = Field(default=3, ge=1, le=10)
    digest_require_code: bool = False
    updated_at: datetime = Field(default_factory=utcnow)


class PaperFeedbackRecord(BaseModel):
    id: int | None = None
    user_id: str
    paper_source_id: str
    title: str
    action: FeedbackAction
    keywords: list[str] = Field(default_factory=list)
    note: str | None = None
    event_key: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class EpisodicMemoryEntry(BaseModel):
    id: int | None = None
    paper_title: str
    repo_url: str | None = None
    error_signature: str
    error_category: str
    root_cause: str
    fix_strategy: str
    verified: bool = True
    tags: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    hit_count: int = 0
    created_at: datetime = Field(default_factory=utcnow)


class MemoryRepository(Protocol):
    async def get_profile(self, user_id: str, *, for_update: bool = False) -> UserResearchProfile | None: ...
    async def save_profile(self, profile: UserResearchProfile) -> UserResearchProfile: ...
    async def delete_profile(self, user_id: str) -> None: ...
    async def add_feedback(self, feedback: PaperFeedbackRecord) -> PaperFeedbackRecord: ...
    async def list_feedback(self, user_id: str, limit: int = 500) -> list[PaperFeedbackRecord]: ...
    async def clear_feedback(self, user_id: str) -> None: ...
    async def delete_feedback(self, feedback_id: int) -> None: ...
    async def add_episode(self, episode: EpisodicMemoryEntry) -> EpisodicMemoryEntry: ...
    async def get_episode(self, episode_id: int) -> EpisodicMemoryEntry | None: ...
    async def save_episode(self, episode: EpisodicMemoryEntry) -> EpisodicMemoryEntry: ...
    async def list_episodes(self) -> list[EpisodicMemoryEntry]: ...
    async def delete_episode(self, episode_id: int) -> None: ...
