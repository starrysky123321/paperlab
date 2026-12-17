from datetime import UTC, datetime
from hashlib import sha256
from typing import Annotated

from fastapi import BackgroundTasks, Depends, Request

from module_agent.auth.security import InvalidTokenError, decode_access_token
from module_agent.literature.adapters.database.repositories.paper import SqlAlchemyPaperRepository
from module_agent.literature.adapters.database.repositories.run import SqlAlchemyLiteratureRunRepository
from module_agent.literature.application.result import LiteratureResultService
from module_agent.literature.domain.normalization import normalize_arxiv_id, normalize_doi, paper_feature_tags
from module_agent.literature.domain.search import SearchRequest
from module_agent.memory.adapters.database.repository import SqlAlchemyMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.long_term import FeedbackAction
from module_agent.shared.database.session import async_session_factory
from module_agent.shared.logging import logger


class ResearchActivity:
    def __init__(self, tasks: BackgroundTasks, user_id: str | None):
        self.tasks = tasks
        self.user_id = user_id

    def searched(self, request: SearchRequest, run_id: int | None = None) -> None:
        if self.user_id:
            self.tasks.add_task(record_search, self.user_id, request, run_id)

    def selected(self, run_id: int, paper_ids: list[int]) -> None:
        if self.user_id:
            self.tasks.add_task(record_selection, self.user_id, run_id, paper_ids)


def get_research_activity(request: Request, tasks: BackgroundTasks) -> ResearchActivity:
    token = request.headers.get("X-Research-Authorization")
    if token is None:
        scheme, _, value = request.headers.get("Authorization", "").partition(" ")
        token = value if scheme.lower() == "bearer" else None
    try:
        user_id = decode_access_token(token)["sub"] if token else None
    except InvalidTokenError:
        user_id = None
    return ResearchActivity(tasks, user_id)


Activity = Annotated[ResearchActivity, Depends(get_research_activity)]


async def record_search(user_id: str, request: SearchRequest, run_id: int | None = None) -> None:
    topics = [request.topic, *request.keywords[:10]]
    fingerprint = sha256("\n".join(topics).casefold().encode()).hexdigest()
    event_key = f"search:{run_id}" if run_id else f"search:{datetime.now(UTC).date()}:{fingerprint}"
    try:
        async with async_session_factory.begin() as session:
            repository = SqlAlchemyMemoryRepository(session)
            profile = await repository.get_profile(user_id, for_update=True)
            if profile and profile.personalization_enabled:
                await MemoryService(repository).record_feedback(
                    user_id, str(run_id) if run_id else fingerprint, request.topic,
                    FeedbackAction.SEARCHED, topics, event_key=event_key,
                )
    except Exception as exc:
        logger.warning("Research search activity could not be stored ({})", type(exc).__name__)


async def record_selection(user_id: str, run_id: int, paper_ids: list[int]) -> None:
    try:
        async with async_session_factory.begin() as session:
            repository = SqlAlchemyMemoryRepository(session)
            profile = await repository.get_profile(user_id, for_update=True)
            if not profile or not profile.personalization_enabled:
                return
            run_repository = SqlAlchemyLiteratureRunRepository(session)
            run = await run_repository.get_by_id(run_id)
            if run is None:
                return
            papers = await LiteratureResultService(SqlAlchemyPaperRepository(session), run_repository).get_papers(run_id)
            memory = MemoryService(repository)
            for paper in papers:
                if paper.id not in paper_ids:
                    continue
                method = paper.method_profile
                tags = [run.request.topic, *run.request.keywords[:5], *paper_feature_tags(paper.title, paper.abstract or ""), *paper.matched_terms]
                if method:
                    tags.extend(term for term in (method.module_type, method.core_method, *method.applicable_tasks) if term)
                paper_id = normalize_arxiv_id(paper.landing_page_url) or normalize_arxiv_id(paper.doi)
                paper_id = paper_id or normalize_doi(paper.doi) or paper.source_id
                await memory.record_feedback(
                    user_id, paper_id[:255], paper.title, FeedbackAction.SELECTED, tags,
                    event_key=f"selection:{run_id}:{paper.id}",
                )
    except Exception as exc:
        logger.warning("Research selection activity could not be stored ({})", type(exc).__name__)
