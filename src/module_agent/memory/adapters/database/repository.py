from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from module_agent.memory.domain.long_term import UserResearchProfile, PaperFeedbackRecord, EpisodicMemoryEntry
from module_agent.auth.adapters.database.models import AgentUserModel
from module_agent.memory.adapters.database.models import PaperFeedbackModel, EpisodicMemoryModel


class SqlAlchemyMemoryRepository:
    def __init__(self, session: AsyncSession, *, owner_id: str | None = None):
        self.owner_id = owner_id
        self.session = session

    async def _save(self, model, domain, obj, key):
        row = await self.session.get(model, key) if key is not None else None
        values = obj.model_dump(mode='json', exclude={'id'} if key is None else set())
        # Keep native datetimes for SQLAlchemy DateTime columns.
        for field in ('created_at', 'updated_at'):
            if field in values:
                values[field] = getattr(obj, field)
        if row is None:
            row = model(**values)
            self.session.add(row)
        else:
            for name, value in values.items():
                setattr(row, name, value)
        await self.session.flush()
        return domain.model_validate(row, from_attributes=True)

    async def _delete(self, model, key):
        row = await self.session.get(model, key)
        if row is not None:
            await self.session.delete(row)
            await self.session.flush()

    async def get_profile(self, user_id, *, for_update=False):
        statement = select(AgentUserModel).where(AgentUserModel.id == user_id)
        if for_update:
            statement = statement.with_for_update().execution_options(populate_existing=True)
        account = await self.session.scalar(statement)
        if account is None:
            return None
        return UserResearchProfile.model_validate(
            {"updated_at": account.created_at} | account.research_profile | {"user_id": user_id}
        )

    async def save_profile(self, profile):
        account = await self.session.get(AgentUserModel, profile.user_id)
        if account is None:
            raise LookupError("Research account not found")
        account.research_profile = profile.model_dump(mode="json", exclude={"user_id"})
        await self.session.flush()
        return profile

    async def delete_profile(self, user_id):
        account = await self.session.get(AgentUserModel, user_id)
        if account is not None:
            account.research_profile = {}
            await self.session.flush()

    async def add_feedback(self, feedback):
        if feedback.event_key:
            existing = await self.session.scalar(select(PaperFeedbackModel).where(
                PaperFeedbackModel.user_id == feedback.user_id,
                PaperFeedbackModel.event_key == feedback.event_key,
            ))
            if existing is not None:
                return PaperFeedbackRecord.model_validate(existing, from_attributes=True)
        return await self._save(PaperFeedbackModel, PaperFeedbackRecord, feedback, None)

    async def list_feedback(self, user_id, limit=500):
        rows = (await self.session.scalars(
            select(PaperFeedbackModel)
            .where(PaperFeedbackModel.user_id == user_id)
            .order_by(PaperFeedbackModel.id.desc())
            .limit(limit)
        )).all()
        return [PaperFeedbackRecord.model_validate(row, from_attributes=True) for row in reversed(rows)]

    async def clear_feedback(self, user_id):
        await self.session.execute(delete(PaperFeedbackModel).where(PaperFeedbackModel.user_id == user_id))

    async def delete_feedback(self, feedback_id):
        await self._delete(PaperFeedbackModel, feedback_id)

    def _episodes(self):
        if not self.owner_id:
            raise ValueError("Episode owner required")
        return select(EpisodicMemoryModel).where(EpisodicMemoryModel.owner_id == self.owner_id)

    async def add_episode(self, episode):
        if not self.owner_id:
            raise ValueError("Episode owner required")
        row = EpisodicMemoryModel(owner_id=self.owner_id, **episode.model_dump(exclude={"id"}))
        self.session.add(row)
        await self.session.flush()
        return EpisodicMemoryEntry.model_validate(row, from_attributes=True)

    async def get_episode(self, episode_id):
        row = await self.session.scalar(self._episodes().where(EpisodicMemoryModel.id == episode_id))
        return EpisodicMemoryEntry.model_validate(row, from_attributes=True) if row else None

    async def save_episode(self, episode):
        if episode.id is None:
            return await self.add_episode(episode)
        row = await self.session.scalar(self._episodes().where(EpisodicMemoryModel.id == episode.id))
        if row is None:
            raise LookupError("Episode not found")
        for key, value in episode.model_dump(exclude={"id"}).items():
            setattr(row, key, value)
        await self.session.flush()
        return EpisodicMemoryEntry.model_validate(row, from_attributes=True)

    async def list_episodes(self):
        rows = await self.session.scalars(self._episodes().order_by(EpisodicMemoryModel.id))
        return [EpisodicMemoryEntry.model_validate(row, from_attributes=True) for row in rows]

    async def delete_episode(self, episode_id):
        row = await self.session.scalar(self._episodes().where(EpisodicMemoryModel.id == episode_id))
        if row is not None:
            await self.session.delete(row)
            await self.session.flush()


class InMemoryMemoryRepository:
    def __init__(self):
        self.profiles = {}
        self.feedback = {}
        self.episodes = {}
        self._feedback_id = 0
        self._episode_id = 0

    async def get_profile(self, user_id, *, for_update=False):
        obj = self.profiles.get(user_id)
        return obj.model_copy(deep=True) if obj else None
    async def save_profile(self, profile):
        self.profiles[profile.user_id] = profile.model_copy(deep=True)
        return profile.model_copy(deep=True)
    async def delete_profile(self, user_id): self.profiles.pop(user_id, None)
    async def add_feedback(self, feedback):
        if feedback.event_key:
            for record in self.feedback.values():
                if record.user_id == feedback.user_id and record.event_key == feedback.event_key:
                    return record.model_copy(deep=True)
        self._feedback_id += 1
        obj = feedback.model_copy(update={'id': self._feedback_id}, deep=True)
        self.feedback[obj.id] = obj
        return obj.model_copy(deep=True)
    async def list_feedback(self, user_id, limit=500):
        return [v.model_copy(deep=True) for v in self.feedback.values() if v.user_id == user_id][-limit:]

    async def clear_feedback(self, user_id):
        for key in [key for key, record in self.feedback.items() if record.user_id == user_id]:
            self.feedback.pop(key)
    async def delete_feedback(self, feedback_id): self.feedback.pop(feedback_id, None)
    async def add_episode(self, episode):
        self._episode_id += 1
        obj = episode.model_copy(update={'id': self._episode_id}, deep=True)
        self.episodes[obj.id] = obj
        return obj.model_copy(deep=True)
    async def get_episode(self, episode_id):
        obj = self.episodes.get(episode_id)
        return obj.model_copy(deep=True) if obj else None
    async def save_episode(self, episode):
        if episode.id is None: return await self.add_episode(episode)
        self.episodes[episode.id] = episode.model_copy(deep=True)
        return episode.model_copy(deep=True)
    async def list_episodes(self): return [v.model_copy(deep=True) for v in self.episodes.values()]
    async def delete_episode(self, episode_id): self.episodes.pop(episode_id, None)
