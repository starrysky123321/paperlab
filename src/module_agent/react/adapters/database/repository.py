from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from module_agent.react.domain.trace import ReactRunTrace
from module_agent.react.adapters.database.models import AgentReactTraceModel


class InMemoryReactTraceRepository:
    def __init__(self): self.traces: dict[str, ReactRunTrace] = {}
    async def save(self, trace: ReactRunTrace) -> ReactRunTrace:
        self.traces[trace.trace_id] = trace.model_copy(deep=True)
        return trace
    async def get(self, trace_id: str) -> ReactRunTrace | None:
        trace = self.traces.get(trace_id)
        return trace.model_copy(deep=True) if trace else None
    async def running_ids(self) -> set[str]:
        return {trace.trace_id for trace in self.traces.values() if trace.status == 'RUNNING'}

    async def list_recent(self, limit: int = 20) -> list[ReactRunTrace]:
        return [t.model_copy(deep=True) for t in sorted(self.traces.values(), key=lambda t: t.created_at, reverse=True)[:limit]]


class SqlAlchemyReactTraceRepository:
    def __init__(self, session: AsyncSession, owner_id: str):
        if not owner_id:
            raise ValueError("Trace owner required")
        self.session = session
        self.owner_id = owner_id

    def _query(self):
        return select(AgentReactTraceModel).where(AgentReactTraceModel.owner_id == self.owner_id)

    async def save(self, trace: ReactRunTrace) -> ReactRunTrace:
        row = await self.session.scalar(self._query().where(AgentReactTraceModel.trace_id == trace.trace_id))
        if row is None:
            # A collision with another account must fail the primary key constraint, never update it.
            self.session.add(AgentReactTraceModel(owner_id=self.owner_id, **trace.model_dump()))
        else:
            for key, value in trace.model_dump().items():
                setattr(row, key, value)
        await self.session.commit()
        return trace

    async def get(self, trace_id: str) -> ReactRunTrace | None:
        row = await self.session.scalar(self._query().where(AgentReactTraceModel.trace_id == trace_id))
        return ReactRunTrace.model_validate(row, from_attributes=True) if row else None

    async def running_ids(self) -> set[str]:
        query = self._query().with_only_columns(AgentReactTraceModel.trace_id)
        return set(await self.session.scalars(query.where(AgentReactTraceModel.status == "RUNNING")))

    async def list_recent(self, limit: int = 20) -> list[ReactRunTrace]:
        query = self._query().order_by(AgentReactTraceModel.created_at.desc()).limit(limit)
        rows = await self.session.scalars(query)
        return [ReactRunTrace.model_validate(row, from_attributes=True) for row in rows]
