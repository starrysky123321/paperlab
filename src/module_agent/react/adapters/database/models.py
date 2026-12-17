from datetime import datetime
from typing import Any
from sqlalchemy import DateTime, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from module_agent.shared.database.base import Base


class AgentReactTraceModel(Base):
    __tablename__ = 'agent_react_traces'
    owner_id: Mapped[str | None] = mapped_column(String(64), index=True)
    trace_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    paper_title: Mapped[str] = mapped_column(Text)
    workspace_path: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32))
    steps_taken: Mapped[int] = mapped_column(Integer)
    max_steps: Mapped[int] = mapped_column(Integer)
    final_summary: Mapped[str | None] = mapped_column(Text)
    working_memory_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB(), 'postgresql'))
    episode_memory_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
