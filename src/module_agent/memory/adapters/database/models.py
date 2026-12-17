from datetime import datetime
from sqlalchemy import BigInteger, Boolean, DateTime, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from module_agent.shared.database.base import Base

json_type = JSON().with_variant(JSONB(), 'postgresql')
id_type = BigInteger().with_variant(Integer(), 'sqlite')


class PaperFeedbackModel(Base):
    __tablename__ = 'agent_paper_feedback'
    __table_args__ = (UniqueConstraint('user_id', 'event_key', name='uq_agent_feedback_user_event'),)
    id: Mapped[int] = mapped_column(id_type, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(255), index=True)
    paper_source_id: Mapped[str] = mapped_column(String(255), index=True)
    title: Mapped[str] = mapped_column(Text)
    action: Mapped[str] = mapped_column(String(32))
    keywords: Mapped[list[str]] = mapped_column(json_type, default=list)
    event_key: Mapped[str | None] = mapped_column(String(160))
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class EpisodicMemoryModel(Base):
    __tablename__ = 'agent_episodic_memories'
    owner_id: Mapped[str | None] = mapped_column(String(64), index=True)
    id: Mapped[int] = mapped_column(id_type, primary_key=True, autoincrement=True)
    paper_title: Mapped[str] = mapped_column(Text)
    repo_url: Mapped[str | None] = mapped_column(Text)
    error_signature: Mapped[str] = mapped_column(Text)
    error_category: Mapped[str] = mapped_column(String(255), index=True)
    root_cause: Mapped[str] = mapped_column(Text)
    fix_strategy: Mapped[str] = mapped_column(Text)
    verified: Mapped[bool] = mapped_column(Boolean, default=True)
    tags: Mapped[list[str]] = mapped_column(json_type, default=list)
    embedding: Mapped[list[float] | None] = mapped_column(json_type)
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
