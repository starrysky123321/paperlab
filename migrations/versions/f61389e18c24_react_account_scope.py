"""Scope ReAct traces and repair episodes to accounts, leaving legacy rows unassigned."""
import sqlalchemy as sa
from alembic import op

revision = "f61389e18c24"
down_revision = "c153c962e93a"
branch_labels = None
depends_on = None

TABLES = ("agent_react_traces", "agent_episodic_memories")


def upgrade() -> None:
    for table in TABLES:
        op.add_column(table, sa.Column("owner_id", sa.String(64), nullable=True))
        op.create_index(f"ix_{table}_owner_id", table, ["owner_id"])


def downgrade() -> None:
    for table in reversed(TABLES):
        op.drop_index(f"ix_{table}_owner_id", table_name=table)
        op.drop_column(table, "owner_id")
