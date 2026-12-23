"""delivered parts: the indexes of a draft's parts delivered so far, in any order

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "cases",
        sa.Column(
            "delivered_parts",
            ARRAY(sa.BigInteger),
            nullable=False,
            server_default=sa.text("'{}'::bigint[]"),
        ),
    )
    # Existing rows recorded parts as a prefix.
    op.execute(
        "update cases set delivered_parts = array(select generate_series(0, sent_count - 1)) "
        "where sent_count > 0"
    )


def downgrade() -> None:
    op.drop_column("cases", "delivered_parts")
