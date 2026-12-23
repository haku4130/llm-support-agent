"""superseded: a follow-up closed because the customer wrote into it

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-11
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The name 0001 got: the naming convention prefixed its own name once more.
NAME = "ck_cases_ck_cases_status"
BEFORE = (
    "'collecting', 'drafting', 'awaiting_owner', 'sent', 'owner_replied', 'dismissed',"
    " 'not_customer'"
)


def upgrade() -> None:
    op.drop_constraint(op.f(NAME), "cases", type_="check")
    op.create_check_constraint(op.f(NAME), "cases", f"status IN ({BEFORE}, 'superseded')")


def downgrade() -> None:
    op.execute("update cases set status = 'dismissed' where status = 'superseded'")
    op.drop_constraint(op.f(NAME), "cases", type_="check")
    op.create_check_constraint(op.f(NAME), "cases", f"status IN ({BEFORE})")
