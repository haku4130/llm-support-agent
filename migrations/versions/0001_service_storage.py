"""service storage for cases and messages

Revision ID: 0001
Revises:
Create Date: 2026-11-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TZ = sa.DateTime(timezone=True)
EMPTY_LIST = sa.text("'[]'::jsonb")
OPEN = "status IN ('collecting', 'drafting', 'awaiting_owner')"


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("channel", sa.Text, nullable=False),
        sa.Column("thread_id", sa.Text, nullable=False),
        sa.Column("sender_json", JSONB, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_conversations"),
        sa.UniqueConstraint("channel", "thread_id", name="uq_conversations_channel"),
        sa.CheckConstraint("channel IN ('telegram_dm')", name="ck_conversations_channel"),
    )
    op.create_table(
        "cases",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("conversation_id", sa.BigInteger, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("due_at", TZ),
        sa.Column("dirty", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("card_message_id", sa.BigInteger),
        sa.Column("draft_json", JSONB),
        sa.Column("findings_json", JSONB),
        sa.Column("trace_json", JSONB),
        sa.Column("sent_count", sa.BigInteger, nullable=False, server_default=sa.text("0")),
        sa.Column("sending", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("card_pending", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("status_line", sa.Text),
        sa.Column("remark_history_json", JSONB, nullable=False, server_default=EMPTY_LIST),
        sa.Column("parent_case_id", sa.BigInteger),
        sa.Column("sent_at", TZ),
        sa.Column("created_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id", name="pk_cases"),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_cases_conversation_id_conversations",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_case_id"],
            ["cases.id"],
            name="fk_cases_parent_case_id_cases",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("kind IN ('reply', 'followup')", name="ck_cases_kind"),
        sa.CheckConstraint(
            "status IN ('collecting', 'drafting', 'awaiting_owner', 'sent', 'owner_replied',"
            " 'dismissed', 'not_customer')",
            name="ck_cases_status",
        ),
    )
    op.create_index("ix_cases_conversation_id", "cases", ["conversation_id"])
    op.create_index("ix_cases_card_message_id", "cases", ["card_message_id"])
    op.create_index("ix_cases_status_due_at", "cases", ["status", "due_at"])
    op.create_index(
        "uq_cases_one_open_per_conversation",
        "cases",
        ["conversation_id"],
        unique=True,
        postgresql_where=sa.text(OPEN),
    )
    op.create_index(
        "uq_cases_one_followup_per_parent",
        "cases",
        ["parent_case_id"],
        unique=True,
        postgresql_where=sa.text("kind = 'followup'"),
    )

    op.create_table(
        "messages",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("conversation_id", sa.BigInteger, nullable=False),
        sa.Column("case_id", sa.BigInteger),
        sa.Column("external_id", sa.Text),
        sa.Column("direction", sa.Text, nullable=False),
        sa.Column("masked_text", sa.Text, nullable=False),
        sa.Column("is_noise", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("subscription_ids_json", JSONB, nullable=False, server_default=EMPTY_LIST),
        sa.Column("created_at", TZ, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_messages"),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_messages_conversation_id_conversations",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["case_id"], ["cases.id"], name="fk_messages_case_id_cases", ondelete="CASCADE"
        ),
        sa.UniqueConstraint("conversation_id", "external_id", name="uq_messages_conversation_id"),
        sa.CheckConstraint("direction IN ('inbound', 'outbound')", name="ck_messages_direction"),
    )
    op.create_index("ix_messages_case_id", "messages", ["case_id"])
    op.create_index(
        "ix_messages_conversation_id_created_at", "messages", ["conversation_id", "created_at"]
    )

    op.create_table(
        "attachments",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("message_id", sa.BigInteger, nullable=False),
        sa.Column("media_type", sa.Text, nullable=False),
        sa.Column("data", sa.LargeBinary, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_attachments"),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["messages.id"],
            name="fk_attachments_message_id_messages",
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_attachments_message_id", "attachments", ["message_id"])

    op.create_table(
        "excluded_chats",
        sa.Column("thread_id", sa.Text, nullable=False),
        sa.PrimaryKeyConstraint("thread_id", name="pk_excluded_chats"),
    )

    op.create_table(
        "eval_candidates",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("case_id", sa.BigInteger, nullable=False),
        sa.Column("input_json", JSONB, nullable=False),
        sa.Column("reference_text", sa.Text, nullable=False),
        sa.Column("source", sa.Text, nullable=False),
        sa.Column("created_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id", name="pk_eval_candidates"),
        sa.ForeignKeyConstraint(
            ["case_id"],
            ["cases.id"],
            name="fk_eval_candidates_case_id_cases",
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_eval_candidates_case_id", "eval_candidates", ["case_id"])


def downgrade() -> None:
    op.drop_table("eval_candidates")
    op.drop_table("excluded_chats")
    op.drop_table("attachments")
    op.drop_table("messages")
    op.drop_table("cases")
    op.drop_table("conversations")
