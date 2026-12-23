from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    LargeBinary,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

from support_agent.domain import CaseKind, CaseStatus, Channel, Direction

metadata = MetaData(
    naming_convention={
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    }
)

OPEN_STATUSES = (CaseStatus.COLLECTING, CaseStatus.DRAFTING, CaseStatus.AWAITING_OWNER)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(str(v)) for v in values)})"


def _tz() -> DateTime:
    return DateTime(timezone=True)


conversations = Table(
    "conversations",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("channel", Text, nullable=False),
    Column("thread_id", Text, nullable=False),
    Column("sender_json", JSONB, nullable=False),
    UniqueConstraint("channel", "thread_id"),
    CheckConstraint(_in("channel", tuple(Channel)), name="channel"),
)

cases = Table(
    "cases",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "conversation_id",
        BigInteger,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("kind", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("due_at", _tz()),
    Column("dirty", Boolean, nullable=False, server_default=false()),
    Column("card_message_id", BigInteger, index=True),
    Column("draft_json", JSONB),
    Column("findings_json", JSONB),
    Column("trace_json", JSONB),
    # The parts delivered so far, in any order; sent_count is their unbroken prefix.
    Column("sent_count", BigInteger, nullable=False, server_default=text("0")),
    Column(
        "delivered_parts",
        ARRAY(BigInteger),
        nullable=False,
        server_default=text("'{}'::bigint[]"),
    ),
    # Drafts started since the last stored one: a draft that kills the process repeats.
    Column("draft_attempts", BigInteger, nullable=False, server_default=text("0")),
    Column("sending", Boolean, nullable=False, server_default=false()),
    # The card doesn't show the stored state yet; ticks retry it.
    Column("card_pending", Boolean, nullable=False, server_default=false()),
    # The card's status line until the next draft.
    Column("status_line", Text),
    Column("remark_history_json", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("parent_case_id", BigInteger, ForeignKey("cases.id", ondelete="CASCADE")),
    Column("sent_at", _tz()),
    Column("created_at", _tz(), nullable=False, server_default=func.now()),
    Column("updated_at", _tz(), nullable=False, server_default=func.now()),
    CheckConstraint(_in("kind", tuple(CaseKind)), name="kind"),
    CheckConstraint(_in("status", tuple(CaseStatus)), name="status"),
    Index(
        "uq_cases_one_open_per_conversation",
        "conversation_id",
        unique=True,
        postgresql_where=text(_in("status", OPEN_STATUSES)),
    ),
    Index(
        "uq_cases_one_followup_per_parent",
        "parent_case_id",
        unique=True,
        postgresql_where=text(f"kind = '{CaseKind.FOLLOWUP}'"),
    ),
    Index("ix_cases_status_due_at", "status", "due_at"),
)

messages = Table(
    "messages",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "conversation_id",
        BigInteger,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("case_id", BigInteger, ForeignKey("cases.id", ondelete="CASCADE"), index=True),
    Column("external_id", Text),
    Column("direction", Text, nullable=False),
    Column("masked_text", Text, nullable=False),
    Column("is_noise", Boolean, nullable=False, server_default=false()),
    Column("subscription_ids_json", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("created_at", _tz(), nullable=False),
    UniqueConstraint("conversation_id", "external_id"),
    CheckConstraint(_in("direction", tuple(Direction)), name="direction"),
    Index("ix_messages_conversation_id_created_at", "conversation_id", "created_at"),
)

attachments = Table(
    "attachments",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "message_id",
        BigInteger,
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("media_type", Text, nullable=False),
    Column("data", LargeBinary, nullable=False),
)

excluded_chats = Table(
    "excluded_chats",
    metadata,
    Column("thread_id", Text, primary_key=True),
)

eval_candidates = Table(
    "eval_candidates",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column(
        "case_id",
        BigInteger,
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("input_json", JSONB, nullable=False),
    Column("reference_text", Text, nullable=False),
    Column("source", Text, nullable=False),
    Column("created_at", _tz(), nullable=False, server_default=func.now()),
)

service_state = Table(
    "service_state",
    metadata,
    Column("key", Text, primary_key=True),
    Column("value", JSONB, nullable=False),
    Column("updated_at", _tz(), nullable=False, server_default=func.now()),
)
