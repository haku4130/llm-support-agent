import json
import logging
from collections import Counter
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from statistics import median
from typing import Any

from sqlalchemy import (
    Row,
    Select,
    Text,
    cast,
    delete,
    false,
    func,
    insert,
    literal,
    null,
    or_,
    select,
    text,
    true,
    update,
)
from sqlalchemy import case as sql_case
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.channels.base import SendResult
from support_agent.checks.post_check import Severity
from support_agent.db.models import (
    OPEN_STATUSES,
    attachments,
    cases,
    conversations,
    eval_candidates,
    excluded_chats,
    messages,
    service_state,
)
from support_agent.domain import (
    Attachment,
    CaseKind,
    CaseStatus,
    Channel,
    Direction,
    InboundMessage,
    SenderIdentity,
    StoredMessage,
)
from support_agent.weeks import week_key

log = logging.getLogger(__name__)

MANUAL_REPLY_SOURCES = ("owner_reply", "dismissed_then_replied")
# Messages looked at for an owner's reply series.
SERIES_SCAN = 20

READINESS_KEPT = 20

CLOSED_STATUSES = (
    CaseStatus.SENT,
    CaseStatus.OWNER_REPLIED,
    CaseStatus.DISMISSED,
    CaseStatus.NOT_CUSTOMER,
    CaseStatus.SUPERSEDED,
)
# Closed by the owner's hand: Всё же ответить can still bring a draft.
REOPENABLE_STATUSES = (CaseStatus.OWNER_REPLIED, CaseStatus.DISMISSED)


@dataclass(frozen=True)
class Case:
    id: int
    conversation_id: int
    channel: Channel
    thread_id: str
    sender: SenderIdentity
    kind: CaseKind
    status: CaseStatus
    due_at: datetime | None
    dirty: bool
    card_message_id: int | None
    draft: dict[str, Any] | None
    findings: list[Any] | None
    trace: dict[str, Any] | None
    sent_count: int
    delivered_parts: tuple[int, ...]
    draft_attempts: int
    sending: bool
    card_pending: bool
    status_line: str | None
    remarks: tuple[str, ...]
    parent_case_id: int | None
    sent_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class WeeklyStats:
    cases: int
    sent_as_is: int
    sent_after_remarks: int
    owner_replied: int
    dismissed: int
    blocked: int
    wrong_facts: int
    median_latency_s: float | None
    noise_messages: int
    spend_usd: Decimal
    early_starts: int
    early_premature: int


class CaseNotFoundError(LookupError):
    pass


def _case_select() -> Select[Any]:
    return select(
        cases, conversations.c.channel, conversations.c.thread_id, conversations.c.sender_json
    ).join(conversations, cases.c.conversation_id == conversations.c.id)


def _to_case(row: Row[Any]) -> Case:
    m = row._mapping
    return Case(
        id=m["id"],
        conversation_id=m["conversation_id"],
        channel=Channel(m["channel"]),
        thread_id=m["thread_id"],
        sender=SenderIdentity(**m["sender_json"]),
        kind=CaseKind(m["kind"]),
        status=CaseStatus(m["status"]),
        due_at=m["due_at"],
        dirty=m["dirty"],
        card_message_id=m["card_message_id"],
        draft=m["draft_json"],
        findings=m["findings_json"],
        trace=m["trace_json"],
        sent_count=m["sent_count"],
        delivered_parts=tuple(sorted(m["delivered_parts"])),
        draft_attempts=m["draft_attempts"],
        sending=m["sending"],
        card_pending=m["card_pending"],
        status_line=m["status_line"],
        remarks=tuple(m["remark_history_json"]),
        parent_case_id=m["parent_case_id"],
        sent_at=m["sent_at"],
        created_at=m["created_at"],
        updated_at=m["updated_at"],
    )


def _prefix(delivered: Collection[int]) -> int:
    """How many parts from the first are delivered without a gap."""
    n = 0
    while n in delivered:
        n += 1
    return n


def _has_block(findings: list[Any] | None) -> bool:
    return any(f.get("severity") == Severity.BLOCK for f in findings or [])


def _costs(rows: Sequence[Row[Any]]) -> list[Decimal]:
    costs = []
    for row in rows:
        if not row.cost_usd:
            continue
        try:
            cost = Decimal(row.cost_usd)
            if not cost.is_finite():
                raise InvalidOperation
            costs.append(cost)
        except InvalidOperation:
            log.warning("skipping unparseable cost_usd %r in the weekly stats", row.cost_usd)
    return costs


def _latencies(rows: Sequence[Row[Any]]) -> list[float]:
    values = []
    for row in rows:
        # A case the new-chat filter stopped had no draft written: its time isn't a latency.
        # A reopened case's time counts from before the owner's own reply.
        if not row.drafted or not row.latency_s or "true" in (row.gated, row.reopened):
            continue
        try:
            values.append(float(row.latency_s))
        except ValueError:
            log.warning("skipping unparseable latency_s %r in the weekly stats", row.latency_s)
    return values


def _early_starts(
    rows: Sequence[Row[Any]], inbound: dict[int, list[datetime]], silence: timedelta
) -> tuple[int, int]:
    """Early starts, and those where the customer wrote again within `silence` of the message
    that triggered the start: the pause a timer alone would have waited."""
    starts = premature = 0
    for row in rows:
        for entry in row.readiness if isinstance(row.readiness, list) else []:
            if not isinstance(entry, dict):
                log.warning("skipping a non-dict readiness entry in the weekly stats")
                continue
            if entry.get("started") is not True:
                continue
            try:
                at = datetime.fromisoformat(entry["at"])
                if at.tzinfo is None:
                    raise ValueError("naive")
            except (KeyError, TypeError, ValueError):
                log.warning("skipping a readiness entry with a bad 'at' in the weekly stats")
                continue
            starts += 1
            if any(at < t < at + silence for t in inbound.get(row.id, ())):
                premature += 1
    return starts, premature


def _later_activity() -> Any:
    """A message of either direction, noise included, after the case was sent."""
    return (
        select(messages.c.id)
        .where(
            messages.c.conversation_id == cases.c.conversation_id,
            messages.c.created_at > cases.c.sent_at,
            messages.c.case_id.is_distinct_from(cases.c.id),
        )
        .exists()
    )


def _later_case() -> Any:
    """Any newer case in the conversation, its follow-up included. Messages parked during the
    send are older than sent_at but open a newer case. Cases of one conversation are created
    under its row lock, so id order is creation order."""
    other = cases.alias("other")
    return (
        select(other.c.id)
        .where(other.c.conversation_id == cases.c.conversation_id, other.c.id > cases.c.id)
        .exists()
    )


def _aware(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value


class Repo:
    """Every public method is one short transaction. Lock order: thread advisory lock (writes
    racing exclude_chat), then the conversation row (anything that routes messages to cases),
    then case rows. Inserting a message share-locks its conversation through the FK, so a
    transaction that inserts a message and locks a case row takes the conversation lock first."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        *,
        silence: timedelta,
        followup: timedelta,
        stale_card: timedelta,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._silence = silence
        self._followup = followup
        self._stale_card = stale_card

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator[AsyncSession]:
        async with self._sessionmaker() as session, session.begin():
            yield session

    # inbound

    async def add_inbound(self, msg: InboundMessage, *, is_noise: bool = False) -> Case | None:
        _aware(msg.received_at, "received_at")
        async with self._tx() as s:
            await self._lock_thread(s, msg.thread_id)
            if await self._is_excluded(s, msg.thread_id):
                return None
            conv_id = await self._lock_conversation(s, msg)
            msg_id = await s.scalar(
                pg_insert(messages)
                .values(
                    conversation_id=conv_id,
                    external_id=msg.external_id,
                    direction=Direction.INBOUND,
                    masked_text=msg.text,
                    is_noise=is_noise,
                    subscription_ids_json=list(msg.subscription_ids),
                    created_at=msg.received_at,
                )
                .on_conflict_do_nothing(index_elements=["conversation_id", "external_id"])
                .returning(messages.c.id)
            )
            if msg_id is None:
                return None
            if msg.attachments:
                await s.execute(
                    insert(attachments),
                    [
                        {"message_id": msg_id, "media_type": a.media_type, "data": a.data}
                        for a in msg.attachments
                    ],
                )
            case_id = await self._route(s, conv_id, [msg_id], msg.received_at, is_noise=is_noise)
            return None if case_id is None else await self._get(s, case_id)

    async def _lock_conversation(self, s: AsyncSession, msg: InboundMessage) -> int:
        await s.execute(
            pg_insert(conversations)
            .values(channel=msg.channel, thread_id=msg.thread_id, sender_json=asdict(msg.sender))
            .on_conflict_do_nothing(index_elements=["channel", "thread_id"])
        )
        result = await s.execute(
            select(conversations.c.id)
            .where(
                conversations.c.channel == msg.channel,
                conversations.c.thread_id == msg.thread_id,
            )
            .with_for_update()
        )
        conv_id: int = result.scalar_one()
        return conv_id

    async def _lock_conversation_of(self, s: AsyncSession, case_id: int) -> int | None:
        result = await s.execute(
            select(conversations.c.id)
            .join(cases, cases.c.conversation_id == conversations.c.id)
            .where(cases.c.id == case_id)
            .with_for_update(of=conversations)
        )
        conv_id: int | None = result.scalar_one_or_none()
        return conv_id

    async def _route(
        self,
        s: AsyncSession,
        conv_id: int,
        msg_ids: Sequence[int],
        received_at: datetime,
        *,
        is_noise: bool,
    ) -> int | None:
        """Attaches messages to the open case or a new one. Caller holds the conversation lock."""
        open_case = (
            await s.execute(
                select(
                    cases.c.id,
                    cases.c.kind,
                    cases.c.status,
                    cases.c.due_at,
                    cases.c.sending,
                    cases.c.sent_count,
                    (cases.c.updated_at <= func.now() - self._stale_card).label("stale"),
                )
                .where(cases.c.conversation_id == conv_id, cases.c.status.in_(OPEN_STATUSES))
                .with_for_update()
            )
        ).one_or_none()
        due = received_at + self._silence
        if is_noise and (open_case is None or open_case.status != CaseStatus.COLLECTING):
            return None
        if (
            open_case is not None
            and not open_case.sending
            and open_case.sent_count == 0
            and not is_noise
            and (
                open_case.kind == CaseKind.FOLLOWUP
                or (open_case.status == CaseStatus.AWAITING_OWNER and open_case.stale)
            )
        ):
            # The customer wrote first, so the check-in is moot; or the draft sat untouched
            # so long that an edit of its card, far up the topic, would bring no notification.
            # Their message gets a new card at the bottom, and the tick folds the old one. A
            # case with parts delivered keeps the message: a part coming back must still match.
            await s.execute(
                update(cases)
                .where(cases.c.id == open_case.id)
                .values(
                    status=CaseStatus.SUPERSEDED,
                    due_at=None,
                    dirty=False,
                    status_line=None,
                    card_pending=True,
                    updated_at=func.now(),
                )
            )
            open_case = None
        if open_case is None:
            case_id: int = (
                await s.execute(
                    insert(cases)
                    .values(
                        conversation_id=conv_id,
                        kind=CaseKind.REPLY,
                        status=CaseStatus.COLLECTING,
                        due_at=due,
                    )
                    .returning(cases.c.id)
                )
            ).scalar_one()
        elif open_case.sending:
            # Left unattached; finish_send or clear_stuck_sending routes it once the send ends.
            return int(open_case.id)
        else:
            case_id = open_case.id
            values: dict[str, Any] = {"due_at": max(open_case.due_at or due, due)}
            if open_case.status == CaseStatus.DRAFTING:
                # updated_at stays: it marks when drafting began, for requeue_stale_drafting.
                values["dirty"] = True
            else:
                values["status"] = CaseStatus.COLLECTING
                values["updated_at"] = func.now()
            await s.execute(update(cases).where(cases.c.id == case_id).values(**values))
        await s.execute(update(messages).where(messages.c.id.in_(msg_ids)).values(case_id=case_id))
        return case_id

    async def _route_parked(self, s: AsyncSession, conv_id: int) -> None:
        parked = (
            await s.execute(
                select(messages.c.id, messages.c.created_at).where(
                    messages.c.conversation_id == conv_id,
                    messages.c.case_id.is_(None),
                    messages.c.direction == Direction.INBOUND,
                    messages.c.is_noise.is_(False),
                )
            )
        ).all()
        if parked:
            latest = max(row.created_at for row in parked)
            await self._route(s, conv_id, [row.id for row in parked], latest, is_noise=False)

    async def add_outbound(
        self,
        thread_id: str,
        channel: Channel,
        text: str,
        *,
        case_id: int | None,
        external_id: str | None,
        sent_at: datetime,
    ) -> bool:
        """False when the chat is unknown or `external_id` is already stored."""
        _aware(sent_at, "sent_at")
        async with self._tx() as s:
            await self._lock_thread(s, thread_id)
            conv_id = await s.scalar(
                select(conversations.c.id).where(
                    conversations.c.channel == channel, conversations.c.thread_id == thread_id
                )
            )
            if conv_id is None:
                return False
            inserted = await s.scalar(
                pg_insert(messages)
                .values(
                    conversation_id=conv_id,
                    case_id=case_id,
                    external_id=external_id,
                    direction=Direction.OUTBOUND,
                    masked_text=text,
                    created_at=sent_at,
                )
                .on_conflict_do_nothing(index_elements=["conversation_id", "external_id"])
                .returning(messages.c.id)
            )
            return inserted is not None

    async def load_batch(self, case_id: int, *, data: bool = True) -> list[StoredMessage]:
        """`data=False` leaves attachment bytes out: their media types only."""
        async with self._tx() as s:
            rows = (
                await s.execute(
                    select(messages)
                    .where(messages.c.case_id == case_id, messages.c.direction == Direction.INBOUND)
                    .order_by(messages.c.created_at, messages.c.id)
                )
            ).all()
            return await self._stored(s, rows, data=data)

    async def load_history(
        self,
        case_id: int,
        limit: int = 20,
        *,
        own_parts: bool = True,
        before: datetime | None = None,
    ) -> list[StoredMessage]:
        """`own_parts=False` drops this case's sent parts and `before` everything from that
        time on: an eval input must not hold its reference answer. Attachments come without
        their bytes: history images are never re-sent."""
        other_case = messages.c.case_id.is_distinct_from(case_id)
        # load_batch has this case's inbound; its own sent parts stay here unless dropped.
        conditions = [
            or_(other_case, messages.c.direction == Direction.OUTBOUND) if own_parts else other_case
        ]
        if before is not None:
            conditions.append(messages.c.created_at < _aware(before, "before"))
        async with self._tx() as s:
            conv_id = await s.scalar(select(cases.c.conversation_id).where(cases.c.id == case_id))
            if conv_id is None:
                return []
            rows = (
                await s.execute(
                    select(messages)
                    .where(messages.c.conversation_id == conv_id, *conditions)
                    .order_by(messages.c.created_at.desc(), messages.c.id.desc())
                    .limit(limit)
                )
            ).all()
            return await self._stored(s, list(reversed(rows)), data=False)

    async def _stored(
        self, s: AsyncSession, rows: Sequence[Row[Any]], *, data: bool
    ) -> list[StoredMessage]:
        by_message: dict[int, list[Attachment]] = {row.id: [] for row in rows}
        if by_message:
            body = attachments.c.data if data else literal(b"").label("data")
            for a in (
                await s.execute(
                    select(attachments.c.message_id, attachments.c.media_type, body)
                    .where(attachments.c.message_id.in_(by_message))
                    .order_by(attachments.c.id)
                )
            ).all():
                by_message[a.message_id].append(Attachment(a.media_type, a.data))
        return [
            StoredMessage(
                direction=Direction(row.direction),
                text=row.masked_text,
                attachments=tuple(by_message[row.id]),
                created_at=row.created_at,
                subscription_ids=tuple(row.subscription_ids_json),
            )
            for row in rows
        ]

    # case lifecycle

    async def claim_due(self, now: datetime, limit: int) -> list[Case]:
        """At most `limit` due cases, the longest due first, move to DRAFTING. A claim is not
        a draft attempt: start_draft_attempt counts one."""
        _aware(now, "now")
        async with self._tx() as s:
            # Locked first, then updated: inside `IN (...)` Postgres may run a LIMIT subquery
            # more than once and claim more than `limit`.
            ids = list(
                await s.scalars(
                    select(cases.c.id)
                    .where(cases.c.status == CaseStatus.COLLECTING, cases.c.due_at <= now)
                    .order_by(cases.c.due_at, cases.c.id)
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            )
            if not ids:
                return []
            await s.execute(
                update(cases)
                .where(cases.c.id.in_(ids))
                .values(status=CaseStatus.DRAFTING, dirty=False, updated_at=now)
            )
            return await self._get_many(s, ids)

    async def record_readiness(
        self,
        case_id: int,
        *,
        inbound_seen: int,
        received_at: datetime,
        entry: dict[str, Any],
        start: bool,
    ) -> bool:
        """Appends the verdict to trace_json["readiness"] and, with `start`, makes the case due at
        `received_at`. Returns whether the case was started early."""
        _aware(received_at, "received_at")
        async with self._tx() as s:
            if await self._lock_conversation_of(s, case_id) is None:
                return False
            row = (
                await s.execute(
                    select(cases.c.due_at, cases.c.trace_json)
                    .where(
                        cases.c.id == case_id,
                        cases.c.kind == CaseKind.REPLY,
                        cases.c.status == CaseStatus.COLLECTING,
                        cases.c.sending.is_(False),
                    )
                    .with_for_update()
                )
            ).one_or_none()
            if row is None:
                return False
            seen = await s.scalar(
                select(func.count())
                .select_from(messages)
                .where(messages.c.case_id == case_id, messages.c.direction == Direction.INBOUND)
            )
            if seen != inbound_seen:
                return False
            # A later due_at is a deferral (Repo.defer): it stays.
            started = start and row.due_at is not None and row.due_at <= received_at + self._silence
            trace = dict(row.trace_json or {})
            old = trace.get("readiness")
            history = old if isinstance(old, list) else []
            trace["readiness"] = [*history, {**entry, "started": started}][-READINESS_KEPT:]
            values: dict[str, Any] = {"trace_json": trace}
            if started:
                values["due_at"] = received_at
            await s.execute(update(cases).where(cases.c.id == case_id).values(**values))
            return started

    async def requeue_stale_drafting(
        self, older_than: timedelta, now: datetime, *, max_attempts: int | None = None
    ) -> int:
        """Cases at `max_attempts` stay drafting: see give_up_drafting."""
        _aware(now, "now")
        conditions = [cases.c.status == CaseStatus.DRAFTING, cases.c.updated_at < now - older_than]
        if max_attempts is not None:
            conditions.append(cases.c.draft_attempts < max_attempts)
        async with self._tx() as s:
            result = await s.execute(
                update(cases)
                .where(*conditions)
                .values(status=CaseStatus.COLLECTING, due_at=now, updated_at=now)
                .returning(cases.c.id)
            )
            return len(result.all())

    async def give_up_drafting(self, max_attempts: int, draft: dict[str, Any]) -> list[int]:
        """Drafting cases whose last `max_attempts` drafts never stored a draft get `draft`,
        a failure, and await the owner. For startup, like requeue_stale_drafting."""
        async with self._tx() as s:
            ids = await s.scalars(
                update(cases)
                .where(
                    cases.c.status == CaseStatus.DRAFTING,
                    cases.c.draft_attempts >= max_attempts,
                )
                .values(
                    draft_json=draft,
                    findings_json=[],
                    trace_json={},
                    status=CaseStatus.AWAITING_OWNER,
                    dirty=False,
                    draft_attempts=0,
                    sent_count=0,
                    delivered_parts=[],
                    status_line=None,
                    card_pending=True,
                    updated_at=func.now(),
                )
                .returning(cases.c.id)
            )
            return sorted(ids)

    async def begin_redraft(self, case_id: int) -> Case | None:
        return await self._compare_and_set(case_id, {"status": CaseStatus.DRAFTING, "dirty": False})

    async def start_draft_attempt(self, case_id: int) -> None:
        """Counts a draft that starts work on a drafting case; see give_up_drafting."""
        async with self._tx() as s:
            # updated_at stays: it is the drafting start and the render stamp.
            await s.execute(
                update(cases)
                .where(cases.c.id == case_id, cases.c.status == CaseStatus.DRAFTING)
                .values(draft_attempts=cases.c.draft_attempts + 1)
            )

    async def begin_send(self, case_id: int) -> Case | None:
        return await self._compare_and_set(case_id, {"sending": True})

    async def begin_gated_redraft(self, case_id: int) -> Case | None:
        """begin_redraft, only while the stored draft is one the new-chat filter stopped."""
        async with self._tx() as s:
            updated = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == case_id,
                    cases.c.status == CaseStatus.AWAITING_OWNER,
                    cases.c.sending.is_(False),
                    cases.c.draft_json["gated"].as_boolean().is_(True),
                )
                .values(status=CaseStatus.DRAFTING, dirty=False, updated_at=func.now())
                .returning(cases.c.id)
            )
            return None if updated is None else await self._get(s, case_id)

    async def reopen_closed(self, case_id: int) -> Case | None:
        """Всё же ответить on a card the owner's reply or Отвечу сам closed: back to DRAFTING
        from scratch, only while no newer case of the chat exists. The trace keeps only the
        new-chat mark and says the case was reopened. The manual reply was no answer after
        all, so its eval candidate goes."""
        async with self._tx() as s:
            conv_id = await self._lock_conversation_of(s, case_id)
            if conv_id is None:
                return None
            newer = await s.scalar(
                select(cases.c.id).where(cases.c.conversation_id == conv_id, cases.c.id > case_id)
            )
            if newer is not None:
                return None
            updated = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == case_id,
                    cases.c.kind == CaseKind.REPLY,
                    cases.c.status.in_([str(v) for v in REOPENABLE_STATUSES]),
                    cases.c.sending.is_(False),
                )
                .values(
                    status=CaseStatus.DRAFTING,
                    dirty=False,
                    draft_json=null(),
                    findings_json=null(),
                    trace_json=func.jsonb_build_object(
                        "is_new_chat",
                        func.coalesce(cases.c.trace_json["is_new_chat"], literal(False, JSONB)),
                        "reopened",
                        true(),
                    ),
                    status_line=None,
                    updated_at=func.now(),
                )
                .returning(cases.c.id)
            )
            if updated is None:
                return None
            await s.execute(
                delete(eval_candidates).where(
                    eval_candidates.c.case_id == case_id,
                    eval_candidates.c.source.in_(MANUAL_REPLY_SOURCES),
                )
            )
            return await self._get(s, case_id)

    async def previous_case(self, case_id: int) -> Case | None:
        """The case of the same chat right before this one."""
        conv = select(cases.c.conversation_id).where(cases.c.id == case_id).scalar_subquery()
        return await self._first((cases.c.conversation_id == conv) & (cases.c.id < case_id))

    async def _compare_and_set(self, case_id: int, values: dict[str, Any]) -> Case | None:
        async with self._tx() as s:
            updated = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == case_id,
                    cases.c.status == CaseStatus.AWAITING_OWNER,
                    cases.c.sending.is_(False),
                )
                .values(**values, updated_at=func.now())
                .returning(cases.c.id)
            )
            return None if updated is None else await self._get(s, case_id)

    async def set_draft(
        self,
        case_id: int,
        draft: dict[str, Any],
        findings: list[Any],
        trace: dict[str, Any],
        card_message_id: int | None,
    ) -> Case:
        """A case that left DRAFTING meanwhile is returned untouched; the caller discards.
        An attached card is kept; the new state is marked for a card write."""
        async with self._tx() as s:
            await s.execute(
                update(cases)
                .where(cases.c.id == case_id, cases.c.status == CaseStatus.DRAFTING)
                .values(
                    draft_json=draft,
                    findings_json=findings,
                    trace_json=trace,
                    card_message_id=func.coalesce(card_message_id, cases.c.card_message_id),
                    card_pending=True,
                    status_line=None,
                    sent_count=0,
                    delivered_parts=[],
                    draft_attempts=0,
                    status=sql_case(
                        (cases.c.dirty, cases.c.status), else_=CaseStatus.AWAITING_OWNER.value
                    ),
                    updated_at=func.now(),
                )
            )
            return await self._require(s, case_id)

    async def requeue(self, case_id: int) -> Case | None:
        """DRAFTING back to COLLECTING; due_at stays, so the next draft waits for silence."""
        async with self._tx() as s:
            updated = await s.scalar(
                update(cases)
                .where(cases.c.id == case_id, cases.c.status == CaseStatus.DRAFTING)
                .values(status=CaseStatus.COLLECTING, dirty=False, updated_at=func.now())
                .returning(cases.c.id)
            )
            return None if updated is None else await self._get(s, case_id)

    async def defer(self, case_id: int, until: datetime) -> Case | None:
        """DRAFTING back to COLLECTING, not due before `until`; not a failed attempt."""
        _aware(until, "until")
        async with self._tx() as s:
            updated = await s.scalar(
                update(cases)
                .where(cases.c.id == case_id, cases.c.status == CaseStatus.DRAFTING)
                .values(
                    status=CaseStatus.COLLECTING,
                    dirty=False,
                    draft_attempts=0,
                    due_at=func.greatest(cases.c.due_at, until),
                    updated_at=func.now(),
                )
                .returning(cases.c.id)
            )
            return None if updated is None else await self._get(s, case_id)

    async def attach_card(self, case_id: int, message_id: int, seen: datetime) -> bool:
        """Writes the card id only if none is set. The pending flag clears only if the case
        hasn't changed since `seen`, its updated_at when the card was rendered."""
        async with self._tx() as s:
            attached = await s.scalar(
                update(cases)
                .where(cases.c.id == case_id, cases.c.card_message_id.is_(None))
                .values(card_message_id=message_id, card_pending=self._pending_after(seen))
                .returning(cases.c.id)
            )
            return attached is not None

    async def clear_card_pending(self, case_id: int, seen: datetime) -> None:
        async with self._tx() as s:
            await s.execute(
                update(cases)
                .where(cases.c.id == case_id)
                .values(card_pending=self._pending_after(seen))
            )

    @staticmethod
    def _pending_after(seen: datetime) -> Any:
        return sql_case((cases.c.updated_at == seen, false()), else_=cases.c.card_pending)

    async def set_card_pending(self, case_id: int) -> None:
        # updated_at stays: it is the drafting start and the render stamp.
        async with self._tx() as s:
            await s.execute(update(cases).where(cases.c.id == case_id).values(card_pending=True))

    async def set_status_line(self, case_id: int, line: str | None) -> None:
        async with self._tx() as s:
            await s.execute(update(cases).where(cases.c.id == case_id).values(status_line=line))

    async def pending_cards(self) -> list[int]:
        async with self._tx() as s:
            ids = await s.scalars(
                select(cases.c.id).where(cases.c.card_pending).order_by(cases.c.id)
            )
            return list(ids)

    async def clear_dirty(self, case_id: int) -> None:
        async with self._tx() as s:
            await s.execute(
                update(cases)
                .where(cases.c.id == case_id)
                .values(dirty=False, updated_at=func.now())
            )

    async def record_sent_part(
        self, case_id: int, index: int, text: str, external_id: str | None, sent_at: datetime
    ) -> Case:
        """Called after each delivered part, so a retry after a crash skips it."""
        _aware(sent_at, "sent_at")
        async with self._tx() as s:
            thread_id = await s.scalar(
                select(conversations.c.thread_id)
                .join(cases, cases.c.conversation_id == conversations.c.id)
                .where(cases.c.id == case_id)
            )
            if thread_id is None:
                raise CaseNotFoundError(case_id)
            await self._lock_thread(s, thread_id)
            # Conversation before case row, the same order as finish_send.
            conv_id = await self._lock_conversation_of(s, case_id)
            if conv_id is None:
                raise CaseNotFoundError(case_id)
            await s.execute(
                pg_insert(messages)
                .values(
                    conversation_id=conv_id,
                    case_id=case_id,
                    external_id=external_id,
                    direction=Direction.OUTBOUND,
                    masked_text=text,
                    created_at=sent_at,
                )
                .on_conflict_do_nothing(index_elements=["conversation_id", "external_id"])
            )
            delivered = set(
                await s.scalar(
                    select(cases.c.delivered_parts).where(cases.c.id == case_id).with_for_update()
                )
                or ()
            )
            delivered.add(index)
            await s.execute(
                update(cases)
                .where(cases.c.id == case_id)
                .values(delivered_parts=sorted(delivered), sent_count=_prefix(delivered))
            )
            return await self._require(s, case_id)

    async def finish_send(
        self,
        case_id: int,
        result: SendResult,
        now: datetime,
        *,
        delivered: Collection[int] | None = None,
    ) -> Case:
        """`delivered` names the parts this send delivered; by default the first
        `result.sent`. A full result marks every part delivered."""
        _aware(now, "now")
        async with self._tx() as s:
            conv_id = await self._lock_conversation_of(s, case_id)
            if conv_id is None:
                raise CaseNotFoundError(case_id)
            row = (
                await s.execute(
                    select(cases.c.status, cases.c.kind, cases.c.delivered_parts)
                    .where(cases.c.id == case_id)
                    .with_for_update()
                )
            ).one()
            full = result.error is None and result.sent == result.total
            parts = set(row.delivered_parts or ())
            if full:
                parts |= set(range(result.total))
            parts |= set(range(result.sent) if delivered is None else delivered)
            values: dict[str, Any] = {
                "sending": False,
                "delivered_parts": sorted(parts),
                "sent_count": _prefix(parts),
            }
            if full and row.status == CaseStatus.AWAITING_OWNER:
                values["status"] = CaseStatus.SENT
                values["sent_at"] = now
                values["due_at"] = now + self._followup if row.kind == CaseKind.REPLY else None
            await s.execute(
                update(cases).where(cases.c.id == case_id).values(**values, updated_at=now)
            )
            await self._route_parked(s, conv_id)
            return await self._require(s, case_id)

    async def clear_stuck_sending(self) -> list[Case]:
        """For startup only: a send in flight in another process would lose its flag."""
        async with self._tx() as s:
            stuck = (
                await s.execute(select(cases.c.id, cases.c.conversation_id).where(cases.c.sending))
            ).all()
            if not stuck:
                return []
            conv_ids = sorted({row.conversation_id for row in stuck})
            await s.execute(
                select(conversations.c.id)
                .where(conversations.c.id.in_(conv_ids))
                .order_by(conversations.c.id)
                .with_for_update()
            )
            ids = [row.id for row in stuck]
            await s.execute(
                update(cases)
                .where(cases.c.id.in_(ids))
                .values(sending=False, updated_at=func.now())
            )
            for conv_id in conv_ids:
                await self._route_parked(s, conv_id)
            return await self._get_many(s, ids)

    async def close(
        self, case_id: int, status: CaseStatus, *, only_from: Collection[CaseStatus]
    ) -> Case | None:
        """None if the case is no longer in one of `only_from` or a send is in flight."""
        if status not in CLOSED_STATUSES:
            raise ValueError(f"{status} is not a closed status")
        async with self._tx() as s:
            closed = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == case_id,
                    cases.c.status.in_([str(v) for v in only_from]),
                    cases.c.sending.is_(False),
                )
                .values(status=status, updated_at=func.now())
                .returning(cases.c.id)
            )
            return None if closed is None else await self._get(s, case_id)

    async def close_not_customer(self, case_id: int) -> Case | None:
        """The case, and the open case of its conversation, become NOT_CUSTOMER. None if the
        case is gone or already one, or any case of the conversation is drafting or sending."""
        async with self._tx() as s:
            conv_id = await self._lock_conversation_of(s, case_id)
            if conv_id is None:
                return None
            rows = (
                await s.execute(
                    select(cases.c.id, cases.c.status, cases.c.sending)
                    .where(cases.c.conversation_id == conv_id)
                    .order_by(cases.c.id)
                    .with_for_update()
                )
            ).all()
            if any(r.status == CaseStatus.DRAFTING or r.sending for r in rows):
                return None
            if any(r.id == case_id and r.status == CaseStatus.NOT_CUSTOMER for r in rows):
                return None
            ids = [case_id, *(r.id for r in rows if r.status in OPEN_STATUSES)]
            await s.execute(
                update(cases)
                .where(cases.c.id.in_(ids))
                .values(status=CaseStatus.NOT_CUSTOMER, updated_at=func.now())
            )
            return await self._get(s, case_id)

    async def mark_replied_after_dismiss(
        self,
        thread_id: str,
        channel: Channel,
        reply_at: datetime,
        within: timedelta = timedelta(hours=24),
    ) -> Case | None:
        """The thread's latest case, if DISMISSED within `within` before `reply_at` with no
        outbound between, becomes OWNER_REPLIED. The reply itself, at `reply_at`, may be
        stored already."""
        _aware(reply_at, "reply_at")
        latest = cases.alias("latest")
        latest_id = (
            select(latest.c.id)
            .join(conversations, latest.c.conversation_id == conversations.c.id)
            .where(conversations.c.channel == channel, conversations.c.thread_id == thread_id)
            .order_by(latest.c.id.desc())
            .limit(1)
            .scalar_subquery()
        )
        outbound_since = (
            select(messages.c.id)
            .where(
                messages.c.conversation_id == cases.c.conversation_id,
                messages.c.direction == Direction.OUTBOUND,
                messages.c.created_at > cases.c.updated_at,
                messages.c.created_at < reply_at,
            )
            .exists()
        )
        async with self._tx() as s:
            updated = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == latest_id,
                    cases.c.status == CaseStatus.DISMISSED,
                    cases.c.updated_at >= reply_at - within,
                    ~outbound_since,
                )
                .values(status=CaseStatus.OWNER_REPLIED, updated_at=func.now())
                .returning(cases.c.id)
            )
            return None if updated is None else await self._get(s, updated)

    async def set_kb_accepted(self, case_id: int, suggestion: dict[str, Any], sha: str) -> bool:
        """Marks the draft's KB suggestion accepted, only if the draft still holds it."""
        async with self._tx() as s:
            marked = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == case_id,
                    cases.c.draft_json["kb_suggestion"] == literal(suggestion, JSONB),
                )
                .values(
                    draft_json=cases.c.draft_json.op("||")(
                        func.jsonb_build_object("kb_accepted", cast(sha, Text))
                    )
                )
                .returning(cases.c.id)
            )
            return marked is not None

    async def add_remark(self, case_id: int, text: str) -> Case:
        async with self._tx() as s:
            await s.execute(
                update(cases)
                .where(cases.c.id == case_id)
                .values(
                    remark_history_json=cases.c.remark_history_json.op("||")(
                        func.jsonb_build_array(cast(text, Text))
                    ),
                    updated_at=func.now(),
                )
            )
            return await self._require(s, case_id)

    async def queue_remark(self, case_id: int, text: str) -> Case | None:
        """A remark on a case not yet awaiting the owner, for its next draft; a running draft
        is marked dirty, so it drafts again with it. None if the case is in neither state."""
        drafting = cases.c.status == CaseStatus.DRAFTING
        async with self._tx() as s:
            queued = await s.scalar(
                update(cases)
                .where(
                    cases.c.id == case_id,
                    cases.c.status.in_([CaseStatus.COLLECTING, CaseStatus.DRAFTING]),
                )
                .values(
                    remark_history_json=cases.c.remark_history_json.op("||")(
                        func.jsonb_build_array(cast(text, Text))
                    ),
                    dirty=sql_case((drafting, true()), else_=cases.c.dirty),
                    # updated_at of a drafting case marks when drafting began.
                    updated_at=sql_case((drafting, cases.c.updated_at), else_=func.now()),
                )
                .returning(cases.c.id)
            )
            return None if queued is None else await self._get(s, case_id)

    # lookup

    async def get(self, case_id: int) -> Case | None:
        async with self._tx() as s:
            return await self._get(s, case_id)

    async def case_by_card_message(self, message_id: int) -> Case | None:
        return await self._first(cases.c.card_message_id == message_id)

    async def is_first_case(self, case_id: int) -> bool:
        other = cases.alias("other")
        earlier = (
            select(other.c.id)
            .where(other.c.conversation_id == cases.c.conversation_id, other.c.id < cases.c.id)
            .exists()
        )
        async with self._tx() as s:
            found = await s.scalar(select(cases.c.id).where(cases.c.id == case_id, ~earlier))
            return found is not None

    async def cases_of_thread(self, thread_id: str) -> list[Case]:
        async with self._tx() as s:
            rows = await s.execute(
                _case_select().where(conversations.c.thread_id == thread_id).order_by(cases.c.id)
            )
            return [_to_case(row) for row in rows]

    async def latest_case(self, thread_id: str) -> Case | None:
        return await self._first(conversations.c.thread_id == thread_id)

    async def _first(self, condition: Any) -> Case | None:
        async with self._tx() as s:
            row = (
                await s.execute(
                    _case_select().where(condition).order_by(cases.c.id.desc()).limit(1)
                )
            ).one_or_none()
            return None if row is None else _to_case(row)

    async def _get(self, s: AsyncSession, case_id: int) -> Case | None:
        row = (await s.execute(_case_select().where(cases.c.id == case_id))).one_or_none()
        return None if row is None else _to_case(row)

    async def _require(self, s: AsyncSession, case_id: int) -> Case:
        case = await self._get(s, case_id)
        if case is None:
            raise CaseNotFoundError(case_id)
        return case

    async def _get_many(self, s: AsyncSession, ids: Sequence[int]) -> list[Case]:
        if not ids:
            return []
        rows = await s.execute(_case_select().where(cases.c.id.in_(ids)).order_by(cases.c.id))
        return [_to_case(row) for row in rows]

    # follow-ups

    async def due_followups(self, now: datetime) -> list[Case]:
        _aware(now, "now")
        async with self._tx() as s:
            rows = await s.execute(
                _case_select()
                .where(
                    cases.c.kind == CaseKind.REPLY,
                    cases.c.status == CaseStatus.SENT,
                    cases.c.due_at <= now,
                    ~_later_activity(),
                    ~_later_case(),
                )
                .order_by(cases.c.id)
            )
            return [_to_case(row) for row in rows]

    async def create_followup(self, parent_case_id: int, now: datetime) -> Case | None:
        _aware(now, "now")
        async with self._tx() as s:
            conv_id = await self._lock_conversation_of(s, parent_case_id)
            if conv_id is None:
                return None
            eligible = await s.scalar(
                select(cases.c.id).where(
                    cases.c.id == parent_case_id,
                    cases.c.kind == CaseKind.REPLY,
                    cases.c.status == CaseStatus.SENT,
                    ~_later_activity(),
                    ~_later_case(),
                )
            )
            open_case = await s.scalar(
                select(cases.c.id).where(
                    cases.c.conversation_id == conv_id, cases.c.status.in_(OPEN_STATUSES)
                )
            )
            if eligible is None or open_case is not None:
                return None
            case_id: int = (
                await s.execute(
                    insert(cases)
                    .values(
                        conversation_id=conv_id,
                        kind=CaseKind.FOLLOWUP,
                        status=CaseStatus.DRAFTING,
                        due_at=null(),
                        parent_case_id=parent_case_id,
                        created_at=now,
                        updated_at=now,
                    )
                    .returning(cases.c.id)
                )
            ).scalar_one()
            return await self._get(s, case_id)

    # exclusion and evals

    async def exclude_chat(self, thread_id: str) -> None:
        async with self._tx() as s:
            await self._lock_thread(s, thread_id)
            await s.execute(
                pg_insert(excluded_chats).values(thread_id=thread_id).on_conflict_do_nothing()
            )
            await s.execute(conversations.delete().where(conversations.c.thread_id == thread_id))

    async def excluded_thread_ids(self) -> frozenset[str]:
        async with self._tx() as s:
            return frozenset((await s.execute(select(excluded_chats.c.thread_id))).scalars())

    async def _lock_thread(self, s: AsyncSession, thread_id: str) -> None:
        """Orders writes to a thread against exclude_chat, which deletes its conversation row."""
        key = func.hashtextextended(cast(thread_id, Text), 0)
        await s.execute(select(func.pg_advisory_xact_lock(key)))

    async def _is_excluded(self, s: AsyncSession, thread_id: str) -> bool:
        found = await s.scalar(
            select(excluded_chats.c.thread_id).where(excluded_chats.c.thread_id == thread_id)
        )
        return found is not None

    async def add_eval_candidate(
        self, case_id: int, input_json: dict[str, Any], reference_text: str, source: str
    ) -> None:
        async with self._tx() as s:
            await s.execute(
                insert(eval_candidates).values(
                    case_id=case_id,
                    input_json=input_json,
                    reference_text=reference_text,
                    source=source,
                )
            )

    async def extend_reply_series(
        self, thread_id: str, channel: Channel, sent_at: datetime, within: timedelta
    ) -> bool:
        """Appends the owner's reply at `sent_at`, already stored, to the reference of the
        thread's latest manual-reply candidate when it continues that reply: the messages
        right before it are the owner's, each within `within` of the next, no inbound or
        sent part between, and the candidate's reference is their text."""
        _aware(sent_at, "sent_at")
        async with self._tx() as s:
            await self._lock_thread(s, thread_id)
            conv_id = await s.scalar(
                select(conversations.c.id).where(
                    conversations.c.channel == channel, conversations.c.thread_id == thread_id
                )
            )
            if conv_id is None:
                return False
            rows = (
                await s.execute(
                    select(
                        messages.c.direction,
                        messages.c.case_id,
                        messages.c.masked_text,
                        messages.c.created_at,
                    )
                    .where(messages.c.conversation_id == conv_id, messages.c.created_at <= sent_at)
                    .order_by(messages.c.created_at.desc(), messages.c.id.desc())
                    .limit(SERIES_SCAN)
                )
            ).all()
            series: list[Any] = []
            for row in rows:
                owners = row.direction == Direction.OUTBOUND and row.case_id is None
                if not owners or (series and series[-1].created_at - row.created_at > within):
                    break
                series.append(row)
            if len(series) < 2:
                return False
            texts = [row.masked_text for row in reversed(series)]
            latest_case = (
                select(cases.c.id)
                .where(cases.c.conversation_id == conv_id)
                .order_by(cases.c.id.desc())
                .limit(1)
                .scalar_subquery()
            )
            candidate = (
                await s.execute(
                    select(eval_candidates.c.id, eval_candidates.c.reference_text)
                    .where(
                        eval_candidates.c.case_id == latest_case,
                        eval_candidates.c.source.in_(MANUAL_REPLY_SOURCES),
                    )
                    .order_by(eval_candidates.c.id.desc())
                    .limit(1)
                    .with_for_update()
                )
            ).one_or_none()
            if candidate is None:
                return False
            earlier = ["\n".join(texts[i:-1]) for i in range(len(texts) - 1)]
            if candidate.reference_text not in earlier:
                return False
            await s.execute(
                update(eval_candidates)
                .where(eval_candidates.c.id == candidate.id)
                .values(reference_text=f"{candidate.reference_text}\n{texts[-1]}")
            )
            return True

    async def count_eval_candidates(self) -> int:
        async with self._tx() as s:
            return int(await s.scalar(select(func.count()).select_from(eval_candidates)) or 0)

    async def eval_candidates(self) -> list[dict[str, Any]]:
        async with self._tx() as s:
            rows = await s.execute(
                select(
                    eval_candidates.c.case_id,
                    eval_candidates.c.input_json,
                    eval_candidates.c.reference_text,
                    eval_candidates.c.source,
                    eval_candidates.c.created_at,
                ).order_by(eval_candidates.c.id)
            )
            return [dict(row._mapping) for row in rows]

    async def count_messages(self, thread_id: str) -> int:
        async with self._tx() as s:
            count = await s.scalar(
                select(func.count())
                .select_from(messages)
                .join(conversations, messages.c.conversation_id == conversations.c.id)
                .where(conversations.c.thread_id == thread_id)
            )
            return int(count or 0)

    # service state: counters and once-only markers

    async def get_state(self, key: str) -> Any | None:
        async with self._tx() as s:
            return await s.scalar(select(service_state.c.value).where(service_state.c.key == key))

    async def set_state(self, key: str, value: Any) -> None:
        async with self._tx() as s:
            await s.execute(
                pg_insert(service_state)
                .values(key=key, value=literal(value, JSONB))
                .on_conflict_do_update(
                    index_elements=["key"],
                    set_={"value": literal(value, JSONB), "updated_at": func.now()},
                )
            )

    async def claim_state(
        self, key: str, value: dict[str, Any], *, now: datetime, sending_ttl: timedelta
    ) -> bool:
        """True for the one caller that creates the key, or takes over a stale claim: one
        left `sending` longer than `sending_ttl`, or a `failed` one past its `retry_after`."""
        _aware(now, "now")
        async with self._tx() as s:
            claimed = await s.scalar(
                text(
                    "INSERT INTO service_state (key, value) VALUES (:key, CAST(:value AS jsonb)) "
                    "ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = now() "
                    "WHERE (service_state.value ->> 'state' = 'sending' "
                    "AND CAST(service_state.value ->> 'at' AS timestamptz) "
                    "< CAST(:stale AS timestamptz)) "
                    "OR (service_state.value ->> 'state' = 'failed' "
                    "AND CAST(service_state.value ->> 'retry_after' AS timestamptz) "
                    "<= CAST(:now AS timestamptz)) "
                    "RETURNING key"
                ),
                {
                    "key": key,
                    "value": json.dumps(value),
                    "stale": now - sending_ttl,
                    "now": now,
                },
            )
            return claimed is not None

    async def delete_state(self, key: str) -> None:
        async with self._tx() as s:
            await s.execute(delete(service_state).where(service_state.c.key == key))

    async def add_to_list(self, key: str, item: str) -> None:
        """Adds `item` to the JSON list at `key`, once."""
        async with self._tx() as s:
            await s.execute(
                text(
                    "INSERT INTO service_state (key, value) "
                    "VALUES (:key, jsonb_build_array(CAST(:item AS text))) "
                    "ON CONFLICT (key) DO UPDATE SET value = CASE "
                    "WHEN service_state.value @> jsonb_build_array(CAST(:item AS text)) "
                    "THEN service_state.value "
                    "ELSE service_state.value || jsonb_build_array(CAST(:item AS text)) END, "
                    "updated_at = now()"
                ),
                {"key": key, "item": item},
            )

    async def remove_from_list(self, key: str, item: str) -> None:
        await self._remove_from_state(key, item)

    async def set_field(self, key: str, field: str, value: int) -> None:
        """Sets `field` of the JSON object at `key`."""
        async with self._tx() as s:
            await s.execute(
                text(
                    "INSERT INTO service_state (key, value) VALUES "
                    "(:key, jsonb_build_object(CAST(:field AS text), CAST(:value AS bigint))) "
                    "ON CONFLICT (key) DO UPDATE SET value = service_state.value "
                    "|| jsonb_build_object(CAST(:field AS text), CAST(:value AS bigint)), "
                    "updated_at = now()"
                ),
                {"key": key, "field": field, "value": value},
            )

    async def remove_field(self, key: str, field: str) -> None:
        await self._remove_from_state(key, field)

    async def _remove_from_state(self, key: str, item: str) -> None:
        # jsonb minus text drops that string from a list, or that key from an object.
        async with self._tx() as s:
            await s.execute(
                text(
                    "UPDATE service_state SET value = value - CAST(:item AS text), "
                    "updated_at = now() WHERE key = :key"
                ),
                {"key": key, "item": item},
            )

    async def bump_counter(self, key: str, amount: Decimal | int = 1) -> None:
        async with self._tx() as s:
            await s.execute(
                text(
                    "INSERT INTO service_state (key, value) "
                    "VALUES (:key, to_jsonb(CAST(:amount AS numeric))) "
                    "ON CONFLICT (key) DO UPDATE SET "
                    "value = to_jsonb((service_state.value #>> '{}')::numeric "
                    "+ CAST(:amount AS numeric)), updated_at = now()"
                ),
                {"key": key, "amount": Decimal(amount)},
            )

    async def get_counter(self, key: str) -> Decimal:
        async with self._tx() as s:
            value = await s.scalar(
                select(cast(service_state.c.value, Text)).where(service_state.c.key == key)
            )
            return Decimal(0) if value is None else Decimal(value)

    # weekly summary

    async def weekly_stats(self, since: datetime, until: datetime) -> WeeklyStats:
        """Cases by created_at in [since, until). Remarks carry no time of their own, so a
        remark and the spend count in the week of its case."""
        _aware(since, "since")
        _aware(until, "until")
        async with self._tx() as s:
            rows = (
                await s.execute(
                    select(
                        cases.c.id,
                        cases.c.status,
                        cases.c.remark_history_json,
                        cases.c.findings_json,
                        cases.c.draft_json.is_not(None).label("drafted"),
                        cases.c.trace_json["latency_s"].astext.label("latency_s"),
                        cases.c.trace_json["cost_usd"].astext.label("cost_usd"),
                        cases.c.draft_json["gated"].astext.label("gated"),
                        cases.c.trace_json["reopened"].astext.label("reopened"),
                        cases.c.trace_json["readiness"].label("readiness"),
                    ).where(
                        cases.c.created_at >= since,
                        cases.c.created_at < until,
                        cases.c.kind.in_([CaseKind.REPLY, CaseKind.FOLLOWUP]),
                        cases.c.status.not_in([CaseStatus.NOT_CUSTOMER, CaseStatus.SUPERSEDED]),
                    )
                )
            ).all()
            inbound: dict[int, list[datetime]] = {}
            readiness_ids = [r.id for r in rows if isinstance(r.readiness, list) and r.readiness]
            if readiness_ids:
                for case_id, created_at in await s.execute(
                    select(messages.c.case_id, messages.c.created_at).where(
                        messages.c.case_id.in_(readiness_ids),
                        messages.c.direction == Direction.INBOUND,
                        messages.c.is_noise.is_(False),
                    )
                ):
                    inbound.setdefault(case_id, []).append(created_at)
            noise = await s.scalar(
                select(func.count())
                .select_from(messages)
                .where(
                    messages.c.is_noise,
                    messages.c.direction == Direction.INBOUND,
                    messages.c.created_at >= since,
                    messages.c.created_at < until,
                )
            )
        week = week_key(since)
        not_customer = int(await self.get_counter(f"not_customer:{week}"))
        eval_spend = await self.get_counter(f"eval_spend:{week}")
        readiness_spend = await self.get_counter(f"readiness_spend:{week}")
        by_status = Counter(row.status for row in rows)
        sent = [row for row in rows if row.status == CaseStatus.SENT]
        remarks = [r for row in rows for r in row.remark_history_json]
        latencies = _latencies(rows)
        early_starts, early_premature = _early_starts(rows, inbound, self._silence)
        return WeeklyStats(
            cases=len(rows),
            sent_as_is=sum(1 for row in sent if not row.remark_history_json),
            sent_after_remarks=sum(1 for row in sent if row.remark_history_json),
            owner_replied=by_status[CaseStatus.OWNER_REPLIED],
            dismissed=by_status[CaseStatus.DISMISSED] + not_customer,
            blocked=sum(1 for row in rows if _has_block(row.findings_json)),
            wrong_facts=sum(1 for r in remarks if r.strip().lower().startswith("факт:")),
            median_latency_s=median(latencies) if latencies else None,
            noise_messages=int(noise or 0),
            spend_usd=eval_spend + readiness_spend + sum(_costs(rows), Decimal(0)),
            early_starts=early_starts,
            early_premature=early_premature,
        )
