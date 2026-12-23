import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta

import asyncpg
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, update
from sqlalchemy.engine import URL

from support_agent.channels.base import SendResult
from support_agent.db.models import cases, metadata
from support_agent.db.repo import Case, Repo
from support_agent.db.session import make_engine
from support_agent.domain import (
    Attachment,
    CaseKind,
    CaseStatus,
    Channel,
    Direction,
    InboundMessage,
    SenderIdentity,
)
from tests.db.conftest import DRAFT, FOLLOWUP, STALE_CARD, THREAD, MakeMsg, age_case

# basics


async def test_duplicate_external_id_is_ignored(repo: Repo, msg: InboundMessage) -> None:
    assert await repo.add_inbound(msg) is not None
    assert await repo.add_inbound(msg) is None
    assert await repo.count_messages(msg.thread_id) == 1


async def test_burst_extends_due_at_on_one_case(
    repo: Repo, msg: InboundMessage, later_msg: InboundMessage
) -> None:
    first = await repo.add_inbound(msg)
    second = await repo.add_inbound(later_msg)
    assert first is not None and second is not None
    assert second.id == first.id
    assert first.due_at is not None and second.due_at is not None
    assert second.due_at > first.due_at


async def test_message_during_drafting_marks_dirty(
    repo: Repo, msg: InboundMessage, later_msg: InboundMessage, now: datetime
) -> None:
    case = await repo.add_inbound(msg)
    assert case is not None
    await repo.claim_due(now + timedelta(seconds=61), 10)
    again = await repo.add_inbound(later_msg)
    assert again is not None and again.id == case.id
    stored = await repo.get(case.id)
    assert stored is not None
    assert stored.dirty is True
    assert stored.status is CaseStatus.DRAFTING


async def test_claim_due_is_exclusive(
    repo: Repo, repo2: Repo, msg: InboundMessage, now: datetime
) -> None:
    await repo.add_inbound(msg)
    a, b = await asyncio.gather(
        repo.claim_due(now + timedelta(seconds=61), 10),
        repo2.claim_due(now + timedelta(seconds=61), 10),
    )
    assert len(a) + len(b) == 1


async def test_begin_send_only_once(repo: Repo, awaiting_case: Case) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    assert await repo.begin_send(awaiting_case.id) is None


async def test_message_after_sent_opens_new_case(
    repo: Repo, sent_case: Case, later_msg: InboundMessage
) -> None:
    case = await repo.add_inbound(later_msg)
    assert case is not None and case.id != sent_case.id


async def test_exclude_chat_removes_everything(repo: Repo, msg: InboundMessage) -> None:
    await repo.add_inbound(msg)
    await repo.exclude_chat(msg.thread_id)
    assert await repo.count_messages(msg.thread_id) == 0


# schema


async def test_migration_matches_models(db_url: URL) -> None:
    def diff(conn: Connection) -> list[object]:
        context = MigrationContext.configure(conn, opts={"compare_server_default": True})
        return list(compare_metadata(context, metadata))

    engine = make_engine(db_url)
    async with engine.connect() as conn:
        assert await conn.run_sync(diff) == []
    await engine.dispose()


# add_inbound


async def test_first_message_opens_collecting_reply_case(
    repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    shot = Attachment("image/png", b"\x89PNG")
    case = await repo.add_inbound(make_msg("1", attachments=(shot,), subscription_ids=("abc",)))
    assert case is not None
    assert case.status is CaseStatus.COLLECTING
    assert case.kind is CaseKind.REPLY
    assert case.channel is Channel.TELEGRAM_DM
    assert case.thread_id == THREAD
    assert case.sender == SenderIdentity(telegram_id=1001, email=None, verified=True)
    assert case.due_at == now + timedelta(seconds=60)
    assert case.remarks == () and case.sent_count == 0 and case.sending is False
    (stored,) = await repo.load_batch(case.id)
    assert stored.direction is Direction.INBOUND
    assert stored.text == "не работает"
    assert stored.attachments == (shot,)
    assert stored.subscription_ids == ("abc",)
    assert stored.created_at == now


async def test_history_and_a_light_batch_carry_no_attachment_data(
    repo: Repo, make_msg: MakeMsg
) -> None:
    shot = Attachment("image/png", b"\x89PNG")
    first = await repo.add_inbound(make_msg("1", attachments=(shot,)))
    assert first is not None
    await repo.close(first.id, CaseStatus.DISMISSED, only_from=[CaseStatus.COLLECTING])
    second = await repo.add_inbound(make_msg("2", 5))
    assert second is not None and second.id != first.id
    [old] = await repo.load_history(second.id)
    assert old.attachments == (Attachment("image/png", b""),)
    [light] = await repo.load_batch(first.id, data=False)
    assert light.attachments == (Attachment("image/png", b""),)
    [full] = await repo.load_batch(first.id)
    assert full.attachments == (shot,)


async def test_due_at_never_moves_back(repo: Repo, make_msg: MakeMsg, now: datetime) -> None:
    await repo.add_inbound(make_msg("1", 30))
    case = await repo.add_inbound(make_msg("2", 0))
    assert case is not None and case.due_at == now + timedelta(seconds=90)


async def test_message_while_awaiting_owner_reopens_same_card(
    repo: Repo, awaiting_case: Case, later_msg: InboundMessage, now: datetime
) -> None:
    case = await repo.add_inbound(later_msg)
    assert case is not None and case.id == awaiting_case.id
    assert case.status is CaseStatus.COLLECTING
    assert case.card_message_id == 555
    assert case.draft == DRAFT
    assert case.due_at == now + timedelta(seconds=70)


async def test_message_to_a_stale_awaiting_case_opens_a_new_one(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    await age_case(repo, awaiting_case.id, STALE_CARD)
    case = await repo.add_inbound(make_msg("2", 10))
    assert case is not None and case.id != awaiting_case.id
    assert case.status is CaseStatus.COLLECTING
    assert case.card_message_id is None and case.draft is None
    old = await repo.get(awaiting_case.id)
    assert old is not None and old.status is CaseStatus.SUPERSEDED
    assert old.card_pending and old.due_at is None and old.draft == DRAFT


async def test_message_within_the_stale_window_stays_on_the_card(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    await age_case(repo, awaiting_case.id, STALE_CARD - timedelta(minutes=1))
    case = await repo.add_inbound(make_msg("2", 10))
    assert case is not None and case.id == awaiting_case.id


async def test_stale_case_with_parts_delivered_keeps_the_message(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.finish_send(
        awaiting_case.id, SendResult(sent=1, total=2, error="x"), awaiting_case.updated_at
    )
    await age_case(repo, awaiting_case.id, STALE_CARD)
    case = await repo.add_inbound(make_msg("2", 10))
    assert case is not None and case.id == awaiting_case.id


async def test_noise_leaves_a_stale_awaiting_case_open(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    await age_case(repo, awaiting_case.id, STALE_CARD)
    assert await repo.add_inbound(make_msg("2", 10, text="спасибо"), is_noise=True) is None
    old = await repo.get(awaiting_case.id)
    assert old is not None and old.status is CaseStatus.AWAITING_OWNER


async def test_noise_without_collecting_case_touches_nothing(
    repo: Repo, sent_case: Case, make_msg: MakeMsg
) -> None:
    assert await repo.add_inbound(make_msg("9", 300, text="спасибо"), is_noise=True) is None
    assert await repo.count_messages(THREAD) == 2
    latest = await repo.latest_case(THREAD)
    assert latest == sent_case


async def test_noise_with_no_conversation_is_stored(repo: Repo, msg: InboundMessage) -> None:
    assert await repo.add_inbound(msg, is_noise=True) is None
    assert await repo.count_messages(THREAD) == 1
    assert await repo.latest_case(THREAD) is None


async def test_noise_joins_collecting_case(
    repo: Repo, msg: InboundMessage, make_msg: MakeMsg, now: datetime
) -> None:
    case = await repo.add_inbound(msg)
    assert case is not None
    joined = await repo.add_inbound(make_msg("2", 20, text="ок"), is_noise=True)
    assert joined is not None and joined.id == case.id
    assert joined.due_at == now + timedelta(seconds=80)
    assert [m.text for m in await repo.load_batch(case.id)] == ["не работает", "ок"]


async def test_noise_during_drafting_does_not_mark_dirty(
    repo: Repo, drafting_case: Case, make_msg: MakeMsg
) -> None:
    assert await repo.add_inbound(make_msg("2", 80, text="ок"), is_noise=True) is None
    stored = await repo.get(drafting_case.id)
    assert stored is not None and stored.dirty is False


async def test_concurrent_messages_open_one_case(
    repo: Repo, repo2: Repo, make_msg: MakeMsg
) -> None:
    # Warm both pools so the racers start together; rounds after the first hit a known chat
    # with no open case, where only the conversation row lock serialises them.
    await asyncio.gather(*(r.excluded_thread_ids() for r in (repo, repo2) for _ in range(5)))
    for round_ in range(6):
        calls = [
            (repo if i % 2 else repo2).add_inbound(make_msg(f"{round_}-{i}", round_ * 100 + i))
            for i in range(10)
        ]
        ids = {c.id for c in await asyncio.gather(*calls) if c is not None}
        assert len(ids) == 1
        assert await repo.close(ids.pop(), CaseStatus.DISMISSED, only_from={CaseStatus.COLLECTING})
    assert await repo.count_messages(THREAD) == 60


async def test_concurrent_duplicates_store_one(
    repo: Repo, repo2: Repo, msg: InboundMessage
) -> None:
    results = await asyncio.gather(repo.add_inbound(msg), repo2.add_inbound(msg))
    assert sum(r is not None for r in results) == 1
    assert await repo.count_messages(THREAD) == 1


async def test_excluded_chat_is_not_recorded(repo: Repo, msg: InboundMessage) -> None:
    await repo.exclude_chat(THREAD)
    assert await repo.add_inbound(msg) is None
    assert await repo.count_messages(THREAD) == 0
    assert THREAD in await repo.excluded_thread_ids()
    assert await repo.excluded_thread_ids() == frozenset({THREAD})


# drafting


async def test_set_draft_moves_to_awaiting_owner(repo: Repo, drafting_case: Case) -> None:
    case = await repo.set_draft(drafting_case.id, DRAFT, ["link"], {"t": 1}, 555)
    assert case.status is CaseStatus.AWAITING_OWNER
    assert (case.draft, case.findings, case.trace) == (DRAFT, ["link"], {"t": 1})
    assert case.card_message_id == 555
    assert await repo.case_by_card_message(555) == case


async def test_set_draft_when_dirty_stays_drafting(
    repo: Repo, drafting_case: Case, later_msg: InboundMessage
) -> None:
    await repo.add_inbound(later_msg)
    case = await repo.set_draft(drafting_case.id, DRAFT, [], {}, 555)
    assert case.status is CaseStatus.DRAFTING and case.dirty is True
    assert case.draft == DRAFT
    await repo.clear_dirty(case.id)
    case = await repo.set_draft(drafting_case.id, DRAFT, [], {}, 555)
    assert case.status is CaseStatus.AWAITING_OWNER and case.dirty is False


async def test_set_draft_after_close_does_not_reopen(repo: Repo, drafting_case: Case) -> None:
    assert await repo.close(drafting_case.id, CaseStatus.DISMISSED, only_from={CaseStatus.DRAFTING})
    case = await repo.set_draft(drafting_case.id, DRAFT, [], {}, 555)
    assert case.status is CaseStatus.DISMISSED
    assert case.draft is None


async def test_set_draft_resets_sent_count(repo: Repo, awaiting_case: Case) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.finish_send(
        awaiting_case.id, SendResult(sent=1, total=2, error="x"), awaiting_case.updated_at
    )
    assert await repo.begin_redraft(awaiting_case.id) is not None
    case = await repo.set_draft(awaiting_case.id, DRAFT, [], {}, 555)
    assert case.sent_count == 0


async def test_draft_attempts_count_until_a_draft_is_stored(
    repo: Repo, msg: InboundMessage, now: datetime
) -> None:
    await repo.add_inbound(msg)
    [case] = await repo.claim_due(now + timedelta(seconds=61), 2)
    assert case.draft_attempts == 0
    await repo.start_draft_attempt(case.id)
    started = await repo.get(case.id)
    assert started is not None and started.draft_attempts == 1
    stored = await repo.set_draft(case.id, DRAFT, [], {}, None)
    assert stored.draft_attempts == 0
    redraft = await repo.begin_redraft(case.id)
    assert redraft is not None and redraft.draft_attempts == 0
    await repo.start_draft_attempt(case.id)
    started = await repo.get(case.id)
    assert started is not None and started.draft_attempts == 1


async def test_start_draft_attempt_counts_only_a_drafting_case(
    repo: Repo, awaiting_case: Case
) -> None:
    await repo.start_draft_attempt(awaiting_case.id)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.draft_attempts == 0


async def test_claim_due_takes_the_oldest_up_to_the_limit(
    repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    # Posted newest first: the oldest case has the highest id.
    for i in reversed(range(5)):
        await repo.add_inbound(make_msg(str(i), i, thread_id=str(3001 + i)))
    at = now + timedelta(seconds=120)
    first = await repo.claim_due(at, 2)
    assert sorted(c.thread_id for c in first) == ["3001", "3002"]
    second = await repo.claim_due(at, 2)
    assert sorted(c.thread_id for c in second) == ["3003", "3004"]
    assert [c.thread_id for c in await repo.claim_due(at, 2)] == ["3005"]


async def test_begin_redraft(repo: Repo, awaiting_case: Case) -> None:
    await repo.add_remark(awaiting_case.id, "короче")
    case = await repo.begin_redraft(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.DRAFTING
    assert case.remarks == ("короче",)
    assert await repo.begin_redraft(awaiting_case.id) is None


async def test_begin_redraft_refuses_while_sending(repo: Repo, awaiting_case: Case) -> None:
    await repo.begin_send(awaiting_case.id)
    assert await repo.begin_redraft(awaiting_case.id) is None


async def test_remarks_accumulate(repo: Repo, awaiting_case: Case) -> None:
    await repo.add_remark(awaiting_case.id, "раз")
    case = await repo.add_remark(awaiting_case.id, "два")
    assert case.remarks == ("раз", "два")


async def test_requeue_stale_drafting(repo: Repo, drafting_case: Case, now: datetime) -> None:
    claimed_at = now + timedelta(seconds=71)
    assert drafting_case.updated_at == claimed_at
    later = claimed_at + timedelta(minutes=5)
    assert await repo.requeue_stale_drafting(timedelta(minutes=10), later) == 0
    later = claimed_at + timedelta(minutes=11)
    assert await repo.requeue_stale_drafting(timedelta(minutes=10), later) == 1
    case = await repo.get(drafting_case.id)
    assert case is not None
    assert case.status is CaseStatus.COLLECTING and case.due_at == later
    assert [c.id for c in await repo.claim_due(later, 10)] == [drafting_case.id]


async def test_claim_due_skips_locked_rows(
    repo: Repo, db_url: URL, msg: InboundMessage, now: datetime
) -> None:
    case = await repo.add_inbound(msg)
    assert case is not None
    conn = await asyncpg.connect(
        host=db_url.host,
        port=db_url.port,
        user=db_url.username,
        password=db_url.password,
        database=db_url.database,
    )
    try:
        async with conn.transaction():
            await conn.execute("select 1 from cases where id = $1 for update", case.id)
            claimed = await asyncio.wait_for(repo.claim_due(now + timedelta(seconds=61), 10), 5)
            assert claimed == []
    finally:
        await conn.close()
    assert len(await repo.claim_due(now + timedelta(seconds=61), 10)) == 1


async def test_claim_due_skips_not_yet_due(repo: Repo, msg: InboundMessage, now: datetime) -> None:
    await repo.add_inbound(msg)
    assert await repo.claim_due(now + timedelta(seconds=59), 10) == []
    assert len(await repo.claim_due(now + timedelta(seconds=60), 10)) == 1
    assert await repo.claim_due(now + timedelta(seconds=600), 10) == []


# sending


async def test_begin_send_is_exclusive_under_race(
    repo: Repo, repo2: Repo, awaiting_case: Case
) -> None:
    a, b = await asyncio.gather(
        repo.begin_send(awaiting_case.id), repo2.begin_send(awaiting_case.id)
    )
    assert (a is None) != (b is None)


async def test_begin_send_requires_awaiting_owner(repo: Repo, drafting_case: Case) -> None:
    assert await repo.begin_send(drafting_case.id) is None


async def test_full_send_marks_sent_and_schedules_followup(
    repo: Repo, sent_case: Case, sent_at: datetime
) -> None:
    assert sent_case.status is CaseStatus.SENT
    assert sent_case.sending is False and sent_case.sent_count == 2
    assert sent_case.sent_at == sent_at
    assert sent_case.due_at == sent_at + FOLLOWUP


async def test_partial_send_stays_awaiting_owner(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    case = await repo.finish_send(
        awaiting_case.id, SendResult(sent=1, total=2, error="flood"), sent_at
    )
    assert case.status is CaseStatus.AWAITING_OWNER
    assert case.sending is False and case.sent_count == 1 and case.sent_at is None
    assert await repo.begin_send(awaiting_case.id) is not None


async def test_error_with_all_sent_is_partial(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    case = await repo.finish_send(awaiting_case.id, SendResult(sent=2, total=2, error="x"), sent_at)
    assert case.status is CaseStatus.AWAITING_OWNER


async def test_recorded_parts_survive_stuck_send(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    for i, part in enumerate(DRAFT["messages"]):
        await repo.record_sent_part(awaiting_case.id, i, part, f"out-{i}", sent_at)
    await repo.record_sent_part(awaiting_case.id, 0, DRAFT["messages"][0], "out-0", sent_at)
    (cleared,) = await repo.clear_stuck_sending()
    assert cleared.sent_count == 2 and cleared.sending is False
    assert await repo.count_messages(THREAD) == 3
    retry = await repo.begin_send(awaiting_case.id)
    assert retry is not None and retry.sent_count == 2


async def test_record_sent_part_racing_finish_send_does_not_deadlock(
    repo: Repo, repo2: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    for round_ in range(10):
        await repo.begin_send(awaiting_case.id)
        await asyncio.gather(
            repo.record_sent_part(awaiting_case.id, 0, "x", f"r{round_}", sent_at),
            repo2.finish_send(awaiting_case.id, SendResult(sent=0, total=2, error="x"), sent_at),
        )
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.sent_count == 1


async def test_finish_send_keeps_recorded_progress(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.record_sent_part(awaiting_case.id, 1, "второе", None, sent_at)
    case = await repo.finish_send(
        awaiting_case.id, SendResult(sent=1, total=3, error="flood"), sent_at
    )
    assert case.sent_count == 2 and case.status is CaseStatus.AWAITING_OWNER


async def test_sent_count_is_the_delivered_prefix(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    later = await repo.record_sent_part(awaiting_case.id, 1, "второе", "out-1", sent_at)
    assert later.delivered_parts == (1,) and later.sent_count == 0
    first = await repo.record_sent_part(awaiting_case.id, 0, "первое", "out-0", sent_at)
    assert first.delivered_parts == (0, 1) and first.sent_count == 2


async def test_finish_send_merges_the_parts_it_delivered(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.record_sent_part(awaiting_case.id, 2, "третье", "out-2", sent_at)
    case = await repo.finish_send(
        awaiting_case.id, SendResult(sent=2, total=4, error="flood"), sent_at, delivered=[0]
    )
    assert case.delivered_parts == (0, 2) and case.sent_count == 1
    assert case.status is CaseStatus.AWAITING_OWNER


async def test_a_new_draft_forgets_the_delivered_parts(
    repo: Repo, awaiting_case: Case, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.record_sent_part(awaiting_case.id, 1, "второе", "out-1", sent_at)
    await repo.finish_send(awaiting_case.id, SendResult(sent=1, total=2, error="x"), sent_at)
    assert await repo.begin_redraft(awaiting_case.id) is not None
    case = await repo.set_draft(awaiting_case.id, DRAFT, [], {}, 555)
    assert case.delivered_parts == () and case.sent_count == 0


async def test_clear_stuck_sending(repo: Repo, awaiting_case: Case) -> None:
    await repo.begin_send(awaiting_case.id)
    (cleared,) = await repo.clear_stuck_sending()
    assert cleared.id == awaiting_case.id and cleared.sending is False
    assert await repo.clear_stuck_sending() == []


async def test_message_during_send_is_kept_for_next_case(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg, sent_at: datetime, now: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    during = await repo.add_inbound(make_msg("2", 115, text="а ещё"))
    assert during is not None and during.id == awaiting_case.id
    assert during.status is CaseStatus.AWAITING_OWNER
    sent = await repo.finish_send(awaiting_case.id, SendResult(sent=2, total=2), sent_at)
    assert sent.status is CaseStatus.SENT
    new = await repo.latest_case(THREAD)
    assert new is not None and new.id != sent.id
    assert new.status is CaseStatus.COLLECTING
    assert new.due_at == now + timedelta(seconds=175)
    assert [m.text for m in await repo.load_batch(new.id)] == ["а ещё"]


async def test_message_during_failed_send_joins_case(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.add_inbound(make_msg("2", 115, text="а ещё"))
    case = await repo.finish_send(awaiting_case.id, SendResult(sent=0, total=2, error="x"), sent_at)
    assert case.status is CaseStatus.COLLECTING
    assert case.card_message_id == 555
    texts = [m.text for m in await repo.load_batch(case.id)]
    assert texts == ["не работает", "а ещё"]


async def test_message_during_stuck_send_joins_case_on_clear(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.add_inbound(make_msg("2", 115, text="а ещё"))
    (cleared,) = await repo.clear_stuck_sending()
    assert cleared.status is CaseStatus.COLLECTING
    assert len(await repo.load_batch(cleared.id)) == 2


# closing and lookup


async def test_close(repo: Repo, awaiting_case: Case) -> None:
    case = await repo.close(
        awaiting_case.id, CaseStatus.OWNER_REPLIED, only_from={CaseStatus.AWAITING_OWNER}
    )
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert await repo.begin_send(awaiting_case.id) is None


async def test_close_refuses_case_reopened_by_new_message(
    repo: Repo, awaiting_case: Case, later_msg: InboundMessage
) -> None:
    await repo.add_inbound(later_msg)
    closed = await repo.close(
        awaiting_case.id, CaseStatus.DISMISSED, only_from={CaseStatus.AWAITING_OWNER}
    )
    assert closed is None
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.COLLECTING


async def test_close_refuses_while_sending(repo: Repo, awaiting_case: Case) -> None:
    await repo.begin_send(awaiting_case.id)
    closed = await repo.close(
        awaiting_case.id, CaseStatus.DISMISSED, only_from={CaseStatus.AWAITING_OWNER}
    )
    assert closed is None


async def test_close_rejects_open_target_status(repo: Repo, awaiting_case: Case) -> None:
    with pytest.raises(ValueError):
        await repo.close(
            awaiting_case.id, CaseStatus.COLLECTING, only_from={CaseStatus.AWAITING_OWNER}
        )


async def test_get_missing_case(repo: Repo) -> None:
    assert await repo.get(12345) is None
    assert await repo.case_by_card_message(12345) is None
    assert await repo.latest_case("nope") is None


# follow-ups


async def test_due_followups(repo: Repo, sent_case: Case, sent_at: datetime) -> None:
    assert await repo.due_followups(sent_at + FOLLOWUP - timedelta(seconds=1)) == []
    (due,) = await repo.due_followups(sent_at + FOLLOWUP)
    assert due.id == sent_case.id


async def test_own_outbound_parts_do_not_block_followup(
    repo: Repo, sent_case: Case, sent_at: datetime
) -> None:
    for i, part in enumerate(DRAFT["messages"]):
        await repo.add_outbound(
            THREAD,
            Channel.TELEGRAM_DM,
            part,
            case_id=sent_case.id,
            external_id=f"out-{i}",
            sent_at=sent_at + timedelta(seconds=1),
        )
    assert len(await repo.due_followups(sent_at + FOLLOWUP)) == 1


async def test_later_noise_blocks_followup(
    repo: Repo, sent_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.add_inbound(make_msg("9", 300, text="спасибо"), is_noise=True)
    assert await repo.due_followups(sent_at + FOLLOWUP) == []


async def test_later_owner_reply_blocks_followup(
    repo: Repo, sent_case: Case, sent_at: datetime
) -> None:
    await repo.add_outbound(
        THREAD,
        Channel.TELEGRAM_DM,
        "сам отвечу",
        case_id=None,
        external_id=None,
        sent_at=sent_at + timedelta(seconds=30),
    )
    assert await repo.due_followups(sent_at + FOLLOWUP) == []


async def test_message_parked_during_send_blocks_followup(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.add_inbound(make_msg("2", 115, text="а ещё"))
    await repo.finish_send(awaiting_case.id, SendResult(sent=2, total=2), sent_at)
    assert await repo.due_followups(sent_at + FOLLOWUP) == []
    newer = await repo.latest_case(THREAD)
    assert newer is not None
    closed = await repo.close(newer.id, CaseStatus.DISMISSED, only_from={CaseStatus.COLLECTING})
    assert closed is not None
    assert await repo.due_followups(sent_at + FOLLOWUP) == []


async def test_create_followup_once(repo: Repo, sent_case: Case, sent_at: datetime) -> None:
    at = sent_at + FOLLOWUP
    followup = await repo.create_followup(sent_case.id, at)
    assert followup is not None
    assert followup.kind is CaseKind.FOLLOWUP and followup.status is CaseStatus.DRAFTING
    assert followup.parent_case_id == sent_case.id
    assert await repo.create_followup(sent_case.id, at) is None
    assert await repo.due_followups(at) == []


async def test_create_followup_refused_after_new_message(
    repo: Repo, sent_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.add_inbound(make_msg("9", 300))
    assert await repo.create_followup(sent_case.id, sent_at + FOLLOWUP) is None


async def test_sent_followup_is_not_followed_up(
    repo: Repo, sent_case: Case, sent_at: datetime
) -> None:
    at = sent_at + FOLLOWUP
    followup = await repo.create_followup(sent_case.id, at)
    assert followup is not None
    await repo.set_draft(followup.id, DRAFT, [], {}, 777)
    await repo.begin_send(followup.id)
    done = await repo.finish_send(followup.id, SendResult(sent=2, total=2), at)
    assert done.status is CaseStatus.SENT and done.due_at is None
    assert await repo.due_followups(at + FOLLOWUP * 2) == []


async def test_noise_joins_a_collecting_followup(
    repo: Repo, sent_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    followup = await repo.create_followup(sent_case.id, sent_at + FOLLOWUP)
    assert followup is not None
    assert await repo.requeue(followup.id) is not None
    joined = await repo.add_inbound(make_msg("9", 3 * 3600 + 30, text="спасибо"), is_noise=True)
    assert joined is not None and joined.id == followup.id
    assert joined.status is CaseStatus.COLLECTING


async def test_message_parked_during_a_cut_off_followup_send_stays_with_it(
    repo: Repo, sent_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    at = sent_at + FOLLOWUP
    followup = await repo.create_followup(sent_case.id, at)
    assert followup is not None
    await repo.set_draft(followup.id, DRAFT, [], {}, 777)
    assert await repo.begin_send(followup.id) is not None
    await repo.record_sent_part(followup.id, 0, DRAFT["messages"][0], "out-1", at)
    await repo.add_inbound(make_msg("9", 3 * 3600 + 30, text="всё ещё не работает"))
    await repo.clear_stuck_sending()
    case = await repo.latest_case(THREAD)
    assert case is not None and case.id == followup.id
    assert case.status is CaseStatus.COLLECTING


# history


async def test_load_history_order_and_limit(
    repo: Repo, sent_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.add_outbound(
        THREAD,
        Channel.TELEGRAM_DM,
        "ответ",
        case_id=sent_case.id,
        external_id="out-1",
        sent_at=sent_at,
    )
    await repo.add_inbound(make_msg("8", 200, text="спасибо"), is_noise=True)
    case = await repo.add_inbound(make_msg("9", 300, text="снова не работает"))
    await repo.add_inbound(make_msg("10", 310, text="совсем"))
    assert case is not None
    history = await repo.load_history(case.id)
    assert [(m.direction, m.text) for m in history] == [
        (Direction.INBOUND, "не работает"),
        (Direction.OUTBOUND, "ответ"),
        (Direction.INBOUND, "спасибо"),
    ]
    assert [m.text for m in await repo.load_history(case.id, limit=2)] == ["ответ", "спасибо"]
    assert [m.text for m in await repo.load_batch(case.id)] == ["снова не работает", "совсем"]


async def test_history_includes_sent_parts_newer_than_batch(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    await repo.add_inbound(make_msg("2", 115, text="а ещё"))
    for i, part in enumerate(DRAFT["messages"]):
        await repo.record_sent_part(awaiting_case.id, i, part, f"out-{i}", sent_at)
    await repo.finish_send(awaiting_case.id, SendResult(sent=2, total=2), sent_at)
    new = await repo.latest_case(THREAD)
    assert new is not None and new.id != awaiting_case.id
    history = await repo.load_history(new.id)
    assert [(m.direction, m.text) for m in history] == [
        (Direction.INBOUND, "не работает"),
        (Direction.OUTBOUND, "Привет"),
        (Direction.OUTBOUND, "Попробуйте переподключиться"),
    ]


async def test_history_keeps_own_parts_after_partial_send(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg, sent_at: datetime
) -> None:
    await repo.begin_send(awaiting_case.id)
    for i, part in enumerate(["раз", "два"]):
        await repo.record_sent_part(awaiting_case.id, i, part, f"out-{i}", sent_at)
    partial = await repo.finish_send(
        awaiting_case.id, SendResult(sent=2, total=3, error="flood"), sent_at
    )
    assert partial.status is CaseStatus.AWAITING_OWNER
    reopened = await repo.add_inbound(make_msg("2", 130, text="а третье?"))
    assert reopened is not None and reopened.id == awaiting_case.id
    history = await repo.load_history(awaiting_case.id)
    assert [(m.direction, m.text) for m in history] == [
        (Direction.OUTBOUND, "раз"),
        (Direction.OUTBOUND, "два"),
    ]
    assert [m.text for m in await repo.load_batch(awaiting_case.id)] == [
        "не работает",
        "а третье?",
    ]


async def test_add_outbound_dedupes_and_ignores_unknown_chat(
    repo: Repo, sent_case: Case, sent_at: datetime
) -> None:
    for _ in range(2):
        await repo.add_outbound(
            THREAD, Channel.TELEGRAM_DM, "x", case_id=None, external_id="o", sent_at=sent_at
        )
    await repo.add_outbound(
        "777", Channel.TELEGRAM_DM, "x", case_id=None, external_id=None, sent_at=sent_at
    )
    assert await repo.count_messages(THREAD) == 2
    assert await repo.count_messages("777") == 0


# exclusion and evals


async def test_exclusion_racing_messages_leaves_nothing(
    repo: Repo, repo2: Repo, make_msg: MakeMsg
) -> None:
    await asyncio.gather(*(r.excluded_thread_ids() for r in (repo, repo2) for _ in range(5)))
    for n in range(10):
        thread = str(2000 + n)
        await repo.add_inbound(make_msg("0", thread_id=thread))
        await asyncio.gather(
            *(repo2.add_inbound(make_msg(str(i), i, thread_id=thread)) for i in range(1, 4)),
            repo.exclude_chat(thread),
            *(repo2.add_inbound(make_msg(str(i), i, thread_id=thread)) for i in range(4, 7)),
        )
        assert await repo.count_messages(thread) == 0


async def test_exclude_chat_removes_cases_and_evals(
    repo: Repo, sent_case: Case, make_msg: MakeMsg
) -> None:
    await repo.add_inbound(make_msg("5", 5, attachments=(Attachment("image/png", b"x"),)))
    await repo.add_eval_candidate(sent_case.id, {"batch": []}, "ответ", "remark")
    assert await repo.count_eval_candidates() == 1
    await repo.exclude_chat(THREAD)
    assert await repo.count_eval_candidates() == 0
    assert await repo.count_messages(THREAD) == 0
    assert await repo.get(sent_case.id) is None
    assert await repo.latest_case(THREAD) is None


async def test_cases_of_thread_lists_every_case_in_order(
    repo: Repo, sent_case: Case, make_msg: MakeMsg
) -> None:
    newer = await repo.add_inbound(make_msg("5", 5))
    await repo.add_inbound(make_msg("6", 5, thread_id="2002"))
    assert newer is not None
    assert [c.id for c in await repo.cases_of_thread(THREAD)] == [sent_case.id, newer.id]
    assert await repo.cases_of_thread("404") == []


# boundary


async def test_naive_datetimes_are_rejected(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    naive = datetime(2026, 11, 8, 12, 0)
    aware_msg = make_msg("7")
    naive_msg = InboundMessage(**{**aware_msg.__dict__, "received_at": naive})
    calls: list[Callable[[], Awaitable[object]]] = [
        lambda: repo.add_inbound(naive_msg),
        lambda: repo.claim_due(naive, 10),
        lambda: repo.requeue_stale_drafting(timedelta(minutes=1), naive),
        lambda: repo.finish_send(awaiting_case.id, SendResult(sent=1, total=1), naive),
        lambda: repo.record_sent_part(awaiting_case.id, 0, "x", None, naive),
        lambda: repo.due_followups(naive),
        lambda: repo.create_followup(awaiting_case.id, naive),
        lambda: repo.add_outbound(
            THREAD, Channel.TELEGRAM_DM, "x", case_id=None, external_id=None, sent_at=naive
        ),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="timezone"):
            await call()
    assert await repo.count_messages(THREAD) == 1


# orchestrator helpers


async def test_is_first_case(repo: Repo, sent_case: Case, make_msg: MakeMsg) -> None:
    assert await repo.is_first_case(sent_case.id)
    second = await repo.add_inbound(make_msg("9", 200))
    assert second is not None and not await repo.is_first_case(second.id)


async def test_requeue_moves_drafting_back_to_collecting(
    repo: Repo, drafting_case: Case, later_msg: InboundMessage
) -> None:
    dirty = await repo.add_inbound(later_msg)
    assert dirty is not None and dirty.dirty
    case = await repo.requeue(drafting_case.id)
    assert case is not None and case.status is CaseStatus.COLLECTING and not case.dirty
    assert case.due_at == dirty.due_at
    assert await repo.requeue(drafting_case.id) is None


async def test_mark_replied_after_dismiss(repo: Repo, awaiting_case: Case, now: datetime) -> None:
    await repo.close(awaiting_case.id, CaseStatus.DISMISSED, only_from=[CaseStatus.AWAITING_OWNER])
    reply_at = now + timedelta(hours=1)
    await repo.add_outbound(
        THREAD, Channel.TELEGRAM_DM, "сам", case_id=None, external_id=None, sent_at=reply_at
    )
    case = await repo.mark_replied_after_dismiss(THREAD, Channel.TELEGRAM_DM, reply_at)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert await repo.mark_replied_after_dismiss(THREAD, Channel.TELEGRAM_DM, reply_at) is None


async def test_mark_replied_after_dismiss_needs_24h(
    repo: Repo, awaiting_case: Case, now: datetime
) -> None:
    await repo.close(awaiting_case.id, CaseStatus.DISMISSED, only_from=[CaseStatus.AWAITING_OWNER])
    late = now + timedelta(hours=25)
    assert await repo.mark_replied_after_dismiss(THREAD, Channel.TELEGRAM_DM, late) is None


async def test_mark_replied_after_dismiss_needs_no_earlier_outbound(
    repo: Repo, awaiting_case: Case, now: datetime
) -> None:
    await repo.close(awaiting_case.id, CaseStatus.DISMISSED, only_from=[CaseStatus.AWAITING_OWNER])
    await repo.add_outbound(
        THREAD,
        Channel.TELEGRAM_DM,
        "раньше",
        case_id=None,
        external_id=None,
        sent_at=now + timedelta(minutes=30),
    )
    reply_at = now + timedelta(hours=1)
    assert await repo.mark_replied_after_dismiss(THREAD, Channel.TELEGRAM_DM, reply_at) is None


async def test_mark_replied_after_dismiss_only_latest_case(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg, now: datetime
) -> None:
    await repo.close(awaiting_case.id, CaseStatus.DISMISSED, only_from=[CaseStatus.AWAITING_OWNER])
    await repo.add_inbound(make_msg("9", 200))
    reply_at = now + timedelta(hours=1)
    assert await repo.mark_replied_after_dismiss(THREAD, Channel.TELEGRAM_DM, reply_at) is None


async def test_eval_candidates_listed(repo: Repo, sent_case: Case) -> None:
    await repo.add_eval_candidate(sent_case.id, {"batch": []}, "ответ", "remark")
    (candidate,) = await repo.eval_candidates()
    created = candidate.pop("created_at")
    assert candidate == {
        "case_id": sent_case.id,
        "input_json": {"batch": []},
        "reference_text": "ответ",
        "source": "remark",
    }
    assert created.tzinfo is not None


async def test_set_draft_marks_card_pending_and_keeps_attached_card(
    repo: Repo, awaiting_case: Case
) -> None:
    assert awaiting_case.card_pending and awaiting_case.card_message_id == 555
    assert await repo.begin_redraft(awaiting_case.id) is not None
    case = await repo.set_draft(awaiting_case.id, DRAFT, [], {}, None)
    assert case.card_message_id == 555 and case.card_pending
    assert await repo.pending_cards() == [awaiting_case.id]


async def test_attach_card_only_once(repo: Repo, drafting_case: Case) -> None:
    case = await repo.set_draft(drafting_case.id, DRAFT, [], {}, None)
    assert case.card_message_id is None and case.card_pending
    assert await repo.attach_card(case.id, 7, case.updated_at)
    assert not await repo.attach_card(case.id, 8, case.updated_at)
    attached = await repo.get(case.id)
    assert attached is not None and attached.card_message_id == 7 and not attached.card_pending
    assert await repo.pending_cards() == []


async def test_card_pending_stays_when_case_changed_since_render(
    repo: Repo, awaiting_case: Case, later_msg: InboundMessage
) -> None:
    rendered = awaiting_case.updated_at
    await repo.add_inbound(later_msg)
    await repo.clear_card_pending(awaiting_case.id, rendered)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.card_pending
    await repo.clear_card_pending(case.id, case.updated_at)
    await repo.set_card_pending(case.id)
    again = await repo.get(case.id)
    assert again is not None and again.card_pending and again.updated_at == case.updated_at


async def test_add_outbound_reports_duplicates(
    repo: Repo, awaiting_case: Case, now: datetime
) -> None:
    async def add(thread: str) -> bool:
        return await repo.add_outbound(
            thread, Channel.TELEGRAM_DM, "x", case_id=None, external_id="o1", sent_at=now
        )

    assert await add(THREAD)
    assert not await add(THREAD)
    assert not await add("777")


async def test_status_line_is_kept_until_next_draft(repo: Repo, awaiting_case: Case) -> None:
    await repo.set_status_line(awaiting_case.id, "проверьте чат")
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status_line == "проверьте чат"
    assert case.updated_at == awaiting_case.updated_at
    assert await repo.begin_redraft(awaiting_case.id) is not None
    redrafted = await repo.set_draft(awaiting_case.id, DRAFT, [], {}, None)
    assert redrafted.status_line is None


# reopening a closed case


@pytest.mark.parametrize("status", [CaseStatus.OWNER_REPLIED, CaseStatus.DISMISSED])
async def test_reopen_closed_starts_a_fresh_draft(
    repo: Repo, awaiting_case: Case, status: CaseStatus
) -> None:
    assert await repo.close(awaiting_case.id, status, only_from={CaseStatus.AWAITING_OWNER})
    await repo.add_eval_candidate(awaiting_case.id, {}, "секунду", "owner_reply")
    await repo.set_status_line(awaiting_case.id, "x")
    case = await repo.reopen_closed(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.DRAFTING
    assert case.draft is None and case.findings is None and case.status_line is None
    assert not case.dirty and case.card_message_id == 555
    assert case.trace == {"is_new_chat": False, "reopened": True}
    assert await repo.count_eval_candidates() == 0


async def test_reopen_closed_refuses_other_statuses(repo: Repo, sent_case: Case) -> None:
    assert await repo.reopen_closed(sent_case.id) is None
    case = await repo.get(sent_case.id)
    assert case is not None and case.status is CaseStatus.SENT


async def test_reopen_closed_refuses_an_open_case(repo: Repo, awaiting_case: Case) -> None:
    assert await repo.reopen_closed(awaiting_case.id) is None


async def test_reopen_closed_refuses_once_a_newer_case_exists(
    repo: Repo, awaiting_case: Case, make_msg: MakeMsg
) -> None:
    await repo.close(
        awaiting_case.id, CaseStatus.OWNER_REPLIED, only_from={CaseStatus.AWAITING_OWNER}
    )
    newer = await repo.add_inbound(make_msg("9", 300))
    assert newer is not None and newer.id != awaiting_case.id
    assert await repo.reopen_closed(awaiting_case.id) is None
    assert await repo.previous_case(newer.id) == await repo.get(awaiting_case.id)
    assert await repo.previous_case(awaiting_case.id) is None


async def test_reopen_closed_keeps_only_the_new_chat_mark(repo: Repo, drafting_case: Case) -> None:
    trace = {"unavailable": ["bot"], "is_new_chat": True, "gate": "stopped"}
    await repo.set_draft(drafting_case.id, DRAFT, [], trace, 555)
    await repo.close(drafting_case.id, CaseStatus.DISMISSED, only_from={CaseStatus.AWAITING_OWNER})
    case = await repo.reopen_closed(drafting_case.id)
    assert case is not None and case.trace == {"is_new_chat": True, "reopened": True}


# readiness verdicts


async def test_record_readiness_starts_the_case(
    repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    case = await repo.add_inbound(make_msg("1"))
    assert case is not None
    started = await repo.record_readiness(
        case.id, inbound_seen=1, received_at=now, entry={"ready": True}, start=True
    )
    assert started is True
    after = await repo.latest_case(THREAD)
    assert after is not None and after.due_at == now
    assert after.trace == {"readiness": [{"ready": True, "started": True}]}
    assert [c.id for c in await repo.claim_due(now, 2)] == [case.id]


async def test_record_readiness_wait_keeps_due(
    repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    case = await repo.add_inbound(make_msg("1"))
    assert case is not None
    started = await repo.record_readiness(
        case.id, inbound_seen=1, received_at=now, entry={"ready": False}, start=False
    )
    assert started is False
    after = await repo.latest_case(THREAD)
    assert after is not None and after.due_at == now + timedelta(seconds=60)
    assert after.trace == {"readiness": [{"ready": False, "started": False}]}


async def test_stale_count_is_dropped(repo: Repo, make_msg: MakeMsg, now: datetime) -> None:
    case = await repo.add_inbound(make_msg("1"))
    await repo.add_inbound(make_msg("2", 5))
    assert case is not None
    before = await repo.latest_case(THREAD)
    started = await repo.record_readiness(
        case.id, inbound_seen=1, received_at=now, entry={"ready": True}, start=True
    )
    assert started is False
    after = await repo.latest_case(THREAD)
    assert before is not None and after is not None
    assert after.due_at == before.due_at and after.trace is None


async def test_deferred_case_is_not_started(repo: Repo, make_msg: MakeMsg, now: datetime) -> None:
    case = await repo.add_inbound(make_msg("1"))
    assert case is not None
    assert [c.id for c in await repo.claim_due(now + timedelta(seconds=61), 2)] == [case.id]
    until = now + timedelta(days=1)
    assert await repo.defer(case.id, until) is not None
    started = await repo.record_readiness(
        case.id, inbound_seen=1, received_at=now, entry={"ready": True}, start=True
    )
    assert started is False
    after = await repo.latest_case(THREAD)
    assert after is not None and after.due_at == until
    assert after.trace == {"readiness": [{"ready": True, "started": False}]}


async def test_drafting_case_is_left_alone(repo: Repo, make_msg: MakeMsg, now: datetime) -> None:
    case = await repo.add_inbound(make_msg("1"))
    assert case is not None
    await repo.claim_due(now + timedelta(seconds=61), 2)
    started = await repo.record_readiness(
        case.id, inbound_seen=1, received_at=now, entry={"ready": True}, start=True
    )
    assert started is False
    after = await repo.latest_case(THREAD)
    assert after is not None and after.status is CaseStatus.DRAFTING and after.trace is None


async def test_followup_case_is_left_alone(repo: Repo, sent_case: Case, sent_at: datetime) -> None:
    followup = await repo.create_followup(sent_case.id, sent_at + FOLLOWUP)
    assert followup is not None
    requeued = await repo.requeue(followup.id)
    assert requeued is not None and requeued.status is CaseStatus.COLLECTING
    started = await repo.record_readiness(
        followup.id, inbound_seen=0, received_at=sent_at, entry={"ready": True}, start=True
    )
    assert started is False
    after = await repo.latest_case(THREAD)
    assert after is not None and after.id == followup.id and after.trace is None


async def test_readiness_list_is_capped_and_keeps_other_keys(
    repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    case = await repo.add_inbound(make_msg("1"))
    assert case is not None
    async with repo._tx() as s:  # no public way to preset a COLLECTING case's trace
        await s.execute(
            update(cases).where(cases.c.id == case.id).values(trace_json={"is_new_chat": True})
        )
    for i in range(25):
        await repo.record_readiness(
            case.id, inbound_seen=1, received_at=now, entry={"n": i}, start=False
        )
    after = await repo.latest_case(THREAD)
    assert after is not None and after.trace is not None
    assert len(after.trace["readiness"]) == 20
    assert after.trace["readiness"][-1] == {"n": 24, "started": False}
    assert after.trace["is_new_chat"] is True
