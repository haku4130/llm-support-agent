import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta

import pytest

from support_agent.agent.prompts import CHECK_IN_NOTE
from support_agent.data.gateway import DataUnavailable
from support_agent.db.repo import Case, Repo
from support_agent.domain import CaseKind, CaseStatus, InboundMessage
from support_agent.pipeline.followups import NO_ACTIVITY, PANEL_DOWN, process_followups
from support_agent.pipeline.orchestrator import Orchestrator
from support_agent.weeks import MOSCOW
from tests.agent.fakes import final
from tests.db.conftest import MakeMsg
from tests.pipeline.conftest import THREAD, Clock, FakeCards, ScriptedLlm, rev_of
from tests.tools.conftest import FakeGateway

Process = Callable[[datetime], Awaitable[None]]


def msk(at: datetime) -> str:
    return at.astimezone(MOSCOW).strftime("%d.%m %H:%M МСК")


def user_text(request: dict[str, object]) -> str:
    (turn,) = request["messages"][:1]  # type: ignore[index]
    return "".join(b.get("text", "") for b in turn["content"])


@pytest.fixture
def early_msg(make_msg: MakeMsg) -> InboundMessage:
    return make_msg("1", -180, text="не работает впн", thread_id=THREAD)


@pytest.fixture
async def sent_case(
    orch: Orchestrator,
    repo: Repo,
    early_msg: InboundMessage,
    clock: Clock,
    cards: FakeCards,
    now: datetime,
) -> Case:
    """A reply sent at `now`; the card records are cleared after."""
    clock.t = now - timedelta(seconds=110)
    await orch.on_message(early_msg)
    await orch.tick(clock.t)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    clock.t = now
    await orch.send_case(case.id, rev_of(case))
    sent = await repo.get(case.id)
    assert sent is not None and sent.status is CaseStatus.SENT and sent.sent_at == now
    cards.published.clear()
    cards.updates.clear()
    cards.views.clear()
    return sent


@pytest.fixture
def process(orch: Orchestrator, repo: Repo, clock: Clock) -> Process:
    async def run(at: datetime) -> None:
        clock.t = at
        await process_followups(orch, repo, at)

    return run


@pytest.fixture
def activity_after_send(gateway: FakeGateway, now: datetime) -> datetime:
    online = now + timedelta(hours=1)
    gateway.activity["own-short"][0]["online_at"] = online
    return online


async def followup_of(repo: Repo, parent: Case) -> Case:
    case = await repo.latest_case(THREAD)
    assert case is not None and case.kind is CaseKind.FOLLOWUP
    assert case.parent_case_id == parent.id
    return case


# basics


async def test_followup_after_three_hours(
    process: Process, sent_case: Case, cards: FakeCards, now: datetime
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    assert len(cards.published) == 1


async def test_no_followup_if_customer_wrote(
    process: Process,
    sent_case: Case,
    later_msg: InboundMessage,
    orch: Orchestrator,
    cards: FakeCards,
    now: datetime,
) -> None:
    await orch.on_message(later_msg)
    await process(now + timedelta(hours=3, seconds=1))
    assert all(c.kind is not CaseKind.FOLLOWUP for c in cards.cases)


async def test_only_one_followup(
    process: Process, sent_case: Case, cards: FakeCards, now: datetime
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    await process(now + timedelta(hours=9))
    assert len(cards.published) == 1


async def test_followup_shows_fresh_activity(
    process: Process,
    sent_case: Case,
    activity_after_send: datetime,
    cards: FakeCards,
    now: datetime,
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    assert f"подключался после ответа: {msk(activity_after_send)}" in (
        cards.last_view.investigation
    )


# follow-ups


async def test_followup_card_and_case(
    process: Process, sent_case: Case, cards: FakeCards, repo: Repo, now: datetime
) -> None:
    await process(now + timedelta(hours=3) - timedelta(seconds=1))
    assert cards.published == []
    await process(now + timedelta(hours=3, seconds=1))
    case = await followup_of(repo, sent_case)
    assert case.status is CaseStatus.AWAITING_OWNER and case.card_message_id is not None
    assert cards.last_view.can_send is True
    assert case.trace is not None and case.trace["followup_activity"] == [NO_ACTIVITY]
    assert cards.last_view.investigation[0] == NO_ACTIVITY


async def test_repeated_activity_lines_are_shown_once(
    process: Process, sent_case: Case, llm: ScriptedLlm, cards: FakeCards, now: datetime
) -> None:
    llm.responses[len(llm.requests)] = final(investigation=[NO_ACTIVITY, "клиент молчит"])
    await process(now + timedelta(hours=3, seconds=1))
    assert cards.last_view.investigation == [NO_ACTIVITY, "клиент молчит"]


async def test_tick_creates_followups(
    orch: Orchestrator, sent_case: Case, cards: FakeCards, clock: Clock, now: datetime
) -> None:
    clock.t = now + timedelta(hours=3, seconds=1)
    await orch.tick(clock.t)
    assert [c.kind for c in cards.cases] == [CaseKind.FOLLOWUP]


async def test_followup_prompt_is_a_check_in(
    process: Process,
    sent_case: Case,
    activity_after_send: datetime,
    llm: ScriptedLlm,
    now: datetime,
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    text = user_text(llm.requests[-1])
    assert CHECK_IN_NOTE in text
    assert f"подключался после ответа: {msk(activity_after_send)}" in text
    assert "<customer_message>" not in text.split(CHECK_IN_NOTE, 1)[1]


async def test_system_prompt_is_identical_for_followups(
    process: Process, sent_case: Case, llm: ScriptedLlm, now: datetime
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    reply, followup = llm.requests[0], llm.requests[-1]
    assert followup is not reply
    assert json.dumps(reply["system"], ensure_ascii=False) == json.dumps(
        followup["system"], ensure_ascii=False
    )
    assert json.dumps(reply["tools"]) == json.dumps(followup["tools"])
    assert json.dumps(reply["output_config"]) == json.dumps(followup["output_config"])


async def test_fresh_requests_are_counted(
    process: Process, sent_case: Case, gateway: FakeGateway, cards: FakeCards, now: datetime
) -> None:
    old = gateway.requests["own-short"][0]
    at = [now + timedelta(minutes=20), now + timedelta(minutes=50)]
    # Naive panel times are UTC.
    gateway.requests["own-short"] = [
        {**old, "request_at": at[1].replace(tzinfo=None)},
        {**old, "request_at": at[0]},
        old,
    ]
    await process(now + timedelta(hours=3, seconds=1))
    lines = cards.last_view.investigation
    assert f"после ответа приложение запрашивало подписку 2 раз, последний раз {msk(at[1])}" in (
        lines
    )
    assert "подключений после ответа не было" in lines


async def test_followup_with_panel_unavailable(
    process: Process, sent_case: Case, gateway: FakeGateway, cards: FakeCards, now: datetime
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    await process(now + timedelta(hours=3, seconds=1))
    assert cards.last_view.investigation[0] == PANEL_DOWN
    assert "panel" in cards.last_view.unavailable


async def test_followup_with_bot_unavailable(
    process: Process, sent_case: Case, gateway: FakeGateway, cards: FakeCards, now: datetime
) -> None:
    gateway.fail_with = DataUnavailable("bot")
    await process(now + timedelta(hours=3, seconds=1))
    assert "бот" in cards.last_view.investigation[0]
    assert not gateway.called("subscription_activity")


async def test_customer_writing_closes_the_followup_and_opens_a_new_card(
    process: Process,
    sent_case: Case,
    orch: Orchestrator,
    repo: Repo,
    make_msg: MakeMsg,
    llm: ScriptedLlm,
    cards: FakeCards,
    clock: Clock,
    now: datetime,
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    followup = await followup_of(repo, sent_case)
    written = make_msg("9", 3 * 3600 + 30, text="всё ещё не работает", thread_id=THREAD)
    await orch.on_message(written)
    closed = await repo.get(followup.id)
    assert closed is not None and closed.status is CaseStatus.SUPERSEDED
    clock.t = written.received_at + timedelta(seconds=1)
    await orch.tick(clock.t)
    folded = [view for card, view in cards.updates if card == followup.card_message_id][-1]
    assert folded.status is CaseStatus.SUPERSEDED and not folded.can_send
    assert await orch.send_case(followup.id, rev_of(followup)) is not None
    clock.t = written.received_at + timedelta(seconds=61)
    await orch.tick(clock.t)
    reply = await repo.latest_case(THREAD)
    assert reply is not None and reply.kind is CaseKind.REPLY and reply.id != followup.id
    assert reply.status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 2 and cards.cases[-1].id == reply.id
    text = user_text(llm.requests[-1])
    assert "всё ещё не работает" in text and CHECK_IN_NOTE not in text


async def test_customer_writing_while_the_followup_drafts(
    orch: Orchestrator,
    sent_case: Case,
    repo: Repo,
    make_msg: MakeMsg,
    llm: ScriptedLlm,
    cards: FakeCards,
    clock: Clock,
    now: datetime,
) -> None:
    llm.pause_at = len(llm.requests) + 1
    clock.t = now + timedelta(hours=3, seconds=1)
    task = asyncio.create_task(process_followups(orch, repo, clock.t))
    await llm.reached()
    followup = await followup_of(repo, sent_case)
    written = make_msg("9", 3 * 3600 + 5, text="всё ещё не работает", thread_id=THREAD)
    await orch.on_message(written)
    llm.release()
    await task
    closed = await repo.get(followup.id)
    assert closed is not None and closed.status is CaseStatus.SUPERSEDED
    assert closed.draft is None and cards.published == []
    clock.t = written.received_at + timedelta(seconds=61)
    await orch.tick(clock.t)
    reply = await repo.latest_case(THREAD)
    assert reply is not None and reply.kind is CaseKind.REPLY
    assert reply.status is CaseStatus.AWAITING_OWNER and [c.id for c in cards.cases] == [reply.id]


async def test_noise_leaves_the_followup_open(
    process: Process,
    sent_case: Case,
    orch: Orchestrator,
    repo: Repo,
    make_msg: MakeMsg,
    now: datetime,
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    followup = await followup_of(repo, sent_case)
    await orch.on_message(make_msg("9", 3 * 3600 + 30, text="спасибо", thread_id=THREAD))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.id == followup.id
    assert case.status is CaseStatus.AWAITING_OWNER


async def test_no_followup_for_a_followup(
    process: Process,
    sent_case: Case,
    orch: Orchestrator,
    repo: Repo,
    cards: FakeCards,
    clock: Clock,
    now: datetime,
) -> None:
    await process(now + timedelta(hours=3, seconds=1))
    followup = await followup_of(repo, sent_case)
    clock.t = now + timedelta(hours=3, seconds=2)
    await orch.send_case(followup.id, rev_of(followup))
    sent = await repo.get(followup.id)
    assert sent is not None and sent.status is CaseStatus.SENT
    await process(now + timedelta(hours=12))
    assert len(cards.published) == 1


async def test_followups_wait_while_a_batch_of_due_cases_drafts(
    orch: Orchestrator,
    sent_case: Case,
    make_msg: MakeMsg,
    cards: FakeCards,
    clock: Clock,
    now: datetime,
) -> None:
    at = now + timedelta(hours=3, seconds=1)
    for n, thread in enumerate(("2002", "3003")):
        await orch.on_message(make_msg(f"q{n}", 3 * 3600 - 120, text="вопрос", thread_id=thread))
    clock.t = at
    await orch.tick(at)
    assert sorted(c.thread_id for c in cards.cases) == ["2002", "3003"]
    await orch.tick(at + timedelta(seconds=5))
    assert [c.kind for c in cards.cases][2:] == [CaseKind.FOLLOWUP]
