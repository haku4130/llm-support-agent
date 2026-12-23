import asyncio
import json
import logging
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from support_agent.cards.render import render_card
from support_agent.db.repo import Case, Repo
from support_agent.domain import CaseKind, CaseStatus, Channel, InboundMessage, OwnerReply
from support_agent.pipeline.followups import process_followups
from support_agent.pipeline.orchestrator import GATED_LINE, PENDING_TRACE_DELETE, Orchestrator
from support_agent.weeks import day_key, week_key
from tests.agent.fakes import RecordingTracer, final, message
from tests.db.conftest import MakeMsg
from tests.pipeline.conftest import (
    THREAD,
    Clock,
    FakeAdapter,
    FakeCards,
    MakeOrch,
    ScriptedLlm,
    rev_of,
)
from tests.pipeline.test_gate import STRANGER
from tests.pipeline.test_gate import verdict as about_service
from tests.pipeline.test_reopen import says

HAIKU = "claude-haiku-5-5"
OPUS = "claude-opus-5-5"
# 1000 input and 100 output tokens at $0.10 / $0.50 per 1M.
COST = Decimal("0.00015")


def verdict(ready: bool) -> BetaMessage:
    text = json.dumps({"ready": ready, "reason": "вопрос задан"}, ensure_ascii=False)
    return message(
        [{"type": "text", "text": text}],
        "end_turn",
        HAIKU,
        usage={"input_tokens": 1000, "output_tokens": 100},
    )


def models(llm: ScriptedLlm) -> list[str]:
    return [r["model"] for r in llm.requests]


def request_text(llm: ScriptedLlm, n: int) -> str:
    return json.dumps(llm.requests[n]["messages"], ensure_ascii=False)


async def the_case(repo: Repo) -> Case:
    case = await repo.latest_case(THREAD)
    assert case is not None
    return case


def readiness(case: Case) -> list[dict[str, Any]]:
    assert case.trace is not None
    entries: list[dict[str, Any]] = case.trace["readiness"]
    return entries


@pytest.fixture
def msg(make_msg: MakeMsg) -> InboundMessage:
    return make_msg("1", text="впн не работает", thread_id=THREAD)


async def test_ready_starts_the_draft_on_the_next_tick(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True), final()]
    await orch.on_message(msg)
    await orch.settle()
    await orch.tick(now + timedelta(seconds=1))
    case = await the_case(repo)
    assert case.status is CaseStatus.AWAITING_OWNER and cards.published_count == 1
    assert models(llm) == [HAIKU, OPUS]
    assert readiness(case) == [
        {
            "at": now.isoformat(),
            "ready": True,
            "reason": "вопрос задан",
            "ms": readiness(case)[0]["ms"],
            "cost_usd": str(COST),
            "model": HAIKU,
            "failure": None,
            "started": True,
        }
    ]
    assert isinstance(readiness(case)[0]["ms"], int)


async def test_wait_keeps_the_silence(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(False), final()]
    await orch.on_message(msg)
    await orch.settle()
    await orch.tick(now + timedelta(seconds=1))
    case = await the_case(repo)
    assert case.status is CaseStatus.COLLECTING and cards.published_count == 0
    assert case.due_at == now + timedelta(seconds=60)
    assert [(e["ready"], e["started"]) for e in readiness(case)] == [(False, False)]
    await orch.tick(now + timedelta(seconds=61))
    assert (await the_case(repo)).status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 1


async def test_failure_keeps_the_silence(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.invalid"))
    llm.responses = [error, final()]
    await orch.on_message(msg)
    await orch.settle()
    await orch.tick(now + timedelta(seconds=1))
    assert (await the_case(repo)).status is CaseStatus.COLLECTING and cards.published_count == 0
    await orch.tick(now + timedelta(seconds=61))
    case = await the_case(repo)
    assert case.status is CaseStatus.AWAITING_OWNER and cards.published_count == 1
    (entry,) = readiness(case)
    assert entry["failure"] == "api_error:APIConnectionError"
    assert (entry["ready"], entry["started"], entry["model"]) == (False, False, None)
    assert entry["cost_usd"] == "0"


async def test_on_message_does_not_wait(
    make_orch: MakeOrch, llm: ScriptedLlm, msg: InboundMessage, repo: Repo, now: datetime
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True)]
    llm.pause_at = 1
    await asyncio.wait_for(orch.on_message(msg), 5)
    await llm.reached()
    held = await the_case(repo)
    assert held.trace is None and held.due_at == now + timedelta(seconds=60)
    llm.release()
    await orch.settle()
    case = await the_case(repo)
    assert readiness(case)[0]["started"] is True and case.due_at == now


async def test_stale_verdict_is_dropped(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True), verdict(False)]
    calls: list[int] = []
    both_held = asyncio.Event()

    async def count(_: int) -> None:
        calls.append(1)
        if len(calls) == 2:
            both_held.set()

    # The second call is held too: the held first one is not a recorded request yet. They
    # resume in the order they came.
    llm.hook = count
    llm.pause_at = 1
    await orch.on_message(msg)
    await llm.reached()
    second = make_msg("2", 1, text="и ещё на телефоне", thread_id=THREAD)
    await orch.on_message(second)
    await asyncio.wait_for(both_held.wait(), 10)
    llm.release()
    await orch.settle()
    assert second.text not in request_text(llm, 0) and second.text in request_text(llm, 1)
    await orch.tick(now + timedelta(seconds=2))
    case = await the_case(repo)
    assert case.status is CaseStatus.COLLECTING and cards.published_count == 0
    (entry,) = readiness(case)
    assert (entry["ready"], entry["started"]) == (False, False)
    assert entry["at"] == second.received_at.isoformat()


async def test_noise_is_not_assessed(
    make_orch: MakeOrch, llm: ScriptedLlm, msg: InboundMessage, make_msg: MakeMsg, repo: Repo
) -> None:
    await make_orch().on_message(msg)
    orch = make_orch(readiness_model=HAIKU)
    await orch.on_message(make_msg("2", 1, text="спасибо", thread_id=THREAD))
    await orch.settle()
    assert llm.requests == []
    assert (await the_case(repo)).status is CaseStatus.COLLECTING


async def test_drafting_case_is_not_assessed(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    make_msg: MakeMsg,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(False), final(), final()]
    llm.pause_at = 2
    await orch.on_message(msg)
    await orch.settle()
    task = asyncio.create_task(orch.tick(now + timedelta(seconds=61)))
    await llm.reached()
    later = make_msg("2", 62, text="и на телефоне тоже", thread_id=THREAD)
    await orch.on_message(later)
    await orch.settle()
    llm.release()
    await task
    assert models(llm) == [HAIKU, OPUS, OPUS]
    assert later.text not in request_text(llm, 1) and later.text in request_text(llm, 2)
    assert cards.published_count == 1 and cards.last_view.can_send is True


async def test_followup_case_is_not_assessed(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    make_msg: MakeMsg,
    repo: Repo,
    adapter: FakeAdapter,
    clock: Clock,
    now: datetime,
) -> None:
    """A follow-up with a part delivered keeps the customer's message and collects again."""
    plain = make_orch()
    llm.responses = [final(), final(messages=["ну как?", "заработало?"])]
    clock.t = now - timedelta(seconds=110)
    await plain.on_message(make_msg("1", -180, text="впн не работает", thread_id=THREAD))
    await plain.tick(clock.t)
    parent = await the_case(repo)
    clock.t = now
    await plain.send_case(parent.id, rev_of(parent))
    clock.t = now + timedelta(hours=3, seconds=1)
    await process_followups(plain, repo, clock.t)
    followup = await the_case(repo)
    assert followup.kind is CaseKind.FOLLOWUP
    adapter.fail_after = 1
    await plain.send_case(followup.id, rev_of(followup))
    orch = make_orch(readiness_model=HAIKU)
    await orch.on_message(make_msg("9", 3 * 3600 + 30, text="нет, не работает", thread_id=THREAD))
    await orch.settle()
    case = await the_case(repo)
    assert (case.id, case.kind) == (followup.id, CaseKind.FOLLOWUP)
    assert case.status is CaseStatus.COLLECTING and case.sent_count == 1
    assert models(llm) == [OPUS, OPUS]


@pytest.mark.parametrize("off", [{}, {"readiness_model": ""}, {"readiness_model": None}])
async def test_off_without_a_model(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    now: datetime,
    off: dict[str, Any],
) -> None:
    orch = make_orch(**off)
    await orch.on_message(msg)
    await orch.settle()
    assert llm.requests == []
    await orch.tick(now + timedelta(seconds=61))
    case = await the_case(repo)
    assert models(llm) == [OPUS] and case.trace is not None and "readiness" not in case.trace


async def test_spend_is_counted(
    make_orch: MakeOrch, llm: ScriptedLlm, msg: InboundMessage, repo: Repo, clock: Clock
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(False)]
    await orch.on_message(msg)
    await orch.settle()
    assert await repo.get_counter(f"spend:{day_key(clock.t)}") == COST
    assert await repo.get_counter(f"readiness_spend:{week_key(clock.t)}") == COST


async def test_paused_spend_skips_the_call(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    clock: Clock,
    now: datetime,
) -> None:
    await repo.bump_counter(f"spend:{day_key(clock.t)}", Decimal("5.01"))
    orch = make_orch(readiness_model=HAIKU, daily_spend_limit=Decimal(5))
    await orch.on_message(msg)
    await orch.settle()
    assert llm.requests == []
    case = await the_case(repo)
    assert case.trace is None and case.due_at == now + timedelta(seconds=60)
    assert await repo.get_counter(f"readiness_spend:{week_key(clock.t)}") == 0
    # The notice is the tick's: one a day.
    assert cards.notifications == []
    assert await repo.get_state(f"spend_notice:{day_key(clock.t)}") is None
    await orch.tick(clock.t)
    await orch.tick(clock.t)
    assert len(cards.notifications) == 1 and "лимит" in cards.notifications[0]
    assert llm.requests == []


async def test_readiness_survives_the_draft(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(False), final(), verdict(True), final()]
    await orch.on_message(msg)
    await orch.settle()
    await orch.tick(now + timedelta(seconds=61))
    case = await the_case(repo)
    assert case.status is CaseStatus.AWAITING_OWNER and case.trace is not None
    assert case.trace["model"] == OPUS and len(readiness(case)) == 1
    # The customer adds to the open card: the next verdict joins the first one.
    await orch.on_message(make_msg("2", 90, text="и на телефоне тоже", thread_id=THREAD))
    await orch.settle()
    await orch.tick(now + timedelta(seconds=91))
    case = await the_case(repo)
    assert case.status is CaseStatus.AWAITING_OWNER and cards.published_count == 1
    assert [(e["ready"], e["started"]) for e in readiness(case)] == [(False, False), (True, True)]


async def test_readiness_survives_a_failed_draft(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True), RuntimeError("boom")]
    await orch.on_message(msg)
    await orch.settle()
    await orch.tick(now + timedelta(seconds=1))
    case = await the_case(repo)
    assert cards.last_view.failure == "internal_error:RuntimeError"
    assert case.trace is not None and list(case.trace) == ["readiness"]
    assert readiness(case)[0]["started"] is True


async def test_broken_task_is_swallowed(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("db down")

    monkeypatch.setattr(repo, "record_readiness", broken)
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True), final()]
    await orch.on_message(msg)
    await orch.settle()
    assert "readiness of case" in caplog.text and "db down" in caplog.text
    await orch.tick(now + timedelta(seconds=1))
    assert (await the_case(repo)).status is CaseStatus.COLLECTING and cards.published_count == 0
    await orch.tick(now + timedelta(seconds=61))
    assert (await the_case(repo)).status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 1


async def test_a_client_error_is_swallowed(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    """assess lets anything but an API error or a timeout through."""
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [RuntimeError("boom"), final()]
    await orch.on_message(msg)
    await orch.settle()
    assert (await the_case(repo)).trace is None
    await orch.tick(now + timedelta(seconds=61))
    assert (await the_case(repo)).status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 1


async def test_log_line_has_no_message_text(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True)]
    await orch.on_message(msg)
    await orch.settle()
    case = await the_case(repo)
    ms = readiness(case)[0]["ms"]
    line = f"readiness case {case.id}: ready=True started=True failure=None ms={ms}"
    assert line in caplog.messages
    assert msg.text not in caplog.text and "вопрос задан" not in caplog.text


async def test_settle_with_a_timeout_cancels_a_hung_call(
    make_orch: MakeOrch, llm: ScriptedLlm, msg: InboundMessage, repo: Repo, now: datetime
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True)]
    llm.pause_at = 1
    await orch.on_message(msg)
    await llm.reached()
    (task,) = orch._readiness_tasks
    await asyncio.wait_for(orch.settle(timeout=0.05), 5)
    assert task.cancelled() and not orch._readiness_tasks
    case = await the_case(repo)
    assert case.trace is None and case.due_at == now + timedelta(seconds=60)
    assert llm.requests == []


async def test_settle_with_a_timeout_lets_a_quick_call_finish(
    make_orch: MakeOrch, llm: ScriptedLlm, msg: InboundMessage, repo: Repo, now: datetime
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True)]
    await orch.on_message(msg)
    await orch.settle(timeout=5)
    case = await the_case(repo)
    assert readiness(case)[0]["started"] is True and case.due_at == now


# Не клиент while a call is in flight


@pytest.mark.parametrize("deleted", [True, False], ids=["chat deleted", "case closed"])
async def test_not_customer_during_the_call_deletes_the_trace_again(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    tracer: RecordingTracer,
    clock: Clock,
    now: datetime,
    monkeypatch: pytest.MonkeyPatch,
    deleted: bool,
) -> None:
    """The span of the call reaches the tracer after Не клиент deleted the chat's traces."""
    orch = make_orch(readiness_model=HAIKU)
    llm.responses = [verdict(True)]
    llm.pause_at = 1
    await orch.on_message(msg)
    await llm.reached()
    case = await the_case(repo)
    if deleted:
        assert await orch.mark_not_customer(case.id) is None
    else:
        # mark_not_customer between closing the case and deleting the chat.
        assert await repo.close_not_customer(case.id) is not None
    before = list(tracer.deleted)
    record_readiness = repo.record_readiness
    recorded: list[int] = []

    async def spy(case_id: int, **kwargs: Any) -> bool:
        recorded.append(case_id)
        return await record_readiness(case_id, **kwargs)

    monkeypatch.setattr(repo, "record_readiness", spy)
    llm.release()
    await orch.settle()
    assert recorded == []
    assert await repo.get_state(PENDING_TRACE_DELETE) == [str(case.id)]
    assert await repo.get_counter(f"spend:{day_key(clock.t)}") == COST
    await orch.tick(now + timedelta(seconds=1))
    assert tracer.deleted == [*before, str(case.id)]
    assert await repo.get_state(PENDING_TRACE_DELETE) == []


async def test_a_deleted_chat_costs_no_call(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    tracer: RecordingTracer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Не клиент before the task has read the batch: nothing is left to assess."""
    orch = make_orch(readiness_model=HAIKU)
    load_batch = repo.load_batch
    reading = asyncio.Event()
    go = asyncio.Event()

    async def held(case_id: int, **kwargs: Any) -> Any:
        reading.set()
        await go.wait()
        return await load_batch(case_id, **kwargs)

    monkeypatch.setattr(repo, "load_batch", held)
    await orch.on_message(msg)
    await asyncio.wait_for(reading.wait(), 10)
    case = await the_case(repo)
    assert await orch.mark_not_customer(case.id) is None
    go.set()
    await orch.settle()
    assert llm.requests == [] and tracer.cases == []
    assert await repo.get_state(PENDING_TRACE_DELETE) is None


# The timer scenarios with the model on: a case has a trace before any draft


async def assessed(
    orch: Orchestrator, msg: InboundMessage, llm: ScriptedLlm, repo: Repo, ready: bool
) -> Case:
    """The message stored and its verdict recorded: the trace holds only the readiness list."""
    llm.responses = [*llm.responses[: len(llm.requests)], verdict(ready)]
    await orch.on_message(msg)
    await orch.settle()
    case = await repo.latest_case(msg.thread_id)
    assert case is not None and case.status is CaseStatus.COLLECTING
    assert case.trace is not None and list(case.trace) == ["readiness"]
    return case


@pytest.mark.parametrize("ready", [True, False])
async def test_a_strangers_quick_reply_card_keeps_not_customer(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
    ready: bool,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    await assessed(orch, make_msg("1", thread_id=STRANGER), llm, repo, ready)
    await orch.on_owner_reply(
        OwnerReply(Channel.TELEGRAM_DM, STRANGER, "привет", now + timedelta(seconds=5))
    )
    assert cards.last_view.status is CaseStatus.OWNER_REPLIED
    assert cards.last_view.can_answer and cards.last_view.is_new_chat


async def test_a_returning_chats_quick_reply_card_has_no_not_customer(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    first = await assessed(orch, msg, llm, repo, False)
    await orch.on_owner_reply(says("гляну", now + timedelta(seconds=10)))
    later = make_msg("2", 300, text="снова не работает", thread_id=THREAD)
    second = await assessed(orch, later, llm, repo, False)
    assert second.id != first.id
    await orch.on_owner_reply(says("сейчас", now + timedelta(seconds=310), 2))
    new_card = cards.published[-1][1]
    assert new_card.case_id == second.id and new_card.can_answer and not new_card.is_new_chat


async def test_answer_anyway_drafts_after_the_owners_reply(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    case = await assessed(orch, msg, llm, repo, True)
    await orch.on_owner_reply(says("привет, секунду", now + timedelta(seconds=10)))
    assert cards.last_view.can_answer
    llm.responses.append(final())
    assert await orch.answer_anyway(case.id) is None
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER
    assert stored.draft is not None and stored.draft["messages"] == ["здравствуйте"]
    assert stored.trace is not None and stored.trace["reopened"] is True
    assert models(llm) == [HAIKU, OPUS]
    assert cards.published_count == 1 and cards.last_view.can_send


async def test_not_customer_of_a_case_with_only_a_verdict(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    msg: InboundMessage,
    repo: Repo,
    tracer: RecordingTracer,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU)
    case = await assessed(orch, msg, llm, repo, False)
    assert [(c, kind) for c, kind, _ in tracer.cases] == [(str(case.id), "readiness")]
    assert await orch.mark_not_customer(case.id) is None
    assert tracer.deleted == [str(case.id)]
    assert THREAD in await repo.excluded_thread_ids() and await repo.get(case.id) is None
    await orch.tick(now + timedelta(seconds=61))
    assert models(llm) == [HAIKU] and await repo.get_state(PENDING_TRACE_DELETE) is None


async def test_the_gate_stops_an_early_started_new_chat(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(readiness_model=HAIKU, gate_model=HAIKU)
    chat = make_msg("1", text="когда в кино?", thread_id=STRANGER)
    case = await assessed(orch, chat, llm, repo, True)
    llm.responses.append(about_service(False))
    await orch.tick(now + timedelta(seconds=1))
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER
    assert stored.draft is not None and stored.draft["gated"] is True
    assert stored.trace is not None and stored.trace["gate"] == "stopped"
    assert [e["started"] for e in readiness(stored)] == [True]
    view = cards.last_view
    assert view.gated and view.is_new_chat and not view.can_send
    assert view.status_line == GATED_LINE
    buttons = [b.text for row in render_card(view)[1].inline_keyboard for b in row]
    assert "Всё же ответить" in buttons and "Не клиент" in buttons
    llm.responses.append(final())
    assert await orch.answer_anyway(case.id) is None
    assert models(llm) == [HAIKU, HAIKU, OPUS] and cards.last_view.can_send
    stored = await repo.get(case.id)
    assert stored is not None and [e["started"] for e in readiness(stored)] == [True]
