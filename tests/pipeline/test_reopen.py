import asyncio
import json
from datetime import datetime, timedelta

from support_agent.cards.render import draft_rev
from support_agent.db.repo import Case, Repo
from support_agent.domain import CaseStatus, Channel, InboundMessage, OwnerReply
from support_agent.pipeline.orchestrator import (
    ANSWER_REJECTED,
    ANSWER_RUNNING,
    GATE_OVERRIDE,
    PENDING_REDUCTIONS,
    REOPEN_BUSY,
    REOPEN_LINE,
    REOPEN_STALE,
    Orchestrator,
)
from tests.db.conftest import MakeMsg
from tests.pipeline.conftest import THREAD, FakeCards, MakeOrch, ScriptedLlm


def says(text: str, at: datetime, n: int = 1) -> OwnerReply:
    return OwnerReply(Channel.TELEGRAM_DM, THREAD, text, at, external_id=f"own-{n}")


async def quick_reply(orch: Orchestrator, msg: InboundMessage, repo: Repo, now: datetime) -> Case:
    """The owner answers before any draft: the case closes while still collecting."""
    await orch.on_message(msg)
    await orch.on_owner_reply(says("привет, секунду", now + timedelta(seconds=10)))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    return case


async def test_a_quick_reply_leaves_a_short_card_with_the_button(
    orch: Orchestrator, msg: InboundMessage, repo: Repo, cards: FakeCards, now: datetime
) -> None:
    case = await quick_reply(orch, msg, repo, now)
    assert cards.published_count == 1
    view = cards.last_view
    assert view.case_id == case.id and view.status is CaseStatus.OWNER_REPLIED
    assert view.can_answer and view.messages == []
    stored = await repo.get(case.id)
    assert stored is not None and stored.card_message_id is not None


async def test_answer_anyway_drafts_after_the_owners_reply(
    orch: Orchestrator,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    llm: ScriptedLlm,
    now: datetime,
) -> None:
    case = await quick_reply(orch, msg, repo, now)
    assert await repo.count_eval_candidates() == 1
    acked: list[bool] = []

    async def ack() -> None:
        acked.append(True)

    assert await orch.answer_anyway(case.id, ack) is None
    assert acked == [True]
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER
    assert stored.draft is not None and stored.draft["messages"] == ["здравствуйте"]
    assert await repo.count_eval_candidates() == 0
    assert REOPEN_LINE in [v.status_line for v in cards.views]
    assert cards.published_count == 1 and cards.last_view.can_send
    request = json.dumps(llm.requests[-1]["messages"], ensure_ascii=False)
    assert request.index("не работает впн") < request.index("привет, секунду")


async def test_owner_reply_after_answer_anyway_closes_again(
    orch: Orchestrator, msg: InboundMessage, repo: Repo, cards: FakeCards, now: datetime
) -> None:
    case = await quick_reply(orch, msg, repo, now)
    await orch.answer_anyway(case.id)
    await orch.on_owner_reply(says("всё, починил", now + timedelta(seconds=200), 2))
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.OWNER_REPLIED
    (candidate,) = await repo.eval_candidates()
    assert candidate["reference_text"] == "всё, починил"
    assert cards.last_view.can_answer and cards.last_view.messages == ["здравствуйте"]


async def test_dismissed_card_can_get_a_draft(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, cards: FakeCards
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    assert cards.last_view.can_answer
    assert await orch.answer_anyway(awaiting_case.id) is None
    stored = await repo.get(awaiting_case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER


async def test_sent_card_offers_nothing(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, cards: FakeCards
) -> None:
    await orch.send_case(awaiting_case.id, draft_rev(["здравствуйте"]))
    stored = await repo.get(awaiting_case.id)
    assert stored is not None and stored.status is CaseStatus.SENT
    assert not cards.last_view.can_answer
    assert await orch.answer_anyway(awaiting_case.id) == ANSWER_REJECTED


async def test_a_newer_case_takes_the_button_away(
    orch: Orchestrator,
    msg: InboundMessage,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    llm: ScriptedLlm,
    now: datetime,
) -> None:
    old = await quick_reply(orch, msg, repo, now)
    await orch.on_message(make_msg("2", 30, text="а ещё вопрос", thread_id=THREAD))
    # Before the newer case has a card, the old button answers with a note.
    calls = len(llm.requests)
    assert await orch.answer_anyway(old.id) == REOPEN_STALE
    assert len(llm.requests) == calls
    assert not cards.last_view.can_answer and cards.last_view.case_id == old.id
    await orch.tick(now + timedelta(seconds=91))
    newer = await repo.latest_case(THREAD)
    assert newer is not None and newer.id != old.id and newer.card_message_id is not None
    stored = await repo.get(old.id)
    assert stored is not None and stored.status is CaseStatus.OWNER_REPLIED


async def test_the_previous_card_loses_the_button_when_a_newer_card_appears(
    orch: Orchestrator,
    msg: InboundMessage,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    old = await quick_reply(orch, msg, repo, now)
    await orch.on_message(make_msg("2", 30, text="а ещё вопрос", thread_id=THREAD))
    await orch.tick(now + timedelta(seconds=91))
    old_views = [v for v in cards.views if v.case_id == old.id]
    assert old_views[0].can_answer and not old_views[-1].can_answer


async def test_reopen_waits_for_the_draft_the_reply_cut_off(
    orch: Orchestrator,
    msg: InboundMessage,
    repo: Repo,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_silence: datetime,
    now: datetime,
) -> None:
    llm.pause_at = 1
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await llm.reached()
    await orch.on_owner_reply(says("секунду", now + timedelta(seconds=70)))
    case = await repo.latest_case(THREAD)
    assert case is not None and cards.last_view.can_answer
    assert await orch.answer_anyway(case.id) == REOPEN_BUSY
    llm.release()
    await task
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.OWNER_REPLIED and stored.draft is None
    assert await orch.answer_anyway(case.id) is None
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER
    request = json.dumps(llm.requests[-1]["messages"], ensure_ascii=False)
    assert "секунду" in request


async def test_a_second_tap_while_the_reopened_draft_runs(
    orch: Orchestrator, msg: InboundMessage, repo: Repo, llm: ScriptedLlm, now: datetime
) -> None:
    case = await quick_reply(orch, msg, repo, now)
    llm.pause_at = 1
    task = asyncio.create_task(orch.answer_anyway(case.id))
    await llm.reached()
    assert await orch.answer_anyway(case.id) == ANSWER_RUNNING
    llm.release()
    assert await task is None


async def test_reopen_marks_the_trace_and_clears_the_override(
    orch: Orchestrator,
    awaiting_case: Case,
    repo: Repo,
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    assert await orch.answer_anyway(awaiting_case.id) is None
    stored = await repo.get(awaiting_case.id)
    assert stored is not None and stored.trace is not None
    assert stored.trace["reopened"] is True
    assert await repo.get_state(GATE_OVERRIDE) == {}


async def test_a_strangers_quick_reply_card_keeps_not_customer(
    orch: Orchestrator, make_msg: MakeMsg, repo: Repo, cards: FakeCards, now: datetime
) -> None:
    await orch.on_message(make_msg("1", thread_id="1001"))
    await orch.on_owner_reply(
        OwnerReply(Channel.TELEGRAM_DM, "1001", "привет", now + timedelta(seconds=5))
    )
    assert cards.last_view.can_answer and cards.last_view.is_new_chat


async def test_a_returning_chats_quick_reply_card_has_no_not_customer(
    orch: Orchestrator,
    awaiting_case: Case,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    await orch.on_message(make_msg("2", 300, text="снова не работает", thread_id=THREAD))
    await orch.on_owner_reply(says("гляну", now + timedelta(seconds=310), 5))
    # The last view is the old card losing its button; the new card is the last published.
    new_card = cards.published[-1][1]
    assert new_card.can_answer and not new_card.is_new_chat


async def test_a_failed_not_customer_reduction_survives_a_restart(
    make_orch: MakeOrch, msg: InboundMessage, repo: Repo, cards: FakeCards, now: datetime
) -> None:
    orch = make_orch()
    case = await quick_reply(orch, msg, repo, now)
    card = (await repo.get(case.id)).card_message_id  # type: ignore[union-attr]
    assert await orch.confirm_not_customer(case.id) is None
    cards.fail_update = 1
    assert await orch.mark_not_customer(case.id) is None
    assert str(card) in (await repo.get_state(PENDING_REDUCTIONS) or {})
    restarted = make_orch()
    await restarted.recover()
    await restarted.tick(now + timedelta(seconds=30))
    assert cards.updates[-1][0] == card
    reduced = cards.updates[-1][1]
    assert reduced.status is CaseStatus.NOT_CUSTOMER and reduced.messages == []
    assert await repo.get_state(PENDING_REDUCTIONS) == {}
