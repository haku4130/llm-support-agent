import json
from datetime import datetime, timedelta
from decimal import Decimal

import anthropic
import httpx2
from anthropic.types.beta import BetaMessage

from support_agent.cards.render import STALE_CARD
from support_agent.db.repo import Repo
from support_agent.domain import CaseStatus, Channel, OwnerReply
from support_agent.pipeline.orchestrator import (
    ANSWER_QUEUED,
    ANSWER_REJECTED,
    GATE_OVERRIDE,
    GATED_LINE,
    Orchestrator,
)
from support_agent.weeks import day_key
from tests.agent.fakes import final, message
from tests.db.conftest import MakeMsg
from tests.pipeline.conftest import THREAD, FakeCards, MakeOrch, ScriptedLlm

HAIKU = "claude-haiku-5-5"
STRANGER = "1001"
# 1000 input and 100 output tokens at $0.10 / $0.50 per 1M.
GATE_COST = Decimal("0.00015")


def verdict(about: bool) -> BetaMessage:
    text = json.dumps({"about_service": about, "reason": "личная переписка"}, ensure_ascii=False)
    return message(
        [{"type": "text", "text": text}],
        "end_turn",
        HAIKU,
        usage={"input_tokens": 1000, "output_tokens": 100},
    )


def models(llm: ScriptedLlm) -> list[str]:
    return [r["model"] for r in llm.requests]


async def stopped_case(
    orch: Orchestrator, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> int:
    llm.responses = [verdict(False)]
    await orch.on_message(make_msg("1", text="когда в кино?", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    case = await repo.latest_case(STRANGER)
    assert case is not None
    return case.id


async def test_no_stops_the_draft(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    assert models(llm) == [HAIKU]
    case = await repo.get(case_id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert case.draft is not None and case.draft["gated"] is True and case.draft["messages"] == []
    assert case.draft["failure"] is None
    assert case.trace is not None and case.trace["gate"] == "stopped"
    assert case.trace["cost_usd"] == str(GATE_COST) and case.trace["model"] == HAIKU
    view = cards.last_view
    assert view.gated and view.is_new_chat and not view.can_send
    assert view.status_line == GATED_LINE
    assert view.investigation == ["фильтр нового чата: личная переписка"]
    assert await repo.get_counter(f"spend:{day_key(now + timedelta(seconds=61))}") == GATE_COST


async def test_yes_drafts_as_usual(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    llm.responses = [verdict(True), final()]
    await orch.on_message(make_msg("1", text="не работает впн", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    assert models(llm) == [HAIKU, "claude-opus-5-5"]
    case = await repo.latest_case(STRANGER)
    assert case is not None and case.trace is not None and case.draft is not None
    assert case.trace["gate"] == "passed" and "gated" not in case.draft
    assert Decimal(case.trace["cost_usd"]) > GATE_COST


async def test_filter_error_drafts_as_usual(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.invalid"))
    llm.responses = [error, final()]
    await orch.on_message(make_msg("1", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    case = await repo.latest_case(STRANGER)
    assert case is not None and case.trace is not None
    assert case.trace["gate"] == "error:api_error:APIConnectionError"
    assert case.status is CaseStatus.AWAITING_OWNER and case.draft is not None
    assert case.draft["messages"] == ["здравствуйте"]


async def test_answer_anyway_drafts_without_the_filter(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    llm.responses.append(final())
    acked: list[bool] = []

    async def ack() -> None:
        acked.append(True)

    assert await orch.answer_anyway(case_id, ack) is None
    assert acked == [True] and models(llm) == [HAIKU, "claude-opus-5-5"]
    case = await repo.get(case_id)
    assert case is not None and case.trace is not None and case.draft is not None
    assert case.trace["gate"] == "override" and "gated" not in case.draft
    assert await repo.get_state(GATE_OVERRIDE) == {}
    assert cards.last_view.gated is False and cards.last_view.can_send is True


async def test_answer_anyway_after_dismissing_a_stopped_case_skips_the_filter(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    await orch.dismiss_case(case_id)
    llm.responses.append(final())
    assert await orch.answer_anyway(case_id) is None
    assert models(llm) == [HAIKU, "claude-opus-5-5"]
    case = await repo.get(case_id)
    assert case is not None and case.trace is not None and case.trace["gate"] == "override"


async def test_answer_anyway_on_a_not_customer_case_is_refused(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    assert await orch.confirm_not_customer(case_id) is None
    assert await orch.mark_not_customer(case_id) is None
    assert await orch.answer_anyway(case_id) == ANSWER_REJECTED
    assert models(llm) == [HAIKU]


async def test_answer_anyway_while_collecting_waits_for_the_draft(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    await orch.on_message(make_msg("2", 100, text="ну так что?", thread_id=STRANGER))
    case = await repo.get(case_id)
    assert case is not None and case.status is CaseStatus.COLLECTING
    assert await orch.answer_anyway(case_id) == ANSWER_QUEUED
    llm.responses.append(final())
    await orch.tick(now + timedelta(seconds=161))
    assert models(llm) == [HAIKU, "claude-opus-5-5"]
    case = await repo.get(case_id)
    assert case is not None and case.trace is not None and case.trace["gate"] == "override"


async def test_remark_skips_the_filter(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    llm.responses.append(final())
    await orch.draft_case(case_id, remark="это клиент, ответь")
    assert models(llm) == [HAIKU, "claude-opus-5-5"]
    case = await repo.get(case_id)
    assert case is not None and case.trace is not None and case.trace["gate"] == "remark"


async def test_a_passed_case_is_not_filtered_again(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    llm.responses = [verdict(True), final(), final()]
    await orch.on_message(make_msg("1", text="не работает впн", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    await orch.on_message(make_msg("2", 100, text="и на телефоне", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=161))
    assert models(llm) == [HAIKU, "claude-opus-5-5", "claude-opus-5-5"]


async def test_a_stopped_case_is_filtered_again(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    await stopped_case(orch, llm, make_msg, repo, now)
    llm.responses += [verdict(True), final()]
    await orch.on_message(make_msg("2", 100, text="а впн у вас купить можно?", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=161))
    assert models(llm) == [HAIKU, HAIKU, "claude-opus-5-5"]


async def test_a_customer_with_an_account_is_not_filtered(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    await orch.on_message(make_msg("1", thread_id=THREAD))
    await orch.tick(now + timedelta(seconds=61))
    assert models(llm) == ["claude-opus-5-5"]


async def test_no_filter_without_a_model(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model="")
    await orch.on_message(make_msg("1", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    assert models(llm) == ["claude-opus-5-5"]
    case = await repo.latest_case(STRANGER)
    assert case is not None and case.trace is not None and "gate" not in case.trace


async def test_a_second_tap_keeps_the_real_draft(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    llm.responses.append(final())
    assert await orch.answer_anyway(case_id) is None
    assert await orch.answer_anyway(case_id) == STALE_CARD
    assert models(llm) == [HAIKU, "claude-opus-5-5"]
    assert await repo.get_state(GATE_OVERRIDE) == {}
    case = await repo.get(case_id)
    assert (
        case is not None and case.draft is not None and case.draft["messages"] == ["здравствуйте"]
    )


async def test_owner_reply_to_a_stopped_case_is_no_eval_candidate(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    await orch.on_owner_reply(
        OwnerReply(Channel.TELEGRAM_DM, STRANGER, "да, иду", now + timedelta(seconds=100))
    )
    case = await repo.get(case_id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert await repo.count_eval_candidates() == 0


async def test_not_customer_drops_the_override(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    case_id = await stopped_case(orch, llm, make_msg, repo, now)
    await orch.on_message(make_msg("2", 100, text="ну так что?", thread_id=STRANGER))
    assert await orch.answer_anyway(case_id) == ANSWER_QUEUED
    assert await repo.get_state(GATE_OVERRIDE) == {str(case_id): 1}
    assert await orch.mark_not_customer(case_id) is None
    assert await repo.get_state(GATE_OVERRIDE) == {}


async def test_a_failed_open_case_is_not_filtered_again(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.invalid"))
    llm.responses = [error, final(), final()]
    await orch.on_message(make_msg("1", text="не работает впн", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    await orch.on_message(make_msg("2", 100, text="ок, спасибо", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=161))
    assert models(llm) == [HAIKU, "claude-opus-5-5", "claude-opus-5-5"]


async def test_a_failed_draft_keeps_the_filter_verdict(
    make_orch: MakeOrch,
    llm: ScriptedLlm,
    make_msg: MakeMsg,
    repo: Repo,
    cards: FakeCards,
    now: datetime,
) -> None:
    orch = make_orch(gate_model=HAIKU)
    llm.responses = [verdict(True), final(), RuntimeError("boom")]
    await orch.on_message(make_msg("1", text="не работает впн", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=61))
    await orch.on_message(make_msg("2", 100, text="и на телефоне", thread_id=STRANGER))
    await orch.tick(now + timedelta(seconds=161))
    case = await repo.latest_case(STRANGER)
    assert case is not None and case.draft is not None
    assert case.draft["failure"] == "internal_error:RuntimeError"
    assert case.trace == {"gate": "passed", "is_new_chat": True}
    assert cards.last_view.is_new_chat is True


async def test_a_stopped_case_has_no_weekly_latency(
    make_orch: MakeOrch, llm: ScriptedLlm, make_msg: MakeMsg, repo: Repo, now: datetime
) -> None:
    orch = make_orch(gate_model=HAIKU)
    await stopped_case(orch, llm, make_msg, repo, now)
    stats = await repo.weekly_stats(now - timedelta(days=1), now + timedelta(days=1))
    assert stats.cases == 1 and stats.median_latency_s is None
