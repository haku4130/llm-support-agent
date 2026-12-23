import asyncio
import contextlib
import inspect
import json
from datetime import datetime, timedelta
from typing import Any

import pytest

from support_agent.cards.render import draft_rev, render_card
from support_agent.data.gateway import DataUnavailable
from support_agent.db.repo import Case, Repo
from support_agent.domain import CaseStatus, Channel, Direction, InboundMessage, OwnerReply
from support_agent.pipeline.orchestrator import Orchestrator
from tests.agent.fakes import RecordingTracer, final
from tests.db.conftest import FOLLOWUP, MakeMsg
from tests.pipeline.conftest import (
    THREAD,
    Clock,
    FakeAdapter,
    FakeCards,
    MakeOrch,
    ScriptedLlm,
    rev_of,
)
from tests.tools.conftest import FakeGateway

PLACEHOLDER = "{{subscription_link}}"


async def awaiting(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    at: datetime,
    llm: ScriptedLlm,
    **draft: Any,
) -> Case:
    if draft:
        llm.responses[len(llm.requests)] = final(**draft)
        llm.responses[len(llm.requests) + 1] = final(**draft)
    await orch.on_message(msg)
    await orch.tick(at)
    case = await repo.latest_case(msg.thread_id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    return case


@pytest.fixture
async def three_msg_case(
    orch: Orchestrator, repo: Repo, msg: InboundMessage, after_silence: datetime, llm: ScriptedLlm
) -> Case:
    return await awaiting(orch, repo, msg, after_silence, llm, messages=["1", "2", "3"])


@pytest.fixture
async def case_with_placeholder(
    orch: Orchestrator, repo: Repo, msg: InboundMessage, after_silence: datetime, llm: ScriptedLlm
) -> Case:
    return await awaiting(orch, repo, msg, after_silence, llm, messages=[PLACEHOLDER])


@pytest.fixture
async def foreign_case(repo: Repo, msg: InboundMessage, after_silence: datetime) -> Case:
    """A draft that wants the link while the case looked at someone else's subscription."""
    await repo.add_inbound(msg)
    (case,) = await repo.claim_due(after_silence, 10)
    draft = {
        "investigation": ["ссылка клиента ведёт на чужую подписку"],
        "messages": [f"ваша ссылка: {PLACEHOLDER}"],
        "needs_owner_action": None,
        "suspected_injection": False,
        "kb_suggestion": None,
        "failure": None,
    }
    return await repo.set_draft(case.id, draft, [], {"foreign_lookup": True}, None)


# basics


async def test_double_tap_sends_once(
    orch: Orchestrator, awaiting_case: Case, adapter: FakeAdapter
) -> None:
    await asyncio.gather(
        orch.send_case(awaiting_case.id, rev_of(awaiting_case)),
        orch.send_case(awaiting_case.id, rev_of(awaiting_case)),
    )
    assert adapter.sends == 1


async def test_partial_send_retry_sends_only_the_rest(
    orch: Orchestrator, three_msg_case: Case, adapter: FakeAdapter, cards: FakeCards
) -> None:
    adapter.fail_after = 2
    await orch.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert "отправлено 2 из 3" in (cards.last_view.status_line or "")
    adapter.fail_after = None
    await orch.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert adapter.sent_texts == ["1", "2", "3"]


async def test_subscription_link_filled_at_send(
    orch: Orchestrator, case_with_placeholder: Case, adapter: FakeAdapter
) -> None:
    await orch.send_case(case_with_placeholder.id, rev_of(case_with_placeholder))
    assert adapter.sent_texts == ["https://links.acmevpn.example/own-short"]


async def test_not_customer_excludes_chat(
    orch: Orchestrator, awaiting_case: Case, repo: Repo
) -> None:
    await orch.mark_not_customer(awaiting_case.id)
    assert await repo.count_messages(awaiting_case.thread_id) == 0


# send


async def test_partial_send_keeps_the_button_and_the_case_open(
    orch: Orchestrator, three_msg_case: Case, adapter: FakeAdapter, cards: FakeCards, repo: Repo
) -> None:
    adapter.fail_after = 2
    await orch.send_case(three_msg_case.id, rev_of(three_msg_case))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert (case.sent_count, case.sending) == (2, False)
    assert cards.last_view.status_line == "отправлено 2 из 3: FloodWait 30s"
    assert cards.last_view.can_send is True
    assert "Отправить" in [
        b.text for row in render_card(cards.last_view)[1].inline_keyboard for b in row
    ]


async def test_full_send_closes_card_and_schedules_followup(
    orch: Orchestrator,
    three_msg_case: Case,
    adapter: FakeAdapter,
    cards: FakeCards,
    repo: Repo,
    clock: Clock,
) -> None:
    await orch.send_case(three_msg_case.id, rev_of(three_msg_case))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.SENT and case.sent_count == 3
    assert case.due_at == clock.t + FOLLOWUP
    assert adapter.threads == [THREAD]
    assert cards.updates[-1][0] == 101
    assert cards.last_view.status is CaseStatus.SENT
    assert render_card(cards.last_view)[1].inline_keyboard == []


async def test_adapter_error_mid_send_then_retry_sends_the_rest(
    orch: Orchestrator, three_msg_case: Case, adapter: FakeAdapter, cards: FakeCards, repo: Repo
) -> None:
    adapter.raise_after = 2
    await orch.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert cards.last_view.status_line == "отправлено 2 из 3: connection lost"
    case = await repo.get(three_msg_case.id)
    assert case is not None and not case.sending and case.sent_count == 2
    adapter.raise_after = None
    await orch.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert adapter.sent_texts == ["1", "2", "3"]


async def test_crash_after_part_two_then_recover_sends_only_part_three(
    orch: Orchestrator,
    make_orch: MakeOrch,
    three_msg_case: Case,
    adapter: FakeAdapter,
    repo: Repo,
) -> None:
    adapter.hang_after = 2
    task = asyncio.create_task(orch.send_case(three_msg_case.id, rev_of(three_msg_case)))
    await asyncio.wait_for(adapter.hanging.wait(), 10)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.sending and case.sent_count == 2
    adapter.hang_after = None
    restarted = make_orch()
    await restarted.recover()
    await restarted.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert adapter.sent_texts == ["1", "2", "3"]
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.SENT


async def crash_mid_send(repo: Repo, case: Case, recorded: int) -> None:
    """A send that delivered more parts than it recorded before the process died."""
    assert await repo.begin_send(case.id) is not None
    templates = (case.draft or {})["messages"]
    for index in range(recorded):
        await repo.record_sent_part(
            case.id, index, templates[index], f"ext-{index}", case.updated_at
        )


def caught_up(text: str, at: datetime, external_id: str) -> OwnerReply:
    return OwnerReply(Channel.TELEGRAM_DM, THREAD, text, at, external_id=external_id)


async def test_caught_up_own_part_after_a_crash_is_recorded_not_an_owner_reply(
    make_orch: MakeOrch, three_msg_case: Case, adapter: FakeAdapter, repo: Repo, now: datetime
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=1)
    restarted = make_orch()
    await restarted.recover()
    await restarted.on_owner_reply(caught_up(" 2\n", now + timedelta(seconds=70), "tg-2"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER and case.sent_count == 2
    assert await repo.eval_candidates() == []
    await restarted.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert adapter.sent_texts == ["3"]
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.SENT


async def test_every_part_caught_up_completes_the_send(
    make_orch: MakeOrch, three_msg_case: Case, repo: Repo, now: datetime, cards: FakeCards
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=1)
    restarted = make_orch()
    await restarted.recover()
    for n in ("2", "3"):
        await restarted.on_owner_reply(caught_up(n, now + timedelta(seconds=70), f"tg-{n}"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.SENT and case.sent_count == 3
    assert cards.last_view.status is CaseStatus.SENT
    assert await repo.count_messages(THREAD) == 4


async def test_a_caught_up_later_part_alone_leaves_the_earlier_parts_unsent(
    make_orch: MakeOrch, three_msg_case: Case, adapter: FakeAdapter, repo: Repo, now: datetime
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=0)
    restarted = make_orch()
    await restarted.recover()
    await restarted.on_owner_reply(caught_up("3", now + timedelta(seconds=70), "tg-3"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert case.sent_count == 0 and case.delivered_parts == (2,)
    await restarted.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert adapter.sent_texts == ["1", "2"]
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.SENT and case.sent_count == 3


async def test_caught_up_parts_out_of_order_complete_the_send_with_the_last_one(
    make_orch: MakeOrch, three_msg_case: Case, repo: Repo, now: datetime, cards: FakeCards
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=0)
    restarted = make_orch()
    await restarted.recover()
    for n, sent_count in (("3", 0), ("1", 1)):
        await restarted.on_owner_reply(caught_up(n, now + timedelta(seconds=70), f"tg-{n}"))
        case = await repo.get(three_msg_case.id)
        assert case is not None and case.status is CaseStatus.AWAITING_OWNER
        assert case.sent_count == sent_count
    await restarted.on_owner_reply(caught_up("2", now + timedelta(seconds=70), "tg-2"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.SENT and case.sent_count == 3
    assert cards.last_view.status is CaseStatus.SENT


async def test_a_partial_send_card_counts_every_delivered_part(
    make_orch: MakeOrch,
    three_msg_case: Case,
    adapter: FakeAdapter,
    repo: Repo,
    now: datetime,
    cards: FakeCards,
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=0)
    restarted = make_orch()
    await restarted.recover()
    await restarted.on_owner_reply(caught_up("3", now + timedelta(seconds=70), "tg-3"))
    # Two delivered in all, the caught-up one included.
    adapter.fail_after = 2
    await restarted.send_case(three_msg_case.id, rev_of(three_msg_case))
    assert adapter.sent_texts == ["1"]
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.delivered_parts == (0, 2) and case.sent_count == 1
    assert cards.last_view.status_line == "отправлено 2 из 3: FloodWait 30s"


async def test_an_echo_of_a_collecting_cases_old_draft_is_an_owner_reply(
    orch: Orchestrator,
    three_msg_case: Case,
    later_msg: InboundMessage,
    repo: Repo,
    now: datetime,
) -> None:
    await orch.on_message(later_msg)
    collecting = await repo.get(three_msg_case.id)
    assert collecting is not None and collecting.status is CaseStatus.COLLECTING
    await orch.on_owner_reply(caught_up("1", now + timedelta(seconds=100), "tg-1"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert case.delivered_parts == () and case.sent_count == 0


async def test_a_caught_up_part_of_a_restarted_send_reopened_by_the_customer_is_recorded(
    make_orch: MakeOrch,
    three_msg_case: Case,
    make_msg: MakeMsg,
    repo: Repo,
    now: datetime,
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=0)
    await repo.add_inbound(make_msg("9", 65, text="ну что?", thread_id=THREAD))
    restarted = make_orch()
    await restarted.recover()
    reopened = await repo.get(three_msg_case.id)
    assert reopened is not None and reopened.status is CaseStatus.COLLECTING
    await restarted.on_owner_reply(caught_up("1", now + timedelta(seconds=70), "tg-1"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.COLLECTING
    assert case.sent_count == 1 and await repo.eval_candidates() == []


async def test_caught_up_part_with_the_link_stores_the_template(
    make_orch: MakeOrch, case_with_placeholder: Case, repo: Repo, now: datetime
) -> None:
    await crash_mid_send(repo, case_with_placeholder, recorded=0)
    restarted = make_orch()
    await restarted.recover()
    link = "https://links.acmevpn.example/own-short"
    await restarted.on_owner_reply(caught_up(link, now + timedelta(seconds=70), "tg-1"))
    case = await repo.get(case_with_placeholder.id)
    assert case is not None and case.status is CaseStatus.SENT
    history = await repo.load_history(case.id)
    assert [m.text for m in history if m.direction is Direction.OUTBOUND] == [PLACEHOLDER]


async def test_other_text_mid_send_is_still_an_owner_reply(
    make_orch: MakeOrch, three_msg_case: Case, repo: Repo, now: datetime
) -> None:
    await crash_mid_send(repo, three_msg_case, recorded=1)
    restarted = make_orch()
    await restarted.recover()
    await restarted.on_owner_reply(caught_up("сам отвечу", now + timedelta(seconds=70), "tg-9"))
    case = await repo.get(three_msg_case.id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED


async def test_sent_parts_store_the_template_not_the_link(
    orch: Orchestrator, case_with_placeholder: Case, repo: Repo
) -> None:
    await orch.send_case(case_with_placeholder.id, rev_of(case_with_placeholder))
    history = await repo.load_history(case_with_placeholder.id)
    assert [m.text for m in history if m.direction is Direction.OUTBOUND] == [PLACEHOLDER]


async def test_stale_send_on_blocked_draft_sends_nothing(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    after_silence: datetime,
    llm: ScriptedLlm,
    adapter: FakeAdapter,
    cards: FakeCards,
) -> None:
    case = await awaiting(orch, repo, msg, after_silence, llm, messages=["пишите на a@b.com"])
    assert cards.last_view.can_send is False
    await orch.send_case(case.id, rev_of(case))
    assert adapter.sends == 0
    assert (cards.last_view.status_line or "").startswith("отправка невозможна: ")
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER
    assert not stored.sending and stored.sent_count == 0


async def test_stale_send_on_failed_draft_sends_nothing(
    orch: Orchestrator, repo: Repo, awaiting_case: Case, adapter: FakeAdapter, cards: FakeCards
) -> None:
    draft = {**(awaiting_case.draft or {}), "failure": "refusal"}
    await repo.begin_redraft(awaiting_case.id)
    await repo.set_draft(awaiting_case.id, draft, [], {}, None)
    await orch.send_case(awaiting_case.id, rev_of(awaiting_case))
    assert adapter.sends == 0
    assert (cards.last_view.status_line or "").startswith("отправка невозможна: ")


async def test_foreign_subscription_with_placeholder_refuses(
    orch: Orchestrator, foreign_case: Case, adapter: FakeAdapter, cards: FakeCards, repo: Repo
) -> None:
    view = orch.view(foreign_case)
    assert view.can_send is False
    assert [f.rule for f in view.findings] == ["foreign_link"]
    await orch.send_case(foreign_case.id, rev_of(foreign_case))
    assert adapter.sends == 0
    assert "чуж" in (cards.last_view.status_line or "")
    stored = await repo.get(foreign_case.id)
    assert stored is not None and not stored.sending


async def test_unresolvable_link_refuses(
    orch: Orchestrator,
    case_with_placeholder: Case,
    adapter: FakeAdapter,
    cards: FakeCards,
    gateway: FakeGateway,
) -> None:
    gateway.fail_with = DataUnavailable("bot")
    await orch.send_case(case_with_placeholder.id, rev_of(case_with_placeholder))
    assert adapter.sends == 0
    assert (cards.last_view.status_line or "").startswith("отправка невозможна: ")


async def test_link_is_resolved_again_at_send(
    orch: Orchestrator, case_with_placeholder: Case, adapter: FakeAdapter, gateway: FakeGateway
) -> None:
    gateway.subscriptions[111][1]["link_id"] = "own-new"
    await orch.send_case(case_with_placeholder.id, rev_of(case_with_placeholder))
    assert adapter.sent_texts == ["https://links.acmevpn.example/own-new"]


async def test_no_adapter_refuses(
    make_orch: MakeOrch, repo: Repo, msg: InboundMessage, after_silence: datetime, cards: FakeCards
) -> None:
    orch = make_orch(adapter=None)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None
    await orch.send_case(case.id, rev_of(case))
    assert (cards.last_view.status_line or "").startswith("отправка невозможна: ")
    stored = await repo.get(case.id)
    assert stored is not None and not stored.sending


async def test_send_of_a_closed_case_does_nothing(
    orch: Orchestrator, awaiting_case: Case, adapter: FakeAdapter
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    await orch.send_case(awaiting_case.id, rev_of(awaiting_case))
    assert adapter.sends == 0


async def test_stale_tap_after_a_redraft_sends_nothing(
    orch: Orchestrator,
    awaiting_case: Case,
    adapter: FakeAdapter,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
) -> None:
    seen = draft_rev(cards.last_view.messages)
    llm.responses[1] = final(messages=["другой ответ"])
    await orch.draft_case(awaiting_case.id, remark="иначе")
    await orch.send_case(awaiting_case.id, seen)
    assert adapter.sends == 0
    assert (
        cards.last_view.status_line == "отправка невозможна: черновик изменился, проверьте карточку"
    )
    assert cards.last_view.messages == ["другой ответ"] and cards.last_view.can_send
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER and not case.sending
    await orch.send_case(awaiting_case.id, draft_rev(cards.last_view.messages))
    assert adapter.sent_texts == ["другой ответ"]


async def test_matching_tap_sends(
    orch: Orchestrator, awaiting_case: Case, adapter: FakeAdapter, cards: FakeCards
) -> None:
    await orch.send_case(awaiting_case.id, draft_rev(cards.last_view.messages))
    assert adapter.sent_texts == ["здравствуйте"]


async def test_link_already_sent_needs_no_lookup_on_retry(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    after_silence: datetime,
    llm: ScriptedLlm,
    adapter: FakeAdapter,
    gateway: FakeGateway,
) -> None:
    case = await awaiting(orch, repo, msg, after_silence, llm, messages=[PLACEHOLDER, "2"])
    adapter.fail_after = 1
    await orch.send_case(case.id, rev_of(case))
    adapter.fail_after = None
    gateway.fail_with = DataUnavailable("bot")
    await orch.send_case(case.id, rev_of(case))
    assert adapter.sent_texts == ["https://links.acmevpn.example/own-short", "2"]


async def test_error_before_sending_is_a_refusal(
    orch: Orchestrator,
    case_with_placeholder: Case,
    adapter: FakeAdapter,
    cards: FakeCards,
    gateway: FakeGateway,
    repo: Repo,
) -> None:
    async def broken(telegram_id: int) -> list[Any]:
        raise RuntimeError("bot db timeout")

    gateway.customer_by_telegram = broken  # type: ignore[method-assign]
    await orch.send_case(case_with_placeholder.id, rev_of(case_with_placeholder))
    assert adapter.sends == 0
    assert cards.last_view.status_line == "отправка невозможна: bot db timeout"
    case = await repo.get(case_with_placeholder.id)
    assert case is not None and not case.sending


# eval candidates


async def test_send_after_remarks_adds_eval_candidate(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, llm: ScriptedLlm
) -> None:
    llm.responses[1] = final(messages=["перезапустите", "и проверьте"])
    await orch.draft_case(awaiting_case.id, remark="короче")
    await orch.send_case(awaiting_case.id, draft_rev(["перезапустите", "и проверьте"]))
    [candidate] = await repo.eval_candidates()
    assert candidate["source"] == "remark" and candidate["case_id"] == awaiting_case.id
    assert candidate["reference_text"] == "перезапустите\n\nи проверьте"
    assert candidate["input_json"]["remarks"] == ["короче"]
    assert candidate["input_json"]["batch"][0]["text"] == "не работает впн"
    history = json.dumps(candidate["input_json"]["history"], ensure_ascii=False)
    assert "перезапустите" not in history


async def test_retry_candidate_history_has_no_sent_parts(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, llm: ScriptedLlm, adapter: FakeAdapter
) -> None:
    llm.responses[1] = final(messages=["часть один", "часть два"])
    await orch.draft_case(awaiting_case.id, remark="на две части")
    rev = draft_rev(["часть один", "часть два"])
    adapter.fail_after = 1
    await orch.send_case(awaiting_case.id, rev)
    adapter.fail_after = None
    await orch.send_case(awaiting_case.id, rev)
    [candidate] = await repo.eval_candidates()
    assert candidate["reference_text"] == "часть один\n\nчасть два"
    assert "часть" not in json.dumps(candidate["input_json"]["history"], ensure_ascii=False)


async def test_send_without_remarks_adds_no_candidate(
    orch: Orchestrator, awaiting_case: Case, repo: Repo
) -> None:
    await orch.send_case(awaiting_case.id, rev_of(awaiting_case))
    assert await repo.count_eval_candidates() == 0


# Отвечу сам


async def test_dismiss_closes_the_card(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, cards: FakeCards
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.DISMISSED
    assert cards.last_view.status is CaseStatus.DISMISSED
    assert cards.last_view.status_line == "отвечу сам"


async def test_dismiss_while_sending_does_nothing(
    orch: Orchestrator, awaiting_case: Case, repo: Repo
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    await orch.dismiss_case(awaiting_case.id)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER


async def test_dismiss_while_collecting(
    orch: Orchestrator, awaiting_case: Case, later_msg: InboundMessage, repo: Repo
) -> None:
    await orch.on_message(later_msg)
    await orch.dismiss_case(awaiting_case.id)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.DISMISSED


# Исправить


async def test_remark_on_a_sending_case_tells_the_owner(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, cards: FakeCards
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    await orch.draft_case(awaiting_case.id, remark="короче")
    assert cards.notifications and "замечание не принято" in cards.notifications[-1]
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.remarks == ()


async def test_case_by_card_message(orch: Orchestrator, awaiting_case: Case) -> None:
    found = await orch.case_by_card_message(101)
    assert found is not None and found.id == awaiting_case.id
    assert await orch.case_by_card_message(999) is None


# Не клиент


class FailingTracer(RecordingTracer):
    def __init__(self, fail: set[str]) -> None:
        super().__init__()
        self.fail = fail

    async def delete_case(self, case_id: str) -> None:
        if case_id in self.fail:
            raise RuntimeError("langfuse down")
        await super().delete_case(case_id)


async def test_not_customer_deletes_every_trace_and_reduces_every_card(
    make_orch: MakeOrch,
    repo: Repo,
    msg: InboundMessage,
    make_msg: MakeMsg,
    now: datetime,
    after_silence: datetime,
    cards: FakeCards,
) -> None:
    tracer = FailingTracer(set())
    orch = make_orch(tracer=tracer)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    first = await repo.latest_case(THREAD)
    assert first is not None
    first_id = first.id
    tracer.fail = {str(first_id)}
    await orch.dismiss_case(first_id)
    await orch.on_message(make_msg("5", 200, text="ещё вопрос", thread_id=THREAD))
    await orch.tick(now + timedelta(seconds=300))
    second = await repo.latest_case(THREAD)
    assert second is not None and second.id != first_id and second.card_message_id == 102
    await orch.mark_not_customer(second.id)
    assert THREAD in await repo.excluded_thread_ids()
    assert await repo.get(second.id) is None and await repo.get(first_id) is None
    assert tracer.deleted == [str(second.id)]
    reduced = {mid: v for mid, v in cards.updates[-2:]}
    assert set(reduced) == {101, 102}
    for v in reduced.values():
        assert v.status is CaseStatus.NOT_CUSTOMER
        text, keyboard = render_card(v)
        assert "\n" not in text and keyboard.inline_keyboard == []
    assert cards.notifications and str(first_id) in cards.notifications[-1]


async def test_a_first_not_customer_tap_only_asks_to_confirm(
    orch: Orchestrator,
    awaiting_case: Case,
    repo: Repo,
    cards: FakeCards,
    tracer: RecordingTracer,
) -> None:
    assert await orch.confirm_not_customer(awaiting_case.id) is None
    card, view = cards.updates[-1]
    assert card == 101 and view.confirm_not_customer and view.can_send
    assert await repo.get(awaiting_case.id) is not None and tracer.deleted == []
    assert THREAD not in await repo.excluded_thread_ids()
    await orch.refresh_card(awaiting_case.id)
    assert cards.last_view.confirm_not_customer is False


async def test_a_first_not_customer_tap_mid_draft_is_refused(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    after_silence: datetime,
    llm: ScriptedLlm,
    cards: FakeCards,
) -> None:
    llm.pause_at = 1
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await llm.reached()
    case = await repo.latest_case(THREAD)
    assert case is not None
    refusal = await orch.confirm_not_customer(case.id)
    assert refusal == "черновик ещё пишется, нажмите после обновления карточки"
    assert cards.updates == []
    llm.release()
    await task


async def test_failed_trace_deletion_is_retried_on_ticks_across_a_restart(
    make_orch: MakeOrch, repo: Repo, msg: InboundMessage, after_silence: datetime, now: datetime
) -> None:
    await make_orch().on_message(msg)
    await make_orch().tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None
    failing = FailingTracer({str(case.id)})
    assert await make_orch(tracer=failing).mark_not_customer(case.id) is None
    assert await repo.get_state("pending_trace_delete") == [str(case.id)]
    restarted = make_orch(tracer=failing)
    await restarted.tick(now)
    assert await repo.get_state("pending_trace_delete") == [str(case.id)]
    failing.fail = set()
    await restarted.tick(now)
    assert failing.deleted == [str(case.id)]
    assert await repo.get_state("pending_trace_delete") == []


async def test_not_customer_mid_draft_is_refused(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    after_silence: datetime,
    llm: ScriptedLlm,
    tracer: RecordingTracer,
) -> None:
    llm.pause_at = 1
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await llm.reached()
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.DRAFTING
    refusal = await orch.mark_not_customer(case.id)
    assert refusal == "черновик ещё пишется, нажмите после обновления карточки"
    llm.release()
    await task
    assert THREAD not in await repo.excluded_thread_ids() and tracer.deleted == []
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER


async def test_failed_card_reduction_is_retried_on_tick(
    orch: Orchestrator, awaiting_case: Case, cards: FakeCards, now: datetime
) -> None:
    cards.fail_update = 1
    assert await orch.mark_not_customer(awaiting_case.id) is None
    assert cards.updates == []
    await orch.tick(now)
    [(card, view)] = cards.updates
    assert card == 101 and view.status is CaseStatus.NOT_CUSTOMER
    await orch.tick(now)
    assert len(cards.updates) == 1


async def test_not_customer_of_an_undrafted_case(
    make_orch: MakeOrch, repo: Repo, msg: InboundMessage, after_silence: datetime
) -> None:
    tracer = RecordingTracer()
    orch = make_orch(tracer=tracer)
    await orch.on_message(msg)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.COLLECTING
    await orch.mark_not_customer(case.id)
    assert tracer.deleted == [str(case.id)]
    assert THREAD in await repo.excluded_thread_ids()


async def test_not_customer_while_sending_does_nothing(
    orch: Orchestrator, awaiting_case: Case, repo: Repo
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    await orch.mark_not_customer(awaiting_case.id)
    assert THREAD not in await repo.excluded_thread_ids()
    assert await repo.count_messages(THREAD) == 1


@pytest.mark.parametrize("close", ["send", "reply", "dismiss"])
async def test_not_customer_from_a_closed_card(
    orch: Orchestrator,
    awaiting_case: Case,
    repo: Repo,
    reply: OwnerReply,
    tracer: RecordingTracer,
    close: str,
) -> None:
    if close == "send":
        await orch.send_case(awaiting_case.id, rev_of(awaiting_case))
    elif close == "reply":
        await orch.on_owner_reply(reply)
    else:
        await orch.dismiss_case(awaiting_case.id)
    closed = await repo.get(awaiting_case.id)
    assert closed is not None and closed.status is not CaseStatus.AWAITING_OWNER
    assert await orch.mark_not_customer(awaiting_case.id) is None
    assert THREAD in await repo.excluded_thread_ids()
    assert tracer.deleted == [str(awaiting_case.id)]


async def test_not_customer_from_a_closed_card_while_the_next_case_drafts(
    orch: Orchestrator,
    awaiting_case: Case,
    repo: Repo,
    make_msg: MakeMsg,
    now: datetime,
    llm: ScriptedLlm,
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    await orch.on_message(make_msg("5", 200, text="ещё вопрос", thread_id=THREAD))
    llm.pause_at = len(llm.requests) + 1
    task = asyncio.create_task(orch.tick(now + timedelta(seconds=300)))
    await llm.reached()
    refusal = await orch.mark_not_customer(awaiting_case.id)
    assert refusal == "черновик ещё пишется, нажмите после обновления карточки"
    llm.release()
    await task
    assert THREAD not in await repo.excluded_thread_ids()


async def test_not_customer_refusals_always_have_text(
    orch: Orchestrator, awaiting_case: Case, repo: Repo
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    assert await orch.mark_not_customer(awaiting_case.id)
    assert await orch.mark_not_customer(999_999)


# stale taps


def test_send_rev_is_mandatory() -> None:
    rev = inspect.signature(Orchestrator.send_case).parameters["rev"]
    assert rev.default is inspect.Parameter.empty


async def test_send_of_a_closed_case_says_the_card_is_stale_and_refreshes_it(
    orch: Orchestrator, awaiting_case: Case, cards: FakeCards, adapter: FakeAdapter
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    updates = len(cards.updates)
    acked: list[bool] = []

    async def ack() -> None:
        acked.append(True)

    refusal = await orch.send_case(awaiting_case.id, rev_of(awaiting_case), ack)
    assert refusal == "карточка устарела, обновляю"
    assert acked == [] and adapter.sends == 0
    assert len(cards.updates) == updates + 1
    assert cards.last_view.status is CaseStatus.DISMISSED


async def test_send_acks_once_the_send_is_taken(
    orch: Orchestrator, awaiting_case: Case, adapter: FakeAdapter
) -> None:
    seen: list[int] = []

    async def ack() -> None:
        seen.append(adapter.sends)

    assert await orch.send_case(awaiting_case.id, rev_of(awaiting_case), ack) is None
    assert seen == [0] and adapter.sends == 1
