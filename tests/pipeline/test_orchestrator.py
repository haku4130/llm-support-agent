import asyncio
import contextlib
import json
import shutil
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from support_agent.data.gateway import DataUnavailable
from support_agent.db.repo import Case, Repo
from support_agent.domain import (
    Attachment,
    CaseStatus,
    Channel,
    InboundMessage,
    OwnerReply,
    StoredMessage,
)
from support_agent.kb.loader import KnowledgeBase
from support_agent.observability.tracing import response_cost
from support_agent.pipeline.orchestrator import Orchestrator
from tests.agent.fakes import RecordingTracer, final, refusal, tool_use
from tests.db.conftest import STALE_CARD, MakeMsg, age_case
from tests.pipeline.conftest import THREAD, Clock, FakeCards, MakeOrch, ScriptedLlm
from tests.tools.conftest import FakeGateway

PENDING = "клиент дописал, обновляю черновик"


def request_text(llm: ScriptedLlm, n: int = -1) -> str:
    return json.dumps(llm.requests[n]["messages"], ensure_ascii=False)


# basics


async def test_batch_becomes_one_card_after_silence(
    orch: Orchestrator, msgs3: list[InboundMessage], cards: FakeCards, now: datetime
) -> None:
    for m in msgs3:
        await orch.on_message(m)
    await orch.tick(now + timedelta(seconds=30))
    assert cards.published == []
    await orch.tick(now + timedelta(seconds=61))
    assert len(cards.published) == 1
    assert cards.last_view.can_send is True


async def test_message_during_drafting_redrafts_same_card(
    orch: Orchestrator,
    msg: InboundMessage,
    later_msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_silence: datetime,
) -> None:
    llm.pause_at = 1
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await llm.reached()
    await orch.on_message(later_msg)
    llm.release()
    await task
    assert len(cards.published) == 1 and len(llm.requests) == 2
    assert later_msg.text not in request_text(llm, 0)
    assert later_msg.text in request_text(llm)
    assert cards.last_view.can_send is True and cards.last_view.status_line is None


async def test_new_message_on_open_card_updates_it(
    orch: Orchestrator,
    awaiting_case: Case,
    later_msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_later: datetime,
) -> None:
    await orch.on_message(later_msg)
    await orch.tick(after_later)
    assert cards.published_count == 1 and cards.updates
    assert all(message_id == 101 for message_id, _ in cards.updates)
    assert later_msg.text in request_text(llm)
    assert cards.last_view.can_send is True


async def test_message_to_a_stale_card_gets_a_new_card(
    orch: Orchestrator,
    awaiting_case: Case,
    repo: Repo,
    make_msg: MakeMsg,
    cards: FakeCards,
    llm: ScriptedLlm,
    clock: Clock,
) -> None:
    await age_case(repo, awaiting_case.id, STALE_CARD)
    late = make_msg("2", 3600, text="а на айпаде как?", thread_id=THREAD)
    await orch.on_message(late)
    closed = await repo.get(awaiting_case.id)
    assert closed is not None and closed.status is CaseStatus.SUPERSEDED
    clock.t = late.received_at + timedelta(seconds=61)
    await orch.tick(clock.t)
    folded = [view for card, view in cards.updates if card == awaiting_case.card_message_id][-1]
    assert folded.status is CaseStatus.SUPERSEDED and not folded.can_send
    reply = await repo.latest_case(THREAD)
    assert reply is not None and reply.id != awaiting_case.id
    assert reply.status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 2 and cards.cases[-1].id == reply.id
    # The unanswered question of the folded card reaches the new draft as history.
    assert late.text in request_text(llm) and "не работает впн" in request_text(llm)


async def test_send_is_disabled_while_redraft_is_pending(
    orch: Orchestrator,
    awaiting_case: Case,
    later_msg: InboundMessage,
    cards: FakeCards,
    repo: Repo,
) -> None:
    await orch.on_message(later_msg)
    assert cards.last_view.can_send is False
    assert cards.last_view.status_line == PENDING
    assert cards.last_view.messages == ["здравствуйте"]
    assert await repo.begin_send(awaiting_case.id) is None


async def test_owner_reply_closes_card(
    orch: Orchestrator, awaiting_case: Case, reply: OwnerReply, repo: Repo, cards: FakeCards
) -> None:
    await orch.on_owner_reply(reply)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert await repo.count_eval_candidates() == 1
    (candidate,) = await repo.eval_candidates()
    assert candidate["source"] == "owner_reply"
    assert candidate["reference_text"] == reply.text
    assert candidate["input_json"]["batch"][0]["text"] == "не работает впн"
    assert reply.text not in json.dumps(candidate["input_json"], ensure_ascii=False)
    assert cards.last_view.can_send is False
    assert cards.updates[-1][0] == 101


async def test_eval_input_loads_no_attachment_bytes(
    orch: Orchestrator,
    repo: Repo,
    make_msg: MakeMsg,
    after_silence: datetime,
    reply: OwnerReply,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shot = Attachment("image/png", b"\x89PNG")
    await orch.on_message(make_msg("1", text="вот скрин", thread_id=THREAD, attachments=(shot,)))
    await orch.tick(after_silence)
    loads: list[bool] = []
    load_batch = repo.load_batch

    async def spy(case_id: int, *, data: bool = True) -> list[StoredMessage]:
        loads.append(data)
        return await load_batch(case_id, data=data)

    monkeypatch.setattr(repo, "load_batch", spy)
    await orch.on_owner_reply(reply)
    (candidate,) = await repo.eval_candidates()
    assert candidate["input_json"]["batch"][0]["attachments"] == ["image/png"]
    assert loads == [False]


def owner_says(text: str, at: datetime, n: int) -> OwnerReply:
    return OwnerReply(Channel.TELEGRAM_DM, THREAD, text, at, external_id=f"own-{n}")


async def test_owner_reply_series_is_one_reference(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, now: datetime
) -> None:
    start = now + timedelta(seconds=100)
    series = [("привет", 0), ("сейчас гляну", 20), ("перезапустите приложение", 75)]
    for n, (text, offset) in enumerate(series):
        await orch.on_owner_reply(owner_says(text, start + timedelta(seconds=offset), n))
    await orch.on_owner_reply(owner_says("и ещё", start + timedelta(seconds=140), 9))
    (candidate,) = await repo.eval_candidates()
    assert candidate["reference_text"] == "привет\nсейчас гляну\nперезапустите приложение"
    assert "сейчас гляну" not in json.dumps(candidate["input_json"], ensure_ascii=False)


async def test_inbound_ends_the_owner_reply_series(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, now: datetime, make_msg: MakeMsg
) -> None:
    start = now + timedelta(seconds=100)
    await orch.on_owner_reply(owner_says("привет", start, 1))
    await orch.on_message(make_msg("7", 110, text="спасибо, а что делать", thread_id=THREAD))
    await orch.on_owner_reply(owner_says("перезапустите", start + timedelta(seconds=20), 2))
    first, second = await repo.eval_candidates()
    assert first["reference_text"] == "привет"
    assert second["reference_text"] == "перезапустите"
    assert second["case_id"] != first["case_id"]


async def test_block_finding_redrafts_once_then_card_has_no_send(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_silence: datetime,
) -> None:
    llm.responses = [final(messages=["ваш номер 12345678"]) for _ in range(3)]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert len(llm.requests) == 2 and cards.last_view.can_send is False
    assert "длинное число" in request_text(llm)
    assert [f.rule for f in cards.last_view.findings] == ["foreign_value"]


async def test_agent_failure_still_gives_a_card(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_silence: datetime,
) -> None:
    llm.responses = [refusal()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1
    assert cards.last_view.failure == "refusal" and cards.last_view.can_send is False


async def test_restart_resumes_without_duplicate(
    repo: Repo,
    msg: InboundMessage,
    make_orch: MakeOrch,
    cards: FakeCards,
    clock: Clock,
    after_silence: datetime,
) -> None:
    o1 = make_orch()
    await o1.on_message(msg)
    await repo.claim_due(after_silence, 10)
    clock.t = after_silence + timedelta(seconds=1)
    o2 = make_orch()
    await o2.recover(stale_after=timedelta(0))
    await o2.tick(clock.t)
    assert len(cards.published) == 1
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER


# drafting


async def test_down_data_source_still_gives_a_card_naming_it(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    gateway: FakeGateway,
    after_silence: datetime,
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    llm.responses = [tool_use("get_my_devices"), final()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1
    assert cards.last_view.unavailable == {"panel"}


async def test_redraft_with_clean_second_draft_can_send_and_sums_cost(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
    after_silence: datetime,
) -> None:
    llm.responses = [final(messages=["ваш номер 12345678"]), final()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert len(llm.requests) == 2
    assert cards.last_view.can_send is True and cards.last_view.findings == []
    case = await repo.latest_case(THREAD)
    assert case is not None and case.trace is not None
    assert Decimal(case.trace["cost_usd"]) == 2 * response_cost(final())
    assert case.trace["usage"]["input_tokens"] == 200
    assert case.trace["redrafted"] is True
    assert case.findings == []


async def test_trace_json_fields(
    orch: Orchestrator,
    msg: InboundMessage,
    llm: ScriptedLlm,
    gateway: FakeGateway,
    repo: Repo,
    after_silence: datetime,
) -> None:
    device = gateway.devices["own-short"][0]
    gateway.devices["own-short"] = [dict(device) for _ in range(50)]
    llm.responses = [tool_use("get_my_devices"), final()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.trace is not None and case.draft is not None
    (tool,) = case.trace["tools"]
    assert tool["name"] == "get_my_devices" and tool["is_error"] is False
    assert set(tool) == {"name", "args", "is_error", "ms", "content"}
    assert 1000 < len(tool["content"].encode()) <= 2048
    assert case.trace["model"] == "claude-opus-5-5"
    assert case.trace["latency_s"] == 61
    assert case.trace["unavailable"] == [] and case.trace["foreign_lookup"] is False
    assert case.trace["is_new_chat"] is False and case.trace["redrafted"] is False
    assert case.draft["failure"] is None and case.draft["messages"] == ["здравствуйте"]


async def test_new_chat_without_account(
    orch: Orchestrator, make_msg: MakeMsg, cards: FakeCards, now: datetime
) -> None:
    await orch.on_message(make_msg("1", thread_id="1001"))
    await orch.tick(now + timedelta(seconds=61))
    assert cards.last_view.is_new_chat is True


async def test_second_case_of_a_chat_is_not_new(
    orch: Orchestrator, make_msg: MakeMsg, cards: FakeCards, repo: Repo, now: datetime
) -> None:
    await orch.on_message(make_msg("1", thread_id="1001"))
    await orch.tick(now + timedelta(seconds=61))
    first = await repo.latest_case("1001")
    assert first is not None
    await repo.close(first.id, CaseStatus.DISMISSED, only_from=[CaseStatus.AWAITING_OWNER])
    await orch.on_message(make_msg("2", 100, thread_id="1001"))
    await orch.tick(now + timedelta(seconds=161))
    # The last view is the first card losing Всё же ответить; the second card is published.
    assert cards.published_count == 2 and cards.published[-1][1].is_new_chat is False


async def test_bot_down_is_not_a_new_chat(
    orch: Orchestrator, make_msg: MakeMsg, cards: FakeCards, gateway: FakeGateway, now: datetime
) -> None:
    gateway.fail_with = DataUnavailable("bot")
    await orch.on_message(make_msg("1", thread_id="1001"))
    await orch.tick(now + timedelta(seconds=61))
    assert cards.last_view.is_new_chat is False and cards.last_view.unavailable == {"bot"}


async def test_sent_links_reach_the_context(
    orch: Orchestrator, make_msg: MakeMsg, llm: ScriptedLlm, gateway: FakeGateway, now: datetime
) -> None:
    for i, ids in enumerate([("foreign1",), ("foreign1", "foreign2")]):
        await orch.on_message(make_msg(str(i), i, thread_id=THREAD, subscription_ids=ids))
    llm.responses = [tool_use("lookup_sent_link"), final()]
    await orch.tick(now + timedelta(seconds=62))
    looked_up = [args[0] for args in gateway.called("customer_subscription_by_link_id")]
    assert looked_up == ["foreign1", "foreign2"]


async def test_empty_draft_is_a_failure(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_silence: datetime,
) -> None:
    llm.responses = [final(messages=[])]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.last_view.failure == "empty_draft" and cards.last_view.can_send is False


async def test_owner_action_without_messages_is_not_a_failure(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    after_silence: datetime,
) -> None:
    llm.responses = [final(messages=[], needs_owner_action="вернуть деньги вручную")]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    view = cards.last_view
    assert view.failure is None and view.can_send is False
    assert view.needs_owner_action == "вернуть деньги вручную"


async def test_trace_case_id_is_the_case_id(
    orch: Orchestrator,
    msg: InboundMessage,
    tracer: RecordingTracer,
    repo: Repo,
    after_silence: datetime,
) -> None:
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None
    assert [(c, k) for c, k, _ in tracer.cases] == [(str(case.id), "reply")]


async def test_kb_reload_failure_keeps_drafting(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    kb: KnowledgeBase,
    tmp_path: Path,
    after_silence: datetime,
) -> None:
    shutil.rmtree(tmp_path / "kb")
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1 and cards.last_view.can_send is True


async def test_redraft_loop_is_capped(
    orch: Orchestrator,
    msg: InboundMessage,
    make_msg: MakeMsg,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
    after_silence: datetime,
) -> None:
    async def keep_writing(n: int) -> None:
        await orch.on_message(make_msg(f"x{n}", 61 + n, text=f"ещё {n}", thread_id=THREAD))

    llm.hook = keep_writing
    llm.responses = [final() for _ in range(8)]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert len(llm.requests) == 5 and cards.published_count == 1
    assert cards.last_view.status_line == "клиент продолжает писать, черновик обновлю"
    assert cards.last_view.can_send is False
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.COLLECTING and not case.dirty
    assert case.due_at is not None and case.due_at > after_silence


async def test_remark_redrafts_same_card(
    orch: Orchestrator, awaiting_case: Case, cards: FakeCards, llm: ScriptedLlm, repo: Repo
) -> None:
    await orch.draft_case(awaiting_case.id, remark="короче")
    assert cards.published_count == 1 and cards.updates
    assert "короче" in request_text(llm)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.remarks == ("короче",)
    assert case.status is CaseStatus.AWAITING_OWNER


async def test_remark_on_a_collecting_case_is_kept_for_the_next_draft(
    orch: Orchestrator,
    awaiting_case: Case,
    later_msg: InboundMessage,
    llm: ScriptedLlm,
    repo: Repo,
    cards: FakeCards,
    after_later: datetime,
) -> None:
    await orch.on_message(later_msg)
    await orch.draft_case(awaiting_case.id, remark="короче")
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.remarks == ("короче",)
    assert case.status is CaseStatus.COLLECTING and len(llm.requests) == 1
    assert cards.notifications == ["замечание учту в следующем черновике"]
    await orch.tick(after_later)
    assert len(llm.requests) == 2 and "короче" in request_text(llm)


async def test_remark_while_drafting_redrafts_with_it(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    llm: ScriptedLlm,
    cards: FakeCards,
    after_silence: datetime,
) -> None:
    llm.pause_at = 1
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await llm.reached()
    case = await repo.latest_case(THREAD)
    assert case is not None
    await orch.draft_case(case.id, remark="на ты")
    llm.release()
    await task
    assert cards.notifications == ["замечание учту в следующем черновике"]
    assert len(llm.requests) == 2 and "на ты" in request_text(llm)
    assert "на ты" not in request_text(llm, 0)
    stored = await repo.get(case.id)
    assert stored is not None and stored.status is CaseStatus.AWAITING_OWNER


async def test_remark_on_a_closed_case_is_refused(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, cards: FakeCards
) -> None:
    await orch.dismiss_case(awaiting_case.id)
    await orch.draft_case(awaiting_case.id, remark="короче")
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.remarks == ()
    assert cards.notifications and "замечание не принято" in cards.notifications[-1]


async def test_tick_error_in_one_case_does_not_stop_others(
    orch: Orchestrator, make_msg: MakeMsg, cards: FakeCards, llm: ScriptedLlm, now: datetime
) -> None:
    llm.responses = [RuntimeError("boom"), final()]
    await orch.on_message(make_msg("1", thread_id="2001"))
    await orch.on_message(make_msg("1", thread_id="2002"))
    await orch.tick(now + timedelta(seconds=61))
    assert cards.published_count == 2
    first, second = (view for _, view in cards.published)
    assert first.failure == "internal_error:RuntimeError" and first.can_send is False
    assert second.failure is None and second.can_send is True


# messages and noise


async def test_noise_alone_opens_no_case_but_is_stored(
    orch: Orchestrator, make_msg: MakeMsg, repo: Repo, cards: FakeCards, now: datetime
) -> None:
    await orch.on_message(make_msg("1", text="спасибо!", thread_id=THREAD))
    await orch.tick(now + timedelta(seconds=61))
    assert await repo.latest_case(THREAD) is None
    assert await repo.count_messages(THREAD) == 1 and cards.views == []


async def test_noise_joins_only_a_collecting_case(
    orch: Orchestrator,
    msg: InboundMessage,
    make_msg: MakeMsg,
    awaiting_case: Case,
    repo: Repo,
    cards: FakeCards,
) -> None:
    views = len(cards.views)
    await orch.on_message(make_msg("n1", 70, text="ок", thread_id=THREAD))
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert len(cards.views) == views
    assert len(await repo.load_batch(awaiting_case.id)) == 1


async def test_noise_joins_collecting_batch(
    orch: Orchestrator, msg: InboundMessage, make_msg: MakeMsg, repo: Repo
) -> None:
    await orch.on_message(msg)
    await orch.on_message(make_msg("n1", 5, text="👍", thread_id=THREAD))
    case = await repo.latest_case(THREAD)
    assert case is not None
    assert [m.text for m in await repo.load_batch(case.id)] == ["не работает впн", "👍"]


# owner replies


async def test_owner_reply_while_drafting_discards_draft(
    orch: Orchestrator,
    msg: InboundMessage,
    reply: OwnerReply,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
    after_silence: datetime,
) -> None:
    llm.pause_at = 1
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await llm.reached()
    await orch.on_owner_reply(reply)
    llm.release()
    await task
    # Only the closed card with Всё же ответить: the discarded draft is never shown.
    assert cards.published_count == 1
    assert cards.last_view.can_answer and cards.last_view.messages == []
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED and case.draft is None
    assert await repo.count_eval_candidates() == 1


async def test_owner_reply_while_redrafting_closes_existing_card(
    orch: Orchestrator,
    awaiting_case: Case,
    reply: OwnerReply,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
) -> None:
    llm.pause_at = 2
    task = asyncio.create_task(orch.draft_case(awaiting_case.id, remark="короче"))
    await llm.reached()
    await orch.on_owner_reply(reply)
    llm.release()
    await task
    assert cards.published_count == 1
    assert cards.last_view.can_send is False and cards.last_view.status_line is not None
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED


async def test_owner_reply_is_masked(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, now: datetime
) -> None:
    text = "позвоните мне +7 999 123-45-67"
    await orch.on_owner_reply(
        OwnerReply(Channel.TELEGRAM_DM, THREAD, text, now + timedelta(seconds=100))
    )
    (candidate,) = await repo.eval_candidates()
    assert "[phone]" in candidate["reference_text"] and "999" not in candidate["reference_text"]
    history = await repo.load_history(awaiting_case.id)
    assert [m.text for m in history] == ["позвоните мне [phone]"]


async def test_dismissed_then_replied_is_a_candidate(
    orch: Orchestrator, awaiting_case: Case, reply: OwnerReply, repo: Repo
) -> None:
    await repo.close(awaiting_case.id, CaseStatus.DISMISSED, only_from=[CaseStatus.AWAITING_OWNER])
    await orch.on_owner_reply(reply)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    (candidate,) = await repo.eval_candidates()
    assert candidate["source"] == "dismissed_then_replied"
    assert reply.text not in json.dumps(candidate["input_json"], ensure_ascii=False)
    await orch.on_owner_reply(reply)
    assert await repo.count_eval_candidates() == 1


async def test_reply_after_sent_case_adds_nothing(
    orch: Orchestrator, awaiting_case: Case, reply: OwnerReply, repo: Repo
) -> None:
    await repo.close(awaiting_case.id, CaseStatus.SENT, only_from=[CaseStatus.AWAITING_OWNER])
    await orch.on_owner_reply(reply)
    assert await repo.count_eval_candidates() == 0


# recovery


async def test_recover_after_stuck_send_updates_card_and_keeps_progress(
    awaiting_case: Case, make_orch: MakeOrch, repo: Repo, cards: FakeCards, after_silence: datetime
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    await repo.record_sent_part(awaiting_case.id, 0, "здравствуйте", "out-1", after_silence)
    await make_orch().recover()
    case = await repo.get(awaiting_case.id)
    assert case is not None and not case.sending and case.sent_count == 1
    assert case.status is CaseStatus.AWAITING_OWNER
    assert cards.updates[-1][0] == 101
    assert cards.last_view.status_line == "сервис перезапускался во время отправки, проверьте чат"
    assert cards.published_count == 1


# No stranded cases, card retry, card write lock

REWORK = "перерабатываю черновик по замечанию"


async def test_quick_restart_resumes_drafting(
    repo: Repo,
    msg: InboundMessage,
    make_orch: MakeOrch,
    cards: FakeCards,
    clock: Clock,
    after_silence: datetime,
) -> None:
    await make_orch().on_message(msg)
    await repo.claim_due(after_silence, 10)
    clock.t = after_silence + timedelta(seconds=30)
    o2 = make_orch()
    await o2.recover()
    for minutes in range(0, 61, 10):
        await o2.tick(clock.t + timedelta(minutes=minutes))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 1


async def test_three_crashed_drafts_give_a_failure_card(
    repo: Repo, msg: InboundMessage, make_orch: MakeOrch, cards: FakeCards, clock: Clock
) -> None:
    await repo.add_inbound(msg)
    for attempt in range(1, 4):
        # Each draft dies with the process mid-request, before anything is stored.
        llm = ScriptedLlm([final()])
        llm.pause_at = 1
        tick = asyncio.create_task(make_orch(llm=llm).tick(clock.t))
        await llm.reached()
        case = await repo.latest_case(THREAD)
        assert case is not None and case.draft_attempts == attempt
        tick.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await tick
        clock.t += timedelta(seconds=30)
        await make_orch().recover()
        case = await repo.get(case.id)
        assert case is not None
        if attempt < 3:
            assert case.status is CaseStatus.COLLECTING and cards.published_count == 0
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert case.draft_attempts == 0 and (case.draft or {}).get("failure")
    assert cards.published_count == 1 and cards.last_view.can_send is False
    assert cards.last_view.status_line == "черновик не удался 3 раза подряд, ответьте вручную"
    assert await repo.claim_due(clock.t + timedelta(hours=1), 2) == []


async def test_a_claimed_draft_that_never_started_is_not_an_attempt(
    repo: Repo, msg: InboundMessage, make_orch: MakeOrch, cards: FakeCards, clock: Clock
) -> None:
    await repo.add_inbound(msg)
    for _ in range(3):
        # The process dies after the claim, before this case's draft starts.
        [claimed] = await repo.claim_due(clock.t, 2)
        clock.t += timedelta(seconds=30)
        await make_orch().recover()
        case = await repo.get(claimed.id)
        assert case is not None and case.status is CaseStatus.COLLECTING
        assert case.draft_attempts == 0
    assert cards.published_count == 0
    await make_orch().tick(clock.t)
    case = await repo.get(claimed.id)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert cards.published_count == 1 and cards.last_view.can_send is True


async def test_publish_failure_keeps_draft_and_tick_retries(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
    after_silence: datetime,
) -> None:
    cards.fail_publish = 1
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert case.card_pending and case.card_message_id is None and case.draft is not None
    assert cards.published_count == 0
    await orch.tick(after_silence + timedelta(seconds=5))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.card_message_id == 101 and not case.card_pending
    assert cards.published_count == 1 and cards.last_view.can_send is True
    assert len(llm.requests) == 1


async def test_publish_failures_then_customer_message_gives_one_card(
    orch: Orchestrator,
    msg: InboundMessage,
    later_msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
    repo: Repo,
    after_silence: datetime,
    after_later: datetime,
) -> None:
    cards.fail_publish = 3
    await orch.on_message(msg)
    await orch.tick(after_silence)
    await orch.tick(after_silence + timedelta(seconds=5))
    await orch.on_message(later_msg)
    for minutes in range(0, 121, 30):
        await orch.tick(after_later + timedelta(minutes=minutes))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER
    assert not case.card_pending and cards.published_count == 1
    assert later_msg.text in request_text(llm) and len(llm.requests) == 2


async def test_update_failure_is_retried_on_tick(
    orch: Orchestrator,
    awaiting_case: Case,
    later_msg: InboundMessage,
    cards: FakeCards,
    repo: Repo,
    after_silence: datetime,
) -> None:
    cards.fail_update = 1
    await orch.on_message(later_msg)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.card_pending
    await orch.tick(after_silence + timedelta(seconds=5))
    case = await repo.get(awaiting_case.id)
    assert case is not None and not case.card_pending
    assert cards.updates[-1][0] == 101 and cards.last_view.status_line == PENDING


async def test_attach_failure_after_publish_reuses_the_card(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    repo: Repo,
    after_silence: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = repo.attach_card
    calls = 0

    async def flaky(case_id: int, message_id: int, seen: datetime) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("db down")
        return await real(case_id, message_id, seen)

    monkeypatch.setattr(repo, "attach_card", flaky)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    await orch.tick(after_silence + timedelta(seconds=5))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.card_message_id == 101 and not case.card_pending
    assert cards.published_count == 1 and cards.updates[-1][0] == 101
    assert cards.last_view.failure is None


async def test_card_published_before_a_crash_is_reused_after_restart(
    make_orch: MakeOrch,
    msg: InboundMessage,
    cards: FakeCards,
    repo: Repo,
    after_silence: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = repo.attach_card

    async def crash(case_id: int, message_id: int, seen: datetime) -> bool:
        raise RuntimeError("process killed")

    monkeypatch.setattr(repo, "attach_card", crash)
    orch = make_orch()
    await orch.on_message(msg)
    await orch.tick(after_silence)
    monkeypatch.setattr(repo, "attach_card", real)
    published = await repo.latest_case(THREAD)
    assert published is not None and published.card_message_id is None
    assert await repo.get_state("pending_publish") == {str(published.id): 101}
    restarted = make_orch()
    await restarted.recover()
    await restarted.tick(after_silence + timedelta(seconds=5))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.card_message_id == 101 and not case.card_pending
    assert cards.published_count == 1 and cards.updates[-1][0] == 101
    assert await repo.get_state("pending_publish") == {}


async def test_set_draft_failure_gives_one_failure_card(
    orch: Orchestrator,
    msg: InboundMessage,
    cards: FakeCards,
    repo: Repo,
    after_silence: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = repo.set_draft
    calls = 0

    async def flaky(*args: Any) -> Case:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("db down")
        return await real(*args)

    monkeypatch.setattr(repo, "set_draft", flaky)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1
    assert cards.last_view.failure == "internal_error:RuntimeError"


async def test_render_waits_for_card_write_in_flight(
    orch: Orchestrator,
    msg: InboundMessage,
    later_msg: InboundMessage,
    cards: FakeCards,
    after_silence: datetime,
) -> None:
    cards.publish_gate = asyncio.Event()
    await orch.on_message(msg)
    task = asyncio.create_task(orch.tick(after_silence))
    await asyncio.wait_for(cards.publish_started.wait(), 10)
    message = asyncio.create_task(orch.on_message(later_msg))
    await asyncio.sleep(0.2)
    cards.publish_gate.set()
    await task
    await message
    assert cards.published_count == 1
    assert cards.last_view.status_line == PENDING and cards.last_view.can_send is False


async def test_remark_redraft_shows_rework_line(
    orch: Orchestrator, awaiting_case: Case, cards: FakeCards, llm: ScriptedLlm
) -> None:
    llm.pause_at = 2
    task = asyncio.create_task(orch.draft_case(awaiting_case.id, remark="короче"))
    await llm.reached()
    assert cards.last_view.status_line == REWORK and cards.last_view.can_send is False
    llm.release()
    await task
    assert cards.last_view.status_line is None and cards.last_view.can_send is True


async def test_message_during_remark_redraft_updates_card(
    orch: Orchestrator,
    awaiting_case: Case,
    later_msg: InboundMessage,
    cards: FakeCards,
    llm: ScriptedLlm,
) -> None:
    llm.pause_at = 2
    task = asyncio.create_task(orch.draft_case(awaiting_case.id, remark="короче"))
    await llm.reached()
    updates = len(cards.updates)
    await orch.on_message(later_msg)
    assert len(cards.updates) == updates + 1
    assert cards.last_view.status_line == PENDING and cards.last_view.can_send is False
    llm.release()
    await task
    assert later_msg.text in request_text(llm)
    assert cards.published_count == 1 and cards.last_view.can_send is True


async def test_owner_reply_errors_are_logged_not_raised(
    orch: Orchestrator,
    awaiting_case: Case,
    reply: OwnerReply,
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken(*args: Any) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(repo, "add_eval_candidate", broken)
    await orch.on_owner_reply(reply)
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert "db down" in caplog.text


async def test_redelivered_owner_reply_is_ignored(
    orch: Orchestrator,
    awaiting_case: Case,
    reply: OwnerReply,
    make_msg: MakeMsg,
    repo: Repo,
) -> None:
    delivered = replace(reply, external_id="out-7")
    await orch.on_owner_reply(delivered)
    await orch.on_message(make_msg("3", 200, text="а ещё вопрос", thread_id=THREAD))
    await orch.on_owner_reply(delivered)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.id != awaiting_case.id
    assert case.status is CaseStatus.COLLECTING
    assert await repo.count_eval_candidates() == 1


async def test_block_redraft_starts_from_own_subscription(
    orch: Orchestrator,
    make_msg: MakeMsg,
    llm: ScriptedLlm,
    gateway: FakeGateway,
    now: datetime,
) -> None:
    await orch.on_message(make_msg("1", thread_id=THREAD, subscription_ids=("foreign1",)))
    llm.responses = [
        tool_use("lookup_sent_link"),
        final(messages=["ваш номер 12345678"]),
        tool_use("get_my_devices"),
        final(),
    ]
    await orch.tick(now + timedelta(seconds=61))
    assert len(llm.requests) == 4
    assert gateway.devices_calls == ["own-short"]


# Stored status line, unattached cards on close

RESTARTED = "сервис перезапускался во время отправки, проверьте чат"


async def test_restart_line_survives_failed_update(
    awaiting_case: Case,
    make_orch: MakeOrch,
    repo: Repo,
    cards: FakeCards,
    after_silence: datetime,
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    await repo.record_sent_part(awaiting_case.id, 0, "здравствуйте", "out-1", after_silence)
    cards.fail_update = 1
    o2 = make_orch()
    await o2.recover()
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.card_pending and case.status_line == RESTARTED
    await o2.tick(after_silence + timedelta(seconds=5))
    assert cards.updates[-1][0] == 101
    assert cards.last_view.status_line == RESTARTED and cards.last_view.can_send is True


async def test_closed_line_wins_over_stored_line(
    awaiting_case: Case, make_orch: MakeOrch, reply: OwnerReply, repo: Repo, cards: FakeCards
) -> None:
    assert await repo.begin_send(awaiting_case.id) is not None
    o2 = make_orch()
    await o2.recover()
    await o2.on_owner_reply(reply)
    assert cards.last_view.status_line == "ответили вручную"


async def test_new_draft_clears_stored_line(
    orch: Orchestrator, awaiting_case: Case, cards: FakeCards, repo: Repo
) -> None:
    await orch.draft_case(awaiting_case.id, remark="короче")
    case = await repo.get(awaiting_case.id)
    assert case is not None and case.status_line is None
    assert cards.last_view.status_line is None


async def test_unattached_card_is_closed_on_owner_reply(
    orch: Orchestrator,
    msg: InboundMessage,
    reply: OwnerReply,
    cards: FakeCards,
    repo: Repo,
    after_silence: datetime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = repo.attach_card
    calls = 0

    async def flaky(case_id: int, message_id: int, seen: datetime) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("db down")
        return await real(case_id, message_id, seen)

    monkeypatch.setattr(repo, "attach_card", flaky)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1
    await orch.on_owner_reply(reply)
    assert cards.updates[-1][0] == 101
    assert cards.last_view.status_line == "ответили вручную"
    assert cards.last_view.can_send is False
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.OWNER_REPLIED
    assert case.card_message_id == 101 and not case.card_pending
    assert cards.published_count == 1
