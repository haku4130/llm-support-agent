import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from anthropic.types.beta import BetaMessage

from support_agent.db.repo import Repo
from support_agent.domain import CaseStatus, InboundMessage
from support_agent.pipeline.ticks import TickState, run_ticks
from support_agent.weeks import day_key, local_midnight
from tests.agent.fakes import final
from tests.db.conftest import MakeMsg
from tests.pipeline.conftest import THREAD, Clock, FakeCards, MakeOrch, ScriptedLlm

STRANGER = "1001"
CAPPED = "лимит черновиков для нового собеседника на сегодня"


@pytest.fixture
def now() -> datetime:
    """Noon in the owner's zone: no test here crosses midnight by accident."""
    return local_midnight(datetime.now(UTC)).astimezone(UTC) + timedelta(hours=12)


# daily spend


async def test_drafted_cost_is_counted_for_the_day(
    make_orch: MakeOrch, repo: Repo, msg: InboundMessage, after_silence: datetime
) -> None:
    orch = make_orch()
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.trace is not None
    spent = await repo.get_counter(f"spend:{day_key(after_silence)}")
    assert spent == Decimal(case.trace["cost_usd"]) and spent > 0


async def test_spend_limit_pauses_drafting_until_the_next_day(
    make_orch: MakeOrch,
    repo: Repo,
    msg: InboundMessage,
    after_silence: datetime,
    cards: FakeCards,
    llm: ScriptedLlm,
) -> None:
    orch = make_orch(daily_spend_limit=Decimal(5))
    await repo.bump_counter(f"spend:{day_key(after_silence)}", Decimal("5.01"))
    await orch.on_message(msg)
    await orch.tick(after_silence)
    await orch.tick(after_silence + timedelta(minutes=5))
    case = await repo.latest_case(THREAD)
    assert case is not None and case.status is CaseStatus.COLLECTING
    assert llm.requests == [] and cards.published == []
    assert cards.notifications == [
        "дневной лимит расходов $5 исчерпан, черновики приостановлены до завтра; "
        "поднять лимит: DAILY_SPEND_LIMIT_USD"
    ]
    await orch.tick(local_midnight(after_silence, 1) + timedelta(minutes=1))
    assert len(llm.requests) == 1 and cards.published_count == 1


async def test_spend_under_the_limit_drafts(
    make_orch: MakeOrch, repo: Repo, msg: InboundMessage, after_silence: datetime, cards: FakeCards
) -> None:
    orch = make_orch(daily_spend_limit=Decimal(5))
    await repo.bump_counter(f"spend:{day_key(after_silence)}", Decimal("4.99"))
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1 and cards.notifications == []


# new chats


async def test_new_chat_gets_a_daily_number_of_drafts(
    make_orch: MakeOrch,
    repo: Repo,
    make_msg: MakeMsg,
    now: datetime,
    cards: FakeCards,
    llm: ScriptedLlm,
    clock: Clock,
) -> None:
    orch = make_orch(new_chat_daily_drafts=2)
    for n in range(3):
        await orch.on_message(make_msg(str(n), n * 100, text=f"вопрос {n}", thread_id=STRANGER))
        await orch.tick(now + timedelta(seconds=n * 100 + 61))
    assert len(llm.requests) == 2
    case = await repo.latest_case(STRANGER)
    assert case is not None and case.status is CaseStatus.COLLECTING
    assert cards.last_view.status_line == CAPPED and cards.last_view.can_send is False
    await orch.on_message(make_msg("9", 300, text="ау", thread_id=STRANGER))
    assert cards.last_view.status_line == CAPPED
    await orch.tick(now + timedelta(seconds=400))
    assert len(llm.requests) == 2
    clock.t = local_midnight(now, 1) + timedelta(minutes=1)
    await orch.tick(clock.t)
    assert len(llm.requests) == 3
    case = await repo.latest_case(STRANGER)
    assert case is not None and case.status is CaseStatus.AWAITING_OWNER


async def test_customer_with_an_account_is_not_capped(
    make_orch: MakeOrch, make_msg: MakeMsg, now: datetime, llm: ScriptedLlm
) -> None:
    orch = make_orch(new_chat_daily_drafts=2)
    for n in range(3):
        await orch.on_message(make_msg(str(n), n * 100, text=f"вопрос {n}", thread_id=THREAD))
        await orch.tick(now + timedelta(seconds=n * 100 + 61))
    assert len(llm.requests) == 3


# parallel drafting


class CountingLlm(ScriptedLlm):
    def __init__(self) -> None:
        super().__init__([final() for _ in range(6)])
        self.active = 0
        self.peak = 0

    async def create(self, **kwargs: Any) -> BetaMessage:
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.05)
            return await super().create(**kwargs)
        finally:
            self.active -= 1


async def test_due_cases_draft_two_at_a_time(
    make_orch: MakeOrch, make_msg: MakeMsg, now: datetime, cards: FakeCards
) -> None:
    llm = CountingLlm()
    orch = make_orch(llm=llm)
    for n, thread in enumerate((THREAD, "2002", "3003")):
        await orch.on_message(make_msg(str(n), text=f"вопрос {n}", thread_id=thread))
    await orch.tick(now + timedelta(seconds=61))
    assert llm.peak == 2 and len(llm.requests) == 2
    await orch.tick(now + timedelta(seconds=66))
    assert len(llm.requests) == 3 and cards.published_count == 3


# backlog


def backlog(make_msg: MakeMsg, n: int) -> list[InboundMessage]:
    """`n` due cases on their own chats, the oldest first; posted newest first, so the
    oldest case has the highest id."""
    msgs = [make_msg(f"b{i}", i, text=f"вопрос {i}", thread_id=str(2001 + i)) for i in range(n)]
    return msgs[::-1]


async def drafted(repo: Repo, n: int) -> set[str]:
    out = set()
    for i in range(n):
        case = await repo.latest_case(str(2001 + i))
        if case is not None and case.status is CaseStatus.AWAITING_OWNER:
            out.add(case.thread_id)
    return out


async def test_a_backlog_drafts_one_batch_a_tick_oldest_first(
    make_orch: MakeOrch, repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    llm = ScriptedLlm([final() for _ in range(10)])
    orch = make_orch(llm=llm)
    for m in backlog(make_msg, 10):
        await orch.on_message(m)
    seen: set[str] = set()
    batches = []
    for n in range(5):
        await orch.tick(now + timedelta(minutes=5, seconds=5 * n))
        done = await drafted(repo, 10)
        batches.append(sorted(done - seen))
        seen = done
    assert batches == [[str(2001 + i), str(2002 + i)] for i in range(0, 10, 2)]
    assert len(llm.requests) == 10


async def test_spend_overshoot_is_at_most_one_batch(
    make_orch: MakeOrch, repo: Repo, make_msg: MakeMsg, now: datetime
) -> None:
    llm = ScriptedLlm([final() for _ in range(10)])
    orch = make_orch(llm=llm, daily_spend_limit=Decimal("0.000001"))
    for m in backlog(make_msg, 10):
        await orch.on_message(m)
    for n in range(3):
        await orch.tick(now + timedelta(minutes=5, seconds=5 * n))
    assert len(llm.requests) == 2 and len(await drafted(repo, 10)) == 2


async def test_a_backlog_after_the_midnight_unpause_keeps_ticks_short(
    make_orch: MakeOrch, repo: Repo, make_msg: MakeMsg, clock: Clock
) -> None:
    """Each draft takes four simulated minutes: a tick of more than three would be taken
    as hung and the process killed."""
    await repo.bump_counter(f"spend:{day_key(clock.t)}", Decimal("5.01"))
    monotonic = [0.0]
    state = TickState(clock=lambda: monotonic[0])
    alive: list[bool] = []
    llm = ScriptedLlm([final() for _ in range(10)])

    async def four_minutes(_: int) -> None:
        monotonic[0] += 240
        alive.append(state.alive())

    llm.hook = four_minutes
    orch = make_orch(llm=llm, daily_spend_limit=Decimal(5))
    for m in backlog(make_msg, 10):
        await orch.on_message(m)
    await orch.tick(clock.t + timedelta(minutes=5))
    assert llm.requests == []
    clock.t = local_midnight(clock.t, 1) + timedelta(minutes=1)
    await run_ticks(orch, interval=0, iterations=5, state=state)
    assert len(llm.requests) == 10 and len(await drafted(repo, 10)) == 10
    assert alive == [True] * 10
