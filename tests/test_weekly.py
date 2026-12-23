import asyncio
import itertools
import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import insert

from support_agent.db.models import cases, conversations, messages
from support_agent.db.repo import Repo, WeeklyStats
from support_agent.domain import CaseKind, CaseStatus, Direction
from support_agent.observability.weekly import maybe_send_weekly, render_weekly
from support_agent.weeks import OWNER_TZ, week_key
from tests.db import conftest as db
from tests.db.conftest import SILENCE

db_url, repo, repo2 = db.db_url, db.repo, db.repo2

WEEK_START = datetime(2026, 11, 2, 0, 0, tzinfo=OWNER_TZ)
WEEK_END = datetime(2026, 11, 9, 0, 0, tzinfo=OWNER_TZ)
MONDAY_MORNING = datetime(2026, 11, 9, 9, 30, tzinfo=OWNER_TZ)
_ids = itertools.count(1)


class Cards:
    def __init__(self) -> None:
        self.plain_messages: list[str] = []
        self.fail = 0
        self.delay = 0.0

    async def notify_strict(self, text: str) -> None:
        await asyncio.sleep(self.delay)
        if self.fail:
            self.fail -= 1
            raise RuntimeError("telegram down")
        self.plain_messages.append(text)


async def add_case(
    repo: Repo,
    status: CaseStatus,
    *,
    at: datetime = WEEK_START + timedelta(days=1),
    kind: CaseKind = CaseKind.REPLY,
    remarks: tuple[str, ...] = (),
    findings: list[dict[str, str]] | None = None,
    trace: dict[str, Any] | None = None,
    drafted: bool = True,
) -> int:
    n = next(_ids)
    async with repo._sessionmaker() as s, s.begin():
        conv = await s.scalar(
            insert(conversations)
            .values(channel="telegram_dm", thread_id=str(n), sender_json={"telegram_id": n})
            .returning(conversations.c.id)
        )
        return int(
            await s.scalar(
                insert(cases)
                .values(
                    conversation_id=conv,
                    kind=kind,
                    status=status,
                    created_at=at,
                    remark_history_json=list(remarks),
                    findings_json=findings,
                    trace_json=trace,
                    draft_json={"messages": ["x"]} if drafted else None,
                )
                .returning(cases.c.id)
            )
            or 0
        )


async def add_noise(repo: Repo, at: datetime, *, noise: bool = True, inbound: bool = True) -> None:
    case_id = await add_case(repo, CaseStatus.DISMISSED, at=at)
    async with repo._sessionmaker() as s, s.begin():
        conv = await s.scalar(
            cases.select().with_only_columns(cases.c.conversation_id).where(cases.c.id == case_id)
        )
        await s.execute(
            insert(messages).values(
                conversation_id=conv,
                direction=Direction.INBOUND if inbound else Direction.OUTBOUND,
                masked_text="hi",
                is_noise=noise,
                created_at=at,
            )
        )


@pytest.fixture
async def repo_with_week(repo: Repo) -> Repo:
    for _ in range(6):
        await add_case(repo, CaseStatus.SENT)
    for _ in range(2):
        await add_case(repo, CaseStatus.SENT, remarks=("короче",))
    await add_case(repo, CaseStatus.OWNER_REPLIED)
    await add_case(repo, CaseStatus.DISMISSED)
    return repo


@pytest.fixture
def stats() -> WeeklyStats:
    return WeeklyStats(
        cases=10,
        sent_as_is=6,
        sent_after_remarks=2,
        owner_replied=1,
        dismissed=1,
        blocked=0,
        wrong_facts=1,
        median_latency_s=90.0,
        noise_messages=4,
        spend_usd=Decimal("1.5"),
        early_starts=2,
        early_premature=1,
    )


async def test_share_without_edits(repo_with_week: Repo) -> None:
    s = await repo_with_week.weekly_stats(WEEK_START, WEEK_END)
    assert (s.cases, s.sent_as_is, s.sent_after_remarks) == (10, 6, 2)
    assert (s.owner_replied, s.dismissed) == (1, 1)


def test_render_has_all_metrics(stats: WeeklyStats) -> None:
    text = render_weekly(stats)
    for part in ("60%", "неверных фактов", "задержка", "$"):
        assert part in text
    assert "отправлено без правок: 6 из 10 (60%)" in text
    assert "медианная задержка: 1.5 мин" in text
    assert "расход: $1.50" in text
    assert "<" not in text


def test_render_has_the_early_start_line(stats: WeeklyStats) -> None:
    lines = render_weekly(stats).split("\n")
    i = next(i for i, line in enumerate(lines) if line.startswith("медианная задержка"))
    assert lines[i + 1] == "ранних стартов: 2, клиент дописал: 1"


async def test_sent_once_per_week(repo: Repo) -> None:
    cards = Cards()
    await maybe_send_weekly(repo, cards, MONDAY_MORNING)
    await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(hours=1))
    assert len(cards.plain_messages) == 1


async def test_next_week_sends_again(repo: Repo) -> None:
    cards = Cards()
    await maybe_send_weekly(repo, cards, MONDAY_MORNING)
    await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(days=7))
    assert len(cards.plain_messages) == 2


@pytest.mark.parametrize(
    "now",
    [
        datetime(2026, 11, 9, 8, 59, tzinfo=OWNER_TZ),
        datetime(2026, 11, 2, 8, 59, tzinfo=OWNER_TZ),
    ],
)
async def test_not_sent_before_monday_nine(repo: Repo, now: datetime) -> None:
    cards = Cards()
    assert not await maybe_send_weekly(repo, cards, now)
    assert cards.plain_messages == []


async def test_monday_time_is_owner_time_not_utc(repo: Repo) -> None:
    cards = Cards()
    # 08:30 UTC is 09:30 in Berlin
    await maybe_send_weekly(repo, cards, datetime(2026, 11, 9, 8, 30, tzinfo=UTC))
    assert len(cards.plain_messages) == 1


async def test_zero_cases(repo: Repo) -> None:
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert s == WeeklyStats(0, 0, 0, 0, 0, 0, 0, None, 0, Decimal(0), 0, 0)
    text = render_weekly(s)
    assert "отправлено без правок: 0 из 0 (—)" in text
    assert "медианная задержка: нет данных" in text
    assert "расход: $0.00" in text


async def test_cases_outside_window_kind_and_status_are_ignored(repo: Repo) -> None:
    await add_case(repo, CaseStatus.SENT, at=WEEK_START - timedelta(seconds=1))
    await add_case(repo, CaseStatus.SENT, at=WEEK_END)
    await add_case(repo, CaseStatus.SENT, at=WEEK_START)
    await add_case(repo, CaseStatus.NOT_CUSTOMER)
    await add_case(repo, CaseStatus.SUPERSEDED, kind=CaseKind.FOLLOWUP)
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.cases, s.sent_as_is) == (1, 1)


async def test_followups_count_as_cases(repo: Repo) -> None:
    parent = await add_case(repo, CaseStatus.SENT)
    assert parent
    await add_case(repo, CaseStatus.SENT, kind=CaseKind.FOLLOWUP)
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).cases == 2


async def test_open_cases_count_but_are_not_sent(repo: Repo) -> None:
    await add_case(repo, CaseStatus.AWAITING_OWNER)
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.cases, s.sent_as_is, s.sent_after_remarks) == (1, 0, 0)


async def test_blocked_counts_cases_with_a_block_finding(repo: Repo) -> None:
    block = {"rule": "r", "severity": "block", "detail": "d"}
    warn = {"rule": "r", "severity": "warn", "detail": "d"}
    await add_case(repo, CaseStatus.AWAITING_OWNER, findings=[warn, block])
    await add_case(repo, CaseStatus.AWAITING_OWNER, findings=[warn])
    await add_case(repo, CaseStatus.AWAITING_OWNER, findings=[])
    await add_case(repo, CaseStatus.AWAITING_OWNER)
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).blocked == 1


async def test_wrong_facts_are_remarks_starting_with_fact(repo: Repo) -> None:
    await add_case(
        repo,
        CaseStatus.SENT,
        remarks=("  ФАКТ: слотов 5", "Факт:слотов 3", "не факт: а так", "короче", "факт"),
    )
    await add_case(repo, CaseStatus.SENT, remarks=("факт: цена",))
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).wrong_facts == 3


async def test_median_latency_over_drafted_cases(repo: Repo) -> None:
    for latency in (60, 120, 600):
        await add_case(repo, CaseStatus.SENT, trace={"latency_s": latency, "cost_usd": "0.1"})
    await add_case(repo, CaseStatus.COLLECTING, drafted=False)
    await add_case(repo, CaseStatus.SENT, trace={"latency_s": None, "cost_usd": "0.1"})
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert s.median_latency_s == 120


async def test_reopened_cases_stay_out_of_the_latency(repo: Repo) -> None:
    for latency in (60, 120):
        await add_case(repo, CaseStatus.SENT, trace={"latency_s": latency})
    await add_case(repo, CaseStatus.SENT, trace={"latency_s": 3600, "reopened": True})
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).median_latency_s == 90


async def test_median_latency_of_two_is_their_mean(repo: Repo) -> None:
    for latency in (60, 120):
        await add_case(repo, CaseStatus.SENT, trace={"latency_s": latency})
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).median_latency_s == 90


async def test_no_latency_without_drafts(repo: Repo) -> None:
    await add_case(repo, CaseStatus.COLLECTING, drafted=False)
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).median_latency_s is None


async def test_noise_counts_inbound_noise_messages_in_the_window(repo: Repo) -> None:
    at = WEEK_START + timedelta(days=2)
    await add_noise(repo, at)
    await add_noise(repo, at)
    await add_noise(repo, at, noise=False)
    await add_noise(repo, at, inbound=False)
    await add_noise(repo, WEEK_END + timedelta(hours=1))
    assert (await repo.weekly_stats(WEEK_START, WEEK_END)).noise_messages == 2


async def test_spend_sums_case_costs_and_eval_runs(repo: Repo) -> None:
    await add_case(repo, CaseStatus.SENT, trace={"cost_usd": "0.0125"})
    await add_case(repo, CaseStatus.SENT, trace={"cost_usd": "0.0250"})
    await add_case(repo, CaseStatus.SENT, at=WEEK_END, trace={"cost_usd": "9"})
    await repo.bump_counter(f"eval_spend:{week_key(WEEK_START)}", Decimal("2.40"))
    await repo.bump_counter(f"eval_spend:{week_key(WEEK_END)}", Decimal("7"))
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert s.spend_usd == Decimal("2.4375")


async def test_not_customer_counter_adds_to_dismissed(repo: Repo) -> None:
    await add_case(repo, CaseStatus.DISMISSED)
    await repo.bump_counter(f"not_customer:{week_key(WEEK_START)}")
    await repo.bump_counter(f"not_customer:{week_key(WEEK_START)}")
    await repo.bump_counter(f"not_customer:{week_key(WEEK_END)}")
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.cases, s.dismissed) == (1, 3)


async def test_dismissed_case_later_answered_is_owner_replied(repo: Repo) -> None:
    await add_case(repo, CaseStatus.DISMISSED)
    case_id = await add_case(repo, CaseStatus.DISMISSED)
    async with repo._sessionmaker() as s, s.begin():
        await s.execute(
            cases.update().where(cases.c.id == case_id).values(status=CaseStatus.OWNER_REPLIED)
        )
    stats = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (stats.owner_replied, stats.dismissed) == (1, 1)


async def test_counters_accumulate_and_default_to_zero(repo: Repo) -> None:
    assert await repo.get_counter("x") == 0
    await repo.bump_counter("x", Decimal("0.10"))
    await repo.bump_counter("x", Decimal("0.20"))
    await repo.bump_counter("x")
    assert await repo.get_counter("x") == Decimal("1.30")


async def test_state_roundtrip(repo: Repo) -> None:
    assert await repo.get_state("k") is None
    await repo.set_state("k", {"a": 1})
    await repo.set_state("k", {"a": 2})
    assert await repo.get_state("k") == {"a": 2}


@pytest.mark.parametrize(
    ("now", "first_in", "last_in", "first_out", "last_out"),
    [
        # Sunday 2026-10-25: summer time ends, the reported week is 25 hours of 7 days + 1h
        (
            datetime(2026, 10, 26, 9, 30, tzinfo=OWNER_TZ),
            datetime(2026, 10, 18, 22, 0, tzinfo=UTC),
            datetime(2026, 10, 25, 22, 59, tzinfo=UTC),
            datetime(2026, 10, 18, 21, 59, tzinfo=UTC),
            datetime(2026, 10, 25, 23, 0, tzinfo=UTC),
        ),
        # Sunday 2027-03-28: summer time starts
        (
            datetime(2027, 3, 29, 9, 30, tzinfo=OWNER_TZ),
            datetime(2027, 3, 21, 23, 0, tzinfo=UTC),
            datetime(2027, 3, 28, 21, 59, tzinfo=UTC),
            datetime(2027, 3, 21, 22, 59, tzinfo=UTC),
            datetime(2027, 3, 28, 22, 0, tzinfo=UTC),
        ),
    ],
)
async def test_window_is_monday_to_monday_in_local_time_across_dst(
    repo: Repo,
    now: datetime,
    first_in: datetime,
    last_in: datetime,
    first_out: datetime,
    last_out: datetime,
) -> None:
    for at in (first_in, last_in, first_out, last_out):
        await add_case(repo, CaseStatus.SENT, at=at)
    cards = Cards()
    await maybe_send_weekly(repo, cards, now)
    assert "кейсов: 2\n" in cards.plain_messages[0]


async def test_concurrent_calls_send_once(repo: Repo, repo2: Repo) -> None:
    cards = Cards()
    cards.delay = 0.05
    await asyncio.gather(
        maybe_send_weekly(repo, cards, MONDAY_MORNING),
        maybe_send_weekly(repo2, cards, MONDAY_MORNING),
    )
    assert len(cards.plain_messages) == 1


async def test_failed_send_is_retried_after_the_backoff(repo: Repo) -> None:
    cards = Cards()
    cards.fail = 1
    assert not await maybe_send_weekly(repo, cards, MONDAY_MORNING)
    assert cards.plain_messages == []
    assert not await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(minutes=14))
    assert await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(minutes=16))
    assert len(cards.plain_messages) == 1
    assert not await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(hours=2))


async def test_a_wednesday_tick_sends_the_week_missed_on_monday(repo_with_week: Repo) -> None:
    cards = Cards()
    assert await maybe_send_weekly(repo_with_week, cards, MONDAY_MORNING + timedelta(days=2))
    assert "отправлено без правок: 6 из 10 (60%)" in cards.plain_messages[0]


async def test_a_sunday_tick_reports_the_week_before_this_monday(repo_with_week: Repo) -> None:
    await add_case(repo_with_week, CaseStatus.SENT, at=MONDAY_MORNING + timedelta(days=1))
    cards = Cards()
    sunday = datetime(2026, 11, 15, 23, 0, tzinfo=OWNER_TZ)
    assert await maybe_send_weekly(repo_with_week, cards, sunday)
    assert "кейсов: 10\n" in cards.plain_messages[0]
    assert not await maybe_send_weekly(repo_with_week, cards, sunday + timedelta(minutes=30))
    assert await maybe_send_weekly(repo_with_week, cards, MONDAY_MORNING + timedelta(days=7))
    assert "кейсов: 1\n" in cards.plain_messages[1]


async def test_a_crashed_claim_is_retaken_after_ten_minutes(repo: Repo) -> None:
    key = f"weekly_sent:{week_key(WEEK_START)}"
    await repo.set_state(key, {"state": "sending", "at": MONDAY_MORNING.isoformat()})
    cards = Cards()
    assert not await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(minutes=9))
    assert await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(minutes=11))
    assert (await repo.get_state(key) or {})["state"] == "sent"


async def test_sent_state_is_final(repo: Repo) -> None:
    cards = Cards()
    await maybe_send_weekly(repo, cards, MONDAY_MORNING)
    key = f"weekly_sent:{week_key(WEEK_START)}"
    assert (await repo.get_state(key) or {})["state"] == "sent"
    assert not await maybe_send_weekly(repo, cards, MONDAY_MORNING + timedelta(days=3))


async def test_unparseable_cost_is_skipped_with_a_warning(
    repo: Repo, caplog: pytest.LogCaptureFixture
) -> None:
    await add_case(repo, CaseStatus.SENT, trace={"cost_usd": "0.5", "latency_s": 60})
    await add_case(repo, CaseStatus.SENT, trace={"cost_usd": "abc", "latency_s": "x"})
    await add_case(repo, CaseStatus.SENT, trace={"cost_usd": "NaN"})
    with caplog.at_level(logging.WARNING):
        s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert s.spend_usd == Decimal("0.5") and s.median_latency_s == 60
    assert "unparseable cost_usd" in caplog.text


async def test_sent_summary_reports_the_previous_week(repo_with_week: Repo) -> None:
    cards = Cards()
    await maybe_send_weekly(repo_with_week, cards, MONDAY_MORNING)
    assert "отправлено без правок: 6 из 10 (60%)" in cards.plain_messages[0]


T = WEEK_START + timedelta(days=1, hours=10)


async def add_inbound(repo: Repo, case_id: int, at: datetime, *, noise: bool = False) -> None:
    async with repo._sessionmaker() as s, s.begin():
        conv = await s.scalar(
            cases.select().with_only_columns(cases.c.conversation_id).where(cases.c.id == case_id)
        )
        await s.execute(
            insert(messages).values(
                conversation_id=conv,
                case_id=case_id,
                direction=Direction.INBOUND,
                masked_text="hi",
                is_noise=noise,
                created_at=at,
            )
        )


async def readiness_case(
    repo: Repo, *, start: bool, later: tuple[tuple[timedelta, bool], ...] = ()
) -> int:
    """A collecting case with one message at T and a readiness verdict; `later` are messages
    after the verdict as (offset from T, is_noise)."""
    case_id = await add_case(repo, CaseStatus.COLLECTING, at=T, drafted=False)
    async with repo._sessionmaker() as s, s.begin():
        await s.execute(cases.update().where(cases.c.id == case_id).values(due_at=T + SILENCE))
    await add_inbound(repo, case_id, T)
    assert (
        await repo.record_readiness(
            case_id,
            inbound_seen=1,
            received_at=T,
            entry={"at": T.isoformat(), "ready": True},
            start=start,
        )
        is start
    )
    for offset, noise in later:
        await add_inbound(repo, case_id, T + offset, noise=noise)
    return case_id


async def test_early_starts_are_counted(repo: Repo) -> None:
    await readiness_case(repo, start=True)
    await readiness_case(repo, start=True, later=((timedelta(seconds=30), False),))
    await readiness_case(repo, start=False)
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.early_starts, s.early_premature) == (2, 1)


async def test_noise_after_an_early_start_is_not_premature(repo: Repo) -> None:
    await readiness_case(repo, start=True, later=((timedelta(seconds=10), True),))
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.early_starts, s.early_premature) == (1, 0)


async def test_message_after_the_silence_is_not_premature(repo: Repo) -> None:
    await readiness_case(repo, start=True, later=((timedelta(seconds=61), False),))
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.early_starts, s.early_premature) == (1, 0)


async def test_bad_readiness_entry_is_skipped(repo: Repo) -> None:
    await add_case(
        repo,
        CaseStatus.SENT,
        trace={"readiness": ["x", {"started": True, "at": "nope"}]},
    )
    s = await repo.weekly_stats(WEEK_START, WEEK_END)
    assert (s.early_starts, s.early_premature) == (0, 0)


async def test_readiness_spend_is_in_the_weekly_spend(repo: Repo) -> None:
    before = (await repo.weekly_stats(WEEK_START, WEEK_END)).spend_usd
    await repo.bump_counter(f"readiness_spend:{week_key(WEEK_START)}", Decimal("0.01"))
    after = (await repo.weekly_stats(WEEK_START, WEEK_END)).spend_usd
    assert after - before == Decimal("0.01")
