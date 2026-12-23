from datetime import datetime
from decimal import Decimal

from support_agent.db.repo import Case, Repo
from support_agent.pipeline.orchestrator import Orchestrator
from support_agent.weeks import OWNER_TZ, week_key
from tests.pipeline.conftest import Clock, FakeCards, MakeOrch

MONDAY = datetime(2026, 11, 9, 9, 30, tzinfo=OWNER_TZ)


async def test_not_customer_bumps_the_weekly_counter(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, clock: Clock
) -> None:
    await orch.mark_not_customer(awaiting_case.id)
    assert await repo.get_counter(f"not_customer:{week_key(clock.t)}") == Decimal(1)


async def test_refused_not_customer_does_not_count(
    orch: Orchestrator, awaiting_case: Case, repo: Repo, clock: Clock
) -> None:
    await orch.mark_not_customer(awaiting_case.id)
    await orch.mark_not_customer(awaiting_case.id)
    assert await repo.get_counter(f"not_customer:{week_key(clock.t)}") == Decimal(1)


async def test_tick_sends_the_weekly_summary_once(make_orch: MakeOrch, cards: FakeCards) -> None:
    orch = make_orch(weekly=True)
    await orch.tick(MONDAY)
    await orch.tick(MONDAY)
    assert len(cards.notifications) == 1
    assert "Итоги недели" in cards.notifications[0]


async def test_tick_before_monday_nine_sends_nothing(make_orch: MakeOrch, cards: FakeCards) -> None:
    orch = make_orch(weekly=True)
    await orch.tick(datetime(2026, 11, 9, 8, 0, tzinfo=OWNER_TZ))
    assert cards.notifications == []
