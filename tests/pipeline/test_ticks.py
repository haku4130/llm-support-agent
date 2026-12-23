from datetime import datetime

import pytest

from support_agent.pipeline.ticks import run_ticks


class FlakyOrch:
    def __init__(self) -> None:
        self.ticks: list[datetime] = []

    def now(self) -> datetime:
        return datetime(2026, 11, 8, 12, 0).astimezone()

    async def tick(self, now: datetime) -> None:
        self.ticks.append(now)
        if len(self.ticks) == 1:
            raise RuntimeError("boom")


async def test_tick_errors_are_logged_and_loop_continues(caplog: pytest.LogCaptureFixture) -> None:
    orch = FlakyOrch()
    await run_ticks(orch, interval=0, iterations=3)
    assert len(orch.ticks) == 3
    assert "boom" in caplog.text
