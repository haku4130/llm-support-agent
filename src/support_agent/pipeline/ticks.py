import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 10
# Longer than any draft should take: a tick past this is taken as hung.
MAX_TICK_SECONDS = 15 * 60
HEARTBEAT_LOG_SECONDS = 300


class TickLoopDown(RuntimeError):
    """The tick loop is hung or gone: the process exits, so compose restarts it."""


class Ticking(Protocol):
    def now(self) -> datetime: ...

    async def tick(self, now: datetime) -> None: ...


class TickState:
    """What the heartbeat writer knows of the tick loop: whether it runs, and since when the
    current tick has been in progress."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.running = False
        self.tick_since: float | None = None

    def alive(self, max_tick: float = MAX_TICK_SECONDS) -> bool:
        if not self.running:
            return False
        return self.tick_since is None or self.clock() - self.tick_since <= max_tick


async def run_ticks(
    orch: Ticking,
    interval: float = 5,
    iterations: int | None = None,
    state: TickState | None = None,
) -> None:
    """Ticks every `interval` seconds; a failing tick is logged and the loop goes on."""
    state = state or TickState()
    state.running = True
    done = 0
    try:
        while iterations is None or done < iterations:
            state.tick_since = state.clock()
            try:
                await orch.tick(orch.now())
            except Exception:
                log.exception("tick failed")
            finally:
                state.tick_since = None
            done += 1
            if iterations is None or done < iterations:
                await asyncio.sleep(interval)
    finally:
        state.running = False


def _beat(path: Path) -> str:
    """The current UTC time, replaced atomically so the healthcheck never reads half a file."""
    stamp = datetime.now(UTC).isoformat()
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(stamp)
    os.replace(tmp, path)
    return stamp


async def write_heartbeat(
    path: Path,
    state: TickState,
    every: float = HEARTBEAT_SECONDS,
    max_tick: float = MAX_TICK_SECONDS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Rewrites the heartbeat every `every` seconds while the tick loop is alive, so a long
    draft keeps the container healthy. A hung or dead loop raises TickLoopDown: the process
    exits non-zero and compose restarts it, which it doesn't do for an unhealthy container.
    The first beat, and one in five minutes, is logged."""
    logged: float | None = None
    while True:
        if not state.alive(max_tick):
            if state.running:
                reason = f"a tick has run for over {max_tick:g} s"
            else:
                reason = "the tick loop is not running"
            log.error("%s, the heartbeat stops", reason)
            raise TickLoopDown(reason)
        try:
            stamp = _beat(path)
        except OSError:
            log.exception("writing the heartbeat failed")
        else:
            now = state.clock()
            if logged is None or now - logged >= HEARTBEAT_LOG_SECONDS:
                logged = now
                log.info("heartbeat %s", stamp)
        await sleep(every)
