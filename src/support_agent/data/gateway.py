import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import asyncpg

Row = dict[str, Any]
if TYPE_CHECKING:  # asyncpg.Pool is generic only in the stubs
    Pool = asyncpg.Pool[asyncpg.Record]
else:
    Pool = asyncpg.Pool
T = TypeVar("T")

log = logging.getLogger(__name__)


class DataUnavailable(Exception):
    def __init__(self, source: str) -> None:
        super().__init__(f"data source unavailable: {source}")
        self.source = source


class Gateway(Protocol):
    async def customer_by_telegram(self, telegram_id: int) -> list[Row]: ...
    async def customer_by_link_id(self, link_id: str) -> list[Row]: ...
    async def customer_subscriptions(self, telegram_id: int) -> list[Row]: ...
    async def customer_subscription_by_link_id(self, link_id: str) -> list[Row]: ...
    async def customer_transactions(self, telegram_id: int, limit: int) -> list[Row]: ...
    async def active_tariffs(self) -> list[Row]: ...
    async def trial_days(self) -> int | None: ...
    async def subscription_devices(self, link_id: str) -> list[Row]: ...
    async def subscription_requests(self, link_id: str, limit: int) -> list[Row]: ...
    async def subscription_activity(self, link_id: str) -> list[Row]: ...
    async def locations(self) -> list[Row]: ...
    async def nodes_status(self) -> list[Row]: ...


async def _init_connection(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec("json", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


class DataGateway:
    """Read-only access to the support_agent functions in the bot and panel DBs."""

    def __init__(self, bot_dsn: str, panel_dsn: str, timeout: float = 5.0) -> None:
        self._dsns = {"bot": bot_dsn, "panel": panel_dsn}
        self._pools: dict[str, Pool] = {}
        self._lock = asyncio.Lock()
        self._timeout = timeout

    async def _pool(self, source: str) -> Pool:
        async with self._lock:
            pool = self._pools.get(source)
            if pool is None:
                pool = await asyncpg.create_pool(
                    self._dsns[source], min_size=0, max_size=2, init=_init_connection
                )
                self._pools[source] = pool
            return pool

    async def _run(self, source: str, op: Callable[[Pool], Awaitable[T]]) -> T:
        try:
            async with asyncio.timeout(self._timeout):
                return await op(await self._pool(source))
        except Exception as e:
            # Any failure of the driver or the source; CancelledError is not an Exception.
            # The class only: driver messages can quote query values.
            log.warning("%s unavailable: %s", source, type(e).__name__)
            raise DataUnavailable(source) from e

    async def _fetch(self, source: str, query: str, *args: object) -> list[Row]:
        rows = await self._run(source, lambda pool: pool.fetch(query, *args))
        return [dict(r) for r in rows]

    async def close(self) -> None:
        async with self._lock:
            pools, self._pools = list(self._pools.values()), {}
        for pool in pools:
            await pool.close()

    async def customer_by_telegram(self, telegram_id: int) -> list[Row]:
        return await self._fetch(
            "bot", "select * from support_agent.customer_by_telegram($1)", telegram_id
        )

    async def customer_by_link_id(self, link_id: str) -> list[Row]:
        return await self._fetch(
            "bot", "select * from support_agent.customer_by_link_id($1)", link_id
        )

    async def customer_subscriptions(self, telegram_id: int) -> list[Row]:
        return await self._fetch(
            "bot", "select * from support_agent.customer_subscriptions($1)", telegram_id
        )

    async def customer_subscription_by_link_id(self, link_id: str) -> list[Row]:
        return await self._fetch(
            "bot", "select * from support_agent.customer_subscription_by_link_id($1)", link_id
        )

    async def customer_transactions(self, telegram_id: int, limit: int) -> list[Row]:
        return await self._fetch(
            "bot", "select * from support_agent.customer_transactions($1, $2)", telegram_id, limit
        )

    async def active_tariffs(self) -> list[Row]:
        return await self._fetch("bot", "select * from support_agent.active_tariffs()")

    async def trial_days(self) -> int | None:
        value: int | None = await self._run(
            "bot", lambda pool: pool.fetchval("select support_agent.trial_days()")
        )
        return value

    async def subscription_devices(self, link_id: str) -> list[Row]:
        return await self._fetch(
            "panel", "select * from support_agent.subscription_devices($1)", link_id
        )

    async def subscription_requests(self, link_id: str, limit: int) -> list[Row]:
        return await self._fetch(
            "panel", "select * from support_agent.subscription_requests($1, $2)", link_id, limit
        )

    async def subscription_activity(self, link_id: str) -> list[Row]:
        return await self._fetch(
            "panel", "select * from support_agent.subscription_activity($1)", link_id
        )

    async def locations(self) -> list[Row]:
        return await self._fetch("panel", "select * from support_agent.locations()")

    async def nodes_status(self) -> list[Row]:
        return await self._fetch("panel", "select * from support_agent.nodes_status()")
