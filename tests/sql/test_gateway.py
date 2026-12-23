import asyncio
import logging
import socket
from collections.abc import AsyncIterator

import asyncpg
import pytest

from support_agent.data.gateway import DataGateway, DataUnavailable
from tests.sql.conftest import SUPPORT_AGENT_PASSWORD, Database


def _dsn(db: Database) -> str:
    return f"postgresql://support_agent:{SUPPORT_AGENT_PASSWORD}@{db.server.host}:{db.server.port}/{db.name}"


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
    return port


@pytest.fixture
async def gateway(bot_db: Database, panel_db: Database) -> AsyncIterator[DataGateway]:
    gw = DataGateway(_dsn(bot_db), _dsn(panel_db))
    try:
        yield gw
    finally:
        await gw.close()


async def test_bot_functions(gateway: DataGateway) -> None:
    (customer,) = await gateway.customer_by_telegram(111)
    assert customer["user_id"] == 1 and customer["balance_minor"] == 15000
    assert await gateway.customer_by_telegram(999) == []
    assert [o["user_id"] for o in await gateway.customer_by_link_id("xyz")] == [2]
    subs = await gateway.customer_subscriptions(111)
    assert [s["link_id"] for s in subs] == ["abc", "abd"]
    (by_short,) = await gateway.customer_subscription_by_link_id("abd")
    assert by_short["is_trial"] is True
    assert len(await gateway.customer_transactions(111, 20)) == 20
    tariffs = await gateway.active_tariffs()
    assert tariffs[0]["prices_by_days"] == {"30": 30000, "90": 80000}
    assert await gateway.trial_days() == 3


async def test_panel_functions(gateway: DataGateway) -> None:
    (device,) = await gateway.subscription_devices("abc")
    assert device["device_model"] == "iPhone 15" and "device_key" not in device
    assert len(await gateway.subscription_requests("abc", 50)) == 50
    (activity,) = await gateway.subscription_activity("abc")
    assert activity["node_name"] == "node-a"
    assert [loc["label"] for loc in await gateway.locations()] == ["PT fast", "IS old", "Hidden"]
    assert [n["name"] for n in await gateway.nodes_status()] == ["node-a", "node-b"]


async def test_parameters_are_not_interpolated(gateway: DataGateway) -> None:
    assert await gateway.subscription_devices("abc' or '1'='1") == []
    assert await gateway.customer_subscription_by_link_id("x'); select 1; --") == []


async def test_postgres_error_is_unavailable(
    gateway: DataGateway, bot_db_as_owner: asyncpg.Connection
) -> None:
    await bot_db_as_owner.execute("alter table users drop column balance_minor")
    with pytest.raises(DataUnavailable) as e:
        await gateway.customer_by_telegram(111)
    assert e.value.source == "bot"
    assert await gateway.trial_days() == 3


async def test_connection_error_is_unavailable(bot_db: Database) -> None:
    gw = DataGateway(_dsn(bot_db), f"postgresql://support_agent:x@127.0.0.1:{_closed_port()}/panel")
    try:
        with pytest.raises(DataUnavailable) as e:
            await gw.locations()
        assert e.value.source == "panel"
        assert await gw.trial_days() == 3
    finally:
        await gw.close()


async def test_wrong_password_is_unavailable(bot_db: Database) -> None:
    dsn = _dsn(bot_db).replace(SUPPORT_AGENT_PASSWORD, "wrong")
    gw = DataGateway(dsn, dsn)
    try:
        with pytest.raises(DataUnavailable) as e:
            await gw.trial_days()
        assert e.value.source == "bot"
    finally:
        await gw.close()


async def test_timeout_is_unavailable() -> None:
    accepted: list[asyncio.StreamWriter] = []

    async def silent(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        accepted.append(writer)

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    dsn = f"postgresql://support_agent:x@127.0.0.1:{port}/bot"
    gw = DataGateway(dsn, dsn, timeout=0.3)
    try:
        loop = asyncio.get_running_loop()
        start = loop.time()
        with pytest.raises(DataUnavailable) as e:
            await gw.subscription_devices("abc")
        assert e.value.source == "panel" and loop.time() - start < 3
    finally:
        await gw.close()
        for w in accepted:
            w.close()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    "error",
    [
        asyncpg.exceptions.InternalClientError("x"),
        asyncpg.ProtocolError("x"),
        RuntimeError("x"),
    ],
)
async def test_any_driver_error_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    async def broken(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(asyncpg, "create_pool", broken)
    gw = DataGateway("postgresql://x@127.0.0.1/bot", "postgresql://x@127.0.0.1/panel")
    with pytest.raises(DataUnavailable) as e:
        await gw.locations()
    assert e.value.source == "panel" and e.value.__cause__ is error


async def test_unavailable_logs_the_source_and_error_class_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def broken(*args: object, **kwargs: object) -> None:
        raise asyncpg.exceptions.InternalClientError("detail: telegram_id 111222333")

    monkeypatch.setattr(asyncpg, "create_pool", broken)
    gw = DataGateway("postgresql://x@127.0.0.1/bot", "postgresql://x@127.0.0.1/panel")
    with caplog.at_level(logging.WARNING), pytest.raises(DataUnavailable):
        await gw.customer_by_telegram(111222333)
    assert "bot unavailable: InternalClientError" in caplog.text
    assert "111222333" not in caplog.text


async def test_cancellation_is_not_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    async def cancelled(*args: object, **kwargs: object) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncpg, "create_pool", cancelled)
    gw = DataGateway("postgresql://x@127.0.0.1/bot", "postgresql://x@127.0.0.1/panel")
    with pytest.raises(asyncio.CancelledError):
        await gw.trial_days()
