import uuid
from collections.abc import Callable

import asyncpg
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, text
from sqlalchemy.engine import URL

from support_agent.config import ALEMBIC_INI
from support_agent.db.session import make_engine


async def test_0004_records_earlier_progress_as_delivered_parts(server: URL) -> None:
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(
        host=server.host,
        port=server.port,
        user=server.username,
        password=server.password,
        database="postgres",
    )
    await admin.execute(f'create database "{name}"')
    engine = make_engine(server.set(database=name))

    def upgrade(revision: str) -> Callable[[Connection], None]:
        def run(connection: Connection) -> None:
            config = Config(ALEMBIC_INI)
            config.attributes["connection"] = connection
            command.upgrade(config, revision)

        return run

    try:
        async with engine.begin() as conn:
            await conn.run_sync(upgrade("0003"))
            await conn.execute(
                text(
                    "insert into conversations (id, channel, thread_id, sender_json) "
                    "values (1, 'telegram_dm', '1', '{}')"
                )
            )
            await conn.execute(
                text(
                    "insert into cases (conversation_id, kind, status, sent_count) values "
                    "(1, 'reply', 'sent', 2), (1, 'followup', 'awaiting_owner', 0)"
                )
            )
        async with engine.begin() as conn:
            await conn.run_sync(upgrade("head"))
            rows = (
                await conn.execute(
                    text("select sent_count, delivered_parts from cases order by id")
                )
            ).all()
        assert [tuple(r) for r in rows] == [(2, [0, 1]), (0, [])]
    finally:
        await engine.dispose()
        await admin.execute(f'drop database "{name}" with (force)')
        await admin.close()


async def test_0005_allows_superseded_and_its_downgrade_dismisses(server: URL) -> None:
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(
        host=server.host,
        port=server.port,
        user=server.username,
        password=server.password,
        database="postgres",
    )
    await admin.execute(f'create database "{name}"')
    engine = make_engine(server.set(database=name))

    def migrate(step: Callable[[Config], None]) -> Callable[[Connection], None]:
        def run(connection: Connection) -> None:
            config = Config(ALEMBIC_INI)
            config.attributes["connection"] = connection
            step(config)

        return run

    try:
        async with engine.begin() as conn:
            await conn.run_sync(migrate(lambda c: command.upgrade(c, "0005")))
            await conn.execute(
                text(
                    "insert into conversations (id, channel, thread_id, sender_json) "
                    "values (1, 'telegram_dm', '1', '{}')"
                )
            )
            await conn.execute(
                text(
                    "insert into cases (conversation_id, kind, status) "
                    "values (1, 'followup', 'superseded')"
                )
            )
        async with engine.begin() as conn:
            await conn.run_sync(migrate(lambda c: command.downgrade(c, "0004")))
            status = await conn.scalar(text("select status from cases"))
            definition = await conn.scalar(
                text(
                    "select pg_get_constraintdef(oid) from pg_constraint "
                    "where conname = 'ck_cases_ck_cases_status'"
                )
            )
            names = (
                await conn.execute(
                    text("select conname from pg_constraint where conname like 'ck_cases_%'")
                )
            ).scalars()
        assert status == "dismissed" and "superseded" not in definition
        assert sorted(names) == ["ck_cases_ck_cases_kind", "ck_cases_ck_cases_status"]
    finally:
        await engine.dispose()
        await admin.execute(f'drop database "{name}" with (force)')
        await admin.close()
