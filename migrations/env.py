import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection

from support_agent.db.models import metadata
from support_agent.db.session import make_engine

config = context.config


def _url() -> str:
    url = context.get_x_argument(as_dictionary=True).get("url")
    if url:
        return url
    from support_agent.config import get_settings

    return get_settings().database_url


def _run(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


async def _run_online() -> None:
    engine = make_engine(_url())
    try:
        async with engine.connect() as conn:
            await conn.run_sync(_run)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    raise SystemExit("offline mode is not supported")

connection = config.attributes.get("connection")
if connection is not None:
    # Called from support_agent.db.session.upgrade_head inside a running event loop.
    _run(connection)
else:
    if config.config_file_name is not None:
        fileConfig(config.config_file_name)
    asyncio.run(_run_online())
