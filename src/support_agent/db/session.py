from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from support_agent.config import ALEMBIC_INI


def async_url(url: str | URL) -> URL:
    """Accepts a plain postgresql:// DSN and selects the asyncpg driver."""
    parsed = make_url(url)
    if parsed.drivername in ("postgres", "postgresql"):
        parsed = parsed.set(drivername="postgresql+asyncpg")
    return parsed


def make_engine(url: str | URL) -> AsyncEngine:
    return create_async_engine(async_url(url), pool_pre_ping=True)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


def _check_ini(ini: Path) -> None:
    if not ini.is_file():
        raise FileNotFoundError(f"alembic.ini not found at {ini}; set ALEMBIC_INI")


async def upgrade_head(engine: AsyncEngine, ini: Path = ALEMBIC_INI) -> None:
    _check_ini(ini)

    def run(connection: Connection) -> None:
        config = Config(ini)
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    async with engine.begin() as conn:
        await conn.run_sync(run)
