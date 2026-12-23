import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path

import asyncpg
import pytest
from testcontainers.community.postgres import PostgresContainer

SQL_DIR = Path(__file__).parent
DEPLOY_SQL = Path(__file__).parents[2] / "deploy" / "sql"
SUPPORT_AGENT_PASSWORD = "support-agent-test"


@dataclass(frozen=True)
class Server:
    host: str
    port: int
    superuser: str
    password: str


@dataclass(frozen=True)
class Database:
    server: Server
    name: str


def _start(image: str) -> Iterator[Server]:
    with PostgresContainer(image, username="postgres", password="postgres") as pg:
        yield Server(
            host=pg.get_container_host_ip(),
            port=int(pg.get_exposed_port(5432)),
            superuser="postgres",
            password="postgres",
        )


@pytest.fixture(scope="session")
def bot_server() -> Iterator[Server]:
    yield from _start("postgres:15-alpine")


@pytest.fixture(scope="session")
def panel_server() -> Iterator[Server]:
    yield from _start("postgres:17-alpine")


async def _connect(db: Database, user: str, password: str) -> asyncpg.Connection:
    return await asyncpg.connect(
        host=db.server.host, port=db.server.port, user=user, password=password, database=db.name
    )


async def _fresh_database(server: Server, fixtures: str, functions: str) -> AsyncIterator[Database]:
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(
        host=server.host,
        port=server.port,
        user=server.superuser,
        password=server.password,
        database="postgres",
    )
    await admin.execute(f'create database "{name}"')
    db = Database(server, name)
    try:
        owner = await _connect(db, server.superuser, server.password)
        await owner.execute((SQL_DIR / fixtures).read_text())
        await owner.execute((DEPLOY_SQL / functions).read_text())
        await owner.execute(f"alter role support_agent password '{SUPPORT_AGENT_PASSWORD}'")
        await owner.close()
        yield db
    finally:
        await admin.execute(f'drop database "{name}" with (force)')
        await admin.close()


@pytest.fixture
async def bot_db(bot_server: Server) -> AsyncIterator[Database]:
    async for db in _fresh_database(bot_server, "fixtures_bot.sql", "bot_functions.sql"):
        yield db


@pytest.fixture
async def panel_db(panel_server: Server) -> AsyncIterator[Database]:
    async for db in _fresh_database(panel_server, "fixtures_panel.sql", "panel_functions.sql"):
        yield db


async def _as(db: Database, user: str, password: str) -> AsyncIterator[asyncpg.Connection]:
    conn = await _connect(db, user, password)
    try:
        yield conn
    finally:
        await conn.close()


@pytest.fixture
async def bot_db_as_owner(bot_db: Database) -> AsyncIterator[asyncpg.Connection]:
    async for conn in _as(bot_db, bot_db.server.superuser, bot_db.server.password):
        yield conn


@pytest.fixture
async def bot_db_as_support_agent(bot_db: Database) -> AsyncIterator[asyncpg.Connection]:
    async for conn in _as(bot_db, "support_agent", SUPPORT_AGENT_PASSWORD):
        yield conn


@pytest.fixture
async def panel_db_as_owner(panel_db: Database) -> AsyncIterator[asyncpg.Connection]:
    async for conn in _as(panel_db, panel_db.server.superuser, panel_db.server.password):
        yield conn


@pytest.fixture
async def panel_db_as_support_agent(panel_db: Database) -> AsyncIterator[asyncpg.Connection]:
    async for conn in _as(panel_db, "support_agent", SUPPORT_AGENT_PASSWORD):
        yield conn


@pytest.fixture(params=["bot", "panel"])
async def kind_and_owner_conn(
    request: pytest.FixtureRequest, bot_server: Server, panel_server: Server
) -> AsyncIterator[tuple[str, asyncpg.Connection]]:
    kind: str = request.param
    server, fixtures, functions = (
        (bot_server, "fixtures_bot.sql", "bot_functions.sql")
        if kind == "bot"
        else (panel_server, "fixtures_panel.sql", "panel_functions.sql")
    )
    async for db in _fresh_database(server, fixtures, functions):
        async for conn in _as(db, server.superuser, server.password):
            yield kind, conn
