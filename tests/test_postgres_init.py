from collections.abc import Iterator
from pathlib import Path

import asyncpg
import pytest
from testcontainers.community.postgres import PostgresContainer

INIT = Path(__file__).resolve().parents[1] / "deploy" / "postgres-init.sh"
# A quote in the password checks that the script doesn't splice it into SQL.
PASSWORD = "s3cret'pw"


@pytest.fixture(scope="module")
def stack_postgres() -> Iterator[tuple[str, int]]:
    """Postgres with the init script, as compose runs it."""
    pg = (
        PostgresContainer("postgres:17.9", username="postgres", password="postgres")
        .with_env("SUPPORT_DB_PASSWORD", PASSWORD)
        .with_volume_mapping(str(INIT), "/docker-entrypoint-initdb.d/10-support-db.sh", "ro")
    )
    with pg:
        yield pg.get_container_host_ip(), int(pg.get_exposed_port(5432))


async def connect(server: tuple[str, int], user: str, password: str, db: str) -> asyncpg.Connection:
    host, port = server
    return await asyncpg.connect(host=host, port=port, user=user, password=password, database=db)


async def test_support_role_owns_the_support_db(stack_postgres: tuple[str, int]) -> None:
    conn = await connect(stack_postgres, "support", PASSWORD, "support")
    try:
        role = await conn.fetchrow(
            "select rolsuper, rolcreatedb, rolcreaterole from pg_roles where rolname = 'support'"
        )
        assert role is not None and not any(role.values())
        owner = await conn.fetchval(
            "select pg_get_userbyid(datdba) from pg_database where datname = 'support'"
        )
        assert owner == "support"
        await conn.execute("create table t (id int)")
    finally:
        await conn.close()


async def test_support_role_cannot_reach_the_admin_database(
    stack_postgres: tuple[str, int],
) -> None:
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        await connect(stack_postgres, "support", PASSWORD, "postgres")
