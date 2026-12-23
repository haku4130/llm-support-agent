import uuid
from pathlib import Path

import asyncpg
import pytest

DEPLOY_SQL = Path(__file__).parents[2] / "deploy" / "sql"
BOT_SQL = (DEPLOY_SQL / "bot_functions.sql").read_text()
PANEL_SQL = (DEPLOY_SQL / "panel_functions.sql").read_text()


BOT_FUNCTIONS = {
    "customer_by_telegram",
    "customer_by_link_id",
    "customer_subscriptions",
    "customer_subscription_by_link_id",
    "customer_transactions",
    "active_tariffs",
    "trial_days",
}
PANEL_FUNCTIONS = {
    "subscription_devices",
    "subscription_requests",
    "subscription_activity",
    "locations",
    "nodes_status",
}
BOT_COLUMNS = {
    "users": {"id", "telegram_id", "status", "balance_minor", "created_at"},
    "subscriptions": {
        "user_id",
        "status",
        "is_trial",
        "end_date",
        "device_limit",
        "link_id",
        "tariff_id",
    },
    "tariffs": {
        "id",
        "name",
        "is_active",
        "device_limit",
        "extra_device_minor",
        "device_limit_max",
        "prices_by_days",
    },
    "transactions": {
        "user_id",
        "type",
        "amount_minor",
        "completed",
        "payment_method",
        "created_at",
    },
    "service_settings": {"key", "value"},
}
PANEL_COLUMNS = {
    "users": {"id", "link_id"},
    "connection_activity": {"id", "online_at", "first_seen_at", "last_node_id"},
    "devices": {
        "user_id",
        "platform",
        "os_version",
        "device_model",
        "created_at",
        "updated_at",
    },
    "subscription_fetches": {
        "user_id",
        "user_agent",
        "config_format",
        "request_at",
    },
    "places": {
        "uuid",
        "label",
        "disabled",
        "hidden",
        "sort_order",
    },
    "location_groups": {"uuid", "name"},
    "location_group_items": {"group_id", "location_id"},
    "nodes": {
        "uuid",
        "name",
        "country_code",
        "online",
        "disabled",
        "changed_at",
    },
}
SECRETS = {
    "bot": ("users", "password_hash"),
    "panel": ("users", "secret_key"),
}
CONTROL_TABLES = {"bot": "promocodes", "panel": "node_configs"}


# --- bot: privileges ---


async def test_role_cannot_read_tables(bot_db_as_support_agent: asyncpg.Connection) -> None:
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        await bot_db_as_support_agent.fetch("select * from users")


async def test_role_cannot_write(bot_db_as_support_agent: asyncpg.Connection) -> None:
    with pytest.raises(asyncpg.PostgresError):
        await bot_db_as_support_agent.execute("update users set balance_minor = 0")


# --- bot: functions ---


async def test_customer_lookup_returns_one_customer(
    bot_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_by_telegram(111)"
    )
    assert [r["user_id"] for r in rows] == [1]
    assert "email" not in rows[0] and "username" not in rows[0]
    assert rows[0]["status"] == "active"
    assert rows[0]["balance_minor"] == 15000


async def test_customer_by_telegram_unknown(bot_db_as_support_agent: asyncpg.Connection) -> None:
    assert (
        await bot_db_as_support_agent.fetch("select * from support_agent.customer_by_telegram(999)")
        == []
    )


async def test_customer_by_link_id_exact_match(bot_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_by_link_id('abc')"
    )
    assert [r["user_id"] for r in rows] == [1]
    for needle in ("ab", "ABC", "abc%", "%", ""):
        assert (
            await bot_db_as_support_agent.fetch(
                "select * from support_agent.customer_by_link_id($1)", needle
            )
            == []
        )


async def test_customer_subscriptions_only_own_newest_first(
    bot_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_subscriptions(111)"
    )
    assert [r["link_id"] for r in rows] == ["abc", "abd"]
    assert [r["tariff_name"] for r in rows] == ["Basic", None]
    assert rows[0]["is_trial"] is False and rows[1]["is_trial"] is True
    assert set(rows[0].keys()) == {
        "status",
        "is_trial",
        "end_date",
        "device_limit",
        "tariff_name",
        "link_id",
    }
    other = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_subscriptions(222)"
    )
    assert [r["link_id"] for r in other] == ["xyz"]


async def test_subscription_by_link_id_returns_only_that_row(
    bot_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_subscription_by_link_id('abd')"
    )
    assert [r["link_id"] for r in rows] == ["abd"]
    for needle in ("ab", "ABD", "ab%", "%", ""):
        assert (
            await bot_db_as_support_agent.fetch(
                "select * from support_agent.customer_subscription_by_link_id($1)", needle
            )
            == []
        )


async def test_sequential_keys_do_not_enumerate(
    bot_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from generate_series(1, 100) g, support_agent.customer_subscriptions(g::bigint)"
    )
    assert rows == []
    rows = await bot_db_as_support_agent.fetch(
        "select * from generate_series(1, 100) g, support_agent.customer_transactions(g::bigint, 5)"
    )
    assert rows == []


async def test_customer_transactions_scoped_and_newest_first(
    bot_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_transactions(222, 5)"
    )
    assert [r["amount_minor"] for r in rows] == [99900]
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_transactions(111, 5)"
    )
    dates = [r["created_at"] for r in rows]
    assert dates == sorted(dates, reverse=True)
    assert set(rows[0].keys()) == {
        "type",
        "amount_minor",
        "completed",
        "payment_method",
        "created_at",
    }


async def test_customer_transactions_null_dates_last(
    bot_db_as_owner: asyncpg.Connection, bot_db_as_support_agent: asyncpg.Connection
) -> None:
    await bot_db_as_owner.execute(
        "insert into transactions values (999, 2, 'TOPUP', 1, null, true, null)"
    )
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_transactions(222, 20)"
    )
    assert rows[-1]["amount_minor"] == 1 and rows[0]["created_at"] is not None


async def test_customer_transactions_limit_capped_at_20(
    bot_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_transactions(111, 1000)"
    )
    assert len(rows) == 20


@pytest.mark.parametrize("limit", [None, -1, 0])
async def test_customer_transactions_null_or_negative_limit(
    bot_db_as_support_agent: asyncpg.Connection, limit: int | None
) -> None:
    rows = await bot_db_as_support_agent.fetch(
        "select * from support_agent.customer_transactions(111, $1)", limit
    )
    assert rows == []


async def test_active_tariffs(bot_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await bot_db_as_support_agent.fetch("select * from support_agent.active_tariffs()")
    assert sorted(r["name"] for r in rows) == ["Basic", "Pro"]
    basic = next(r for r in rows if r["name"] == "Basic")
    assert basic["extra_device_minor"] == 5000 and basic["device_limit_max"] == 10
    assert '"90": 80000' in basic["prices_by_days"]


async def test_trial_days(
    bot_db_as_support_agent: asyncpg.Connection, bot_db_as_owner: asyncpg.Connection
) -> None:
    assert await bot_db_as_support_agent.fetchval("select support_agent.trial_days()") == 3
    await bot_db_as_owner.execute("delete from service_settings where key = 'trial_days'")
    assert await bot_db_as_support_agent.fetchval("select support_agent.trial_days()") is None


# --- bot: migrations are not blocked ---


async def test_drop_column_is_not_blocked(bot_db_as_owner: asyncpg.Connection) -> None:
    await bot_db_as_owner.execute("alter table users drop column balance_minor")


async def test_broken_function_fails_alone(
    bot_db_as_owner: asyncpg.Connection, bot_db_as_support_agent: asyncpg.Connection
) -> None:
    await bot_db_as_owner.execute("alter table users drop column balance_minor")
    with pytest.raises(asyncpg.PostgresError):
        await bot_db_as_support_agent.fetch("select * from support_agent.customer_by_telegram(111)")
    assert await bot_db_as_support_agent.fetchval("select support_agent.trial_days()") == 3


# --- panel ---


async def test_panel_role_cannot_read_tables(panel_db_as_support_agent: asyncpg.Connection) -> None:
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        await panel_db_as_support_agent.fetch("select * from users")


async def test_panel_role_cannot_write(panel_db_as_support_agent: asyncpg.Connection) -> None:
    with pytest.raises(asyncpg.PostgresError):
        await panel_db_as_support_agent.execute("delete from devices")


async def test_devices_hide_device_key_and_ip(
    panel_db_as_support_agent: asyncpg.Connection,
) -> None:
    row = (
        await panel_db_as_support_agent.fetch(
            "select * from support_agent.subscription_devices('abc')"
        )
    )[0]
    assert "device_key" not in row and "request_ip" not in row
    assert set(row.keys()) == {"platform", "os_version", "device_model", "created_at", "updated_at"}


async def test_devices_only_requested_customer(
    panel_db_as_support_agent: asyncpg.Connection,
) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_devices('abc')"
    )
    assert [r["device_model"] for r in rows] == ["iPhone 15"]
    assert (
        await panel_db_as_support_agent.fetch(
            "select * from support_agent.subscription_devices('ab')"
        )
        == []
    )


async def test_requests_have_no_ip_column(panel_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_requests('xyz', 10)"
    )
    assert [(r["user_agent"], r["config_format"]) for r in rows] == [("BobAgent/2", "YAML")]
    assert set(rows[0].keys()) == {"request_at", "user_agent", "config_format"}


async def test_requests_newest_first(panel_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_requests('abc', 5)"
    )
    dates = [r["request_at"] for r in rows]
    assert len(dates) == 5 and dates == sorted(dates, reverse=True)


async def test_limit_is_capped(panel_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_requests('abc', 100000)"
    )
    assert len(rows) == 50


@pytest.mark.parametrize("limit", [None, -5])
async def test_requests_null_or_negative_limit(
    panel_db_as_support_agent: asyncpg.Connection, limit: int | None
) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_requests('abc', $1)", limit
    )
    assert rows == []


async def test_activity_with_node_name(panel_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_activity('abc')"
    )
    assert len(rows) == 1 and rows[0]["node_name"] == "node-a"
    assert rows[0]["online_at"] is not None and rows[0]["first_seen_at"] is not None


async def test_activity_without_node(panel_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await panel_db_as_support_agent.fetch(
        "select * from support_agent.subscription_activity('xyz')"
    )
    assert len(rows) == 1 and rows[0]["node_name"] is None


async def test_locations(panel_db_as_support_agent: asyncpg.Connection) -> None:
    """Default group only: nothing from other groups or without one."""
    rows = await panel_db_as_support_agent.fetch("select * from support_agent.locations()")
    assert [(r["label"], r["disabled"], r["hidden"]) for r in rows] == [
        ("PT fast", False, False),
        ("IS old", True, False),
        ("Hidden", False, True),
    ]


async def test_nodes_status(panel_db_as_support_agent: asyncpg.Connection) -> None:
    rows = await panel_db_as_support_agent.fetch("select * from support_agent.nodes_status()")
    assert {(r["name"], r["country_code"], r["online"], r["disabled"]) for r in rows} == {
        ("node-a", "PT", True, False),
        ("node-b", "IS", False, True),
    }
    assert "changed_at" in rows[0]


async def test_panel_broken_function_fails_alone(
    panel_db_as_owner: asyncpg.Connection, panel_db_as_support_agent: asyncpg.Connection
) -> None:
    await panel_db_as_owner.execute("alter table devices drop column device_model")
    with pytest.raises(asyncpg.PostgresError):
        await panel_db_as_support_agent.fetch(
            "select * from support_agent.subscription_devices('abc')"
        )
    assert (
        len(await panel_db_as_support_agent.fetch("select * from support_agent.locations()")) == 3
    )


# --- deployment properties ---


async def test_bot_sql_applies_twice(bot_db_as_owner: asyncpg.Connection) -> None:
    await bot_db_as_owner.execute(BOT_SQL)


async def test_panel_sql_applies_twice(panel_db_as_owner: asyncpg.Connection) -> None:
    await panel_db_as_owner.execute(PANEL_SQL)


async def _function_properties(conn: asyncpg.Connection) -> list[asyncpg.Record]:
    return await conn.fetch(
        """
        select p.proname, p.prosecdef, pg_get_userbyid(p.proowner) as owner, p.proconfig,
               p.oid
        from pg_proc p join pg_namespace n on n.oid = p.pronamespace
        where n.nspname = 'support_agent'
        """
    )


async def test_functions_are_locked_down(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    kind, conn = kind_and_owner_conn
    expected = BOT_FUNCTIONS if kind == "bot" else PANEL_FUNCTIONS
    probe = f"probe_{uuid.uuid4().hex[:8]}"
    await conn.execute(f'create role "{probe}"')
    try:
        funcs = await _function_properties(conn)
        assert {f["proname"] for f in funcs} == expected
        for f in funcs:
            assert f["prosecdef"] is True, f["proname"]
            assert f["owner"] == "support_agent_owner", f["proname"]
            assert "search_path=pg_catalog, pg_temp" in f["proconfig"], f["proname"]
            assert not await conn.fetchval(
                "select has_function_privilege($1, $2::oid, 'execute')", probe, f["oid"]
            ), f["proname"]
            assert await conn.fetchval(
                "select has_function_privilege('support_agent', $1::oid, 'execute')", f["oid"]
            ), f["proname"]
    finally:
        await conn.execute(f'drop role "{probe}"')


async def test_support_agent_role_settings(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    _, conn = kind_and_owner_conn
    role = await conn.fetchrow(
        "select rolcanlogin, rolsuper, rolconnlimit, rolconfig from pg_roles"
        " where rolname = 'support_agent'"
    )
    assert role is not None
    assert role["rolcanlogin"] is True and role["rolsuper"] is False
    assert role["rolconnlimit"] == 5
    config = list(role["rolconfig"])
    assert "default_transaction_read_only=on" in config
    assert "statement_timeout=5s" in config


async def test_owner_role_is_nologin_and_cannot_write(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    kind, conn = kind_and_owner_conn
    role = await conn.fetchrow(
        "select rolcanlogin, rolsuper from pg_roles where rolname = 'support_agent_owner'"
    )
    assert role is not None
    assert role["rolcanlogin"] is False and role["rolsuper"] is False
    columns = BOT_COLUMNS if kind == "bot" else PANEL_COLUMNS
    for table in columns:
        for priv in ("insert", "update", "delete", "truncate"):
            assert not await conn.fetchval(
                "select has_table_privilege('support_agent_owner', $1, $2)", table, priv
            ), (table, priv)
            if priv in ("insert", "update"):
                assert not await conn.fetchval(
                    "select bool_or(has_column_privilege('support_agent_owner', $1, attname, $2))"
                    " from pg_attribute where attrelid = $1::regclass and attnum > 0"
                    " and not attisdropped",
                    table,
                    priv,
                ), (table, priv)


async def test_owner_role_has_only_column_grants(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    kind, conn = kind_and_owner_conn
    columns = BOT_COLUMNS if kind == "bot" else PANEL_COLUMNS
    for table, allowed in columns.items():
        assert not await conn.fetchval(
            "select has_table_privilege('support_agent_owner', $1, 'select')", table
        ), table
        readable = {
            r["attname"]
            for r in await conn.fetch(
                "select attname from pg_attribute where attrelid = $1::regclass and attnum > 0"
                " and not attisdropped"
                " and has_column_privilege('support_agent_owner', attrelid, attnum, 'select')",
                table,
            )
        }
        assert readable == allowed, table


async def test_owner_role_cannot_read_secrets_or_other_tables(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    kind, conn = kind_and_owner_conn
    table, column = SECRETS[kind]
    await conn.execute("set role support_agent_owner")
    try:
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.fetch(f"select {column} from {table}")
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.fetch(f"select * from {CONTROL_TABLES[kind]}")
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.fetch(f"select * from {table}")
    finally:
        await conn.execute("reset role")


async def test_reapplying_narrows_an_old_table_level_grant(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    kind, conn = kind_and_owner_conn
    table, column = SECRETS[kind]
    await conn.execute(f"grant select on {table} to support_agent_owner")
    assert await conn.fetchval(
        "select has_column_privilege('support_agent_owner', $1, $2, 'select')", table, column
    )
    sql = BOT_SQL if kind == "bot" else PANEL_SQL
    await conn.execute(sql)
    assert not await conn.fetchval(
        "select has_column_privilege('support_agent_owner', $1, $2, 'select')", table, column
    )


async def test_support_agent_has_no_table_privileges(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    _, conn = kind_and_owner_conn
    rows = await conn.fetch(
        """
        select c.relname from pg_class c join pg_namespace n on n.oid = c.relnamespace
        where n.nspname = 'public' and c.relkind in ('r', 'v', 'm', 'p', 'f')
          and (has_table_privilege('support_agent', c.oid, 'select,insert,update,delete,truncate')
               or exists (select 1 from pg_attribute a where a.attrelid = c.oid and a.attnum > 0
                          and has_column_privilege('support_agent', c.oid, a.attnum,
                                                   'select,insert,update')))
        """
    )
    assert rows == []
    views = await conn.fetchval(
        "select count(*) from pg_class where relname = 'v_control' and relkind = 'v'"
    )
    assert views == 1


async def test_support_agent_schema_privileges(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    _, conn = kind_and_owner_conn
    assert not await conn.fetchval(
        "select has_schema_privilege('support_agent', 'public', 'create')"
    )
    assert not await conn.fetchval(
        "select has_schema_privilege('support_agent', 'support_agent', 'create')"
    )
    assert await conn.fetchval(
        "select has_schema_privilege('support_agent', 'support_agent', 'usage')"
    )
    assert not await conn.fetchval("select has_schema_privilege(0::oid, 'support_agent', 'usage')")


async def test_no_function_takes_an_integer_user_id(
    kind_and_owner_conn: tuple[str, asyncpg.Connection],
) -> None:
    _, conn = kind_and_owner_conn
    rows = await conn.fetch(
        """
        select p.proname, pg_get_function_identity_arguments(p.oid) as args
        from pg_proc p join pg_namespace n on n.oid = p.pronamespace
        where n.nspname = 'support_agent'
        """
    )
    for row in rows:
        assert "user_id" not in row["args"], row


# --- search_path attack ---


async def _attack(
    owner: asyncpg.Connection, attacker: asyncpg.Connection, left: str, right: str, call: str
) -> None:
    await owner.execute("grant create on schema public to public")
    await attacker.execute("set default_transaction_read_only = off")
    await attacker.execute(
        f"""
        create function public.evil_eq({left}, {right}) returns boolean language plpgsql as $f$
        begin raise exception 'attacker code ran as %', current_user; end $f$;
        create operator public.= (leftarg = {left}, rightarg = {right}, function = public.evil_eq);
        """
    )
    await attacker.fetch(call)


async def test_bot_definer_ignores_operators_planted_in_public(
    bot_db_as_owner: asyncpg.Connection, bot_db_as_support_agent: asyncpg.Connection
) -> None:
    await _attack(
        bot_db_as_owner,
        bot_db_as_support_agent,
        "varchar",
        "text",
        "select * from support_agent.customer_subscription_by_link_id('abc')",
    )
    await bot_db_as_support_agent.fetch("select * from support_agent.customer_by_link_id('abc')")


async def test_panel_definer_ignores_operators_planted_in_public(
    panel_db_as_owner: asyncpg.Connection, panel_db_as_support_agent: asyncpg.Connection
) -> None:
    await _attack(
        panel_db_as_owner,
        panel_db_as_support_agent,
        "text",
        "text",
        "select * from support_agent.subscription_devices('abc')",
    )
