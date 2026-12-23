import asyncio
import json
from datetime import UTC, datetime

import pytest

from support_agent.data.gateway import DataUnavailable
from support_agent.tools import customer
from support_agent.tools.base import CaseContext, ToolEnv
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry
from tests.tools.conftest import OWN_TG, FakeGateway, FakeIncidents, parse

LINK_TOOLS_WITH_TARGET = ["get_my_devices", "get_subscription_requests", "get_connection_activity"]


async def test_tools_have_no_customer_argument(registry: ToolRegistry) -> None:
    for s in registry.schemas():
        props = s["input_schema"].get("properties", {})
        assert not {"telegram_id", "user_id", "customer_id", "email"} & set(props)
        assert set(props) <= {"short_id"}


async def test_devices_use_sender_from_context(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    out = await registry.call("get_my_devices", {}, ctx)
    assert gateway.devices_calls == ["own-short"]
    data = parse(out)
    assert data["count"] == 1 and data["devices"][0]["device_model"] == "iPhone 15"
    assert "owner_only" not in out.content
    assert ctx.owner_only_values == set()


@pytest.mark.parametrize("tool", ["get_my_account", "get_my_subscription", "get_my_payments"])
async def test_account_tools_use_sender_telegram_id(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway, tool: str
) -> None:
    await registry.call(tool, {}, ctx)
    keyed = [
        args
        for name, args in gateway.calls
        if name in {"customer_by_telegram", "customer_subscriptions", "customer_transactions"}
    ]
    assert keyed and all(args[0] == OWN_TG for args in keyed)


async def test_unknown_sender_gets_no_data(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    out = await registry.call("get_my_devices", {}, ctx_unknown)
    assert "no account" in out.content and not out.is_error
    assert "link" in out.content and "screenshot" in out.content
    assert gateway.calls == []


@pytest.mark.parametrize(
    "tool",
    [
        "get_my_account",
        "get_my_subscription",
        "get_my_payments",
        *LINK_TOOLS_WITH_TARGET,
    ],
)
async def test_sender_without_account_gets_no_data(
    registry: ToolRegistry, ctx_no_account: CaseContext, gateway: FakeGateway, tool: str
) -> None:
    out = await registry.call(tool, {}, ctx_no_account)
    assert "no account" in out.content and not out.is_error
    assert gateway.devices_calls == []


async def test_account_without_subscription(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.subscriptions[OWN_TG] = []
    out = await registry.call("get_my_devices", {}, ctx)
    assert "no subscription" in out.content and not out.is_error
    assert gateway.devices_calls == []


async def test_account_and_balance(registry: ToolRegistry, ctx: CaseContext) -> None:
    data = parse(await registry.call("get_my_account", {}, ctx))
    assert data["balance_rub"] == 150 and data["status"] == "active"
    assert data["created_at"].startswith("2026-01-01")
    assert "balance_minor" not in data
    assert 150 in ctx.known_amounts


async def test_subscriptions_mark_current_and_hide_ids(
    registry: ToolRegistry, ctx: CaseContext
) -> None:
    out = await registry.call("get_my_subscription", {}, ctx)
    data = parse(out)
    current = [s for s in data["subscriptions"] if s["current"]]
    assert [s["tariff_name"] for s in current] == ["Basic"]
    assert data["subscriptions"][0]["end_date"].startswith("2027-01-15")
    assert "own-short" not in out.content and "own-old1" not in out.content


async def test_payments_in_rubles_and_amounts_recorded(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    data = parse(await registry.call("get_my_payments", {}, ctx))
    assert [p["amount_rub"] for p in data["payments"]] == [-60.5, 300]
    assert gateway.called("customer_transactions") == [(OWN_TG, 20)]
    assert {61, 300} <= ctx.known_amounts


async def test_resolve_customer_sets_primary_subscription(
    ctx: CaseContext, gateway: FakeGateway
) -> None:
    await resolve_customer(ctx, gateway)
    assert ctx.user_id == 1
    assert ctx.link_id == "own-short" and ctx.is_own_subscription is True
    assert ctx.tool_calls == 0
    calls = len(gateway.calls)
    await resolve_customer(ctx, gateway)
    assert len(gateway.calls) == calls


async def test_resolve_customer_falls_back_to_latest(
    ctx: CaseContext, gateway: FakeGateway
) -> None:
    for s in gateway.subscriptions[OWN_TG]:
        s["status"] = "expired"
    await resolve_customer(ctx, gateway)
    assert ctx.link_id == "own-old1"


async def test_resolve_customer_source_down(ctx: CaseContext, gateway: FakeGateway) -> None:
    gateway.fail_with = DataUnavailable("bot")
    await resolve_customer(ctx, gateway)
    assert ctx.unavailable == {"bot"} and ctx.user_id is None and ctx.link_id is None


async def test_bot_down_is_an_error_not_no_account(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.fail_with = DataUnavailable("bot")
    out = await registry.call("get_my_devices", {}, ctx)
    assert out.is_error and "no account" not in out.content
    assert "bot" in ctx.unavailable
    gateway.fail_with = None
    assert not (await registry.call("get_my_devices", {}, ctx)).is_error
    assert gateway.devices_calls == ["own-short"]


async def test_link_lookup_marks_owner_only_values(
    registry: ToolRegistry, ctx_unknown: CaseContext
) -> None:
    out = await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    assert ctx_unknown.link_id == "foreign1" and ctx_unknown.is_own_subscription is False
    assert "2026-12-01" in ctx_unknown.owner_only_values
    assert "owner_only" in out.content
    data = parse(out)
    assert data["visibility"] == "owner_only" and "must not appear in the reply" in data["note"]
    assert data["subscription"]["device_limit"] == 10
    assert data["owner"]["user_id"] == 42
    assert {"01.12.2026", "10", "42", "2025-05-05", "05.05.2025"} <= ctx_unknown.owner_only_values
    assert "foreign1" not in out.content
    assert "balance" not in out.content
    assert not ctx_unknown.known_amounts


async def test_owner_only_values_skip_date_parts(
    registry: ToolRegistry, ctx_unknown: CaseContext
) -> None:
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    assert not {"2026", "12", "01", "00"} & ctx_unknown.owner_only_values


@pytest.mark.parametrize(
    "bad", ["'; drop table", "abc12", "a" * 65, "abc/def", "abcdef\n", "", "абвгдеж"]
)
async def test_link_lookup_rejects_bad_id(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway, bad: str
) -> None:
    out = await registry.call("lookup_subscription_link", {"short_id": bad}, ctx_unknown)
    assert out.is_error
    assert gateway.calls == []


async def test_link_lookup_not_found(registry: ToolRegistry, ctx_unknown: CaseContext) -> None:
    out = await registry.call("lookup_subscription_link", {"short_id": "missing1"}, ctx_unknown)
    assert parse(out)["found"] is False
    assert ctx_unknown.link_id is None


async def test_own_link_stays_own(registry: ToolRegistry, ctx: CaseContext) -> None:
    out = await registry.call("lookup_subscription_link", {"short_id": "own-old1"}, ctx)
    assert ctx.link_id == "own-old1" and ctx.is_own_subscription is True
    assert "owner_only" not in out.content
    assert ctx.owner_only_values == set()
    assert "owner" not in parse(out)


async def test_foreign_subscription_makes_devices_owner_only(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx)
    out = await registry.call("get_my_devices", {}, ctx)
    assert gateway.devices_calls == ["foreign1"]
    assert parse(out)["visibility"] == "owner_only"
    assert {"2026-04-03", "03.04.2026", "Pixel 8"} <= ctx.owner_only_values
    assert "14" not in ctx.owner_only_values


@pytest.mark.parametrize("tool", LINK_TOOLS_WITH_TARGET)
async def test_foreign_subscription_tools_are_owner_only(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway, tool: str
) -> None:
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    out = await registry.call(tool, {}, ctx_unknown)
    assert parse(out)["visibility"] == "owner_only"
    assert any(args and args[0] == "foreign1" for _, args in gateway.calls[-1:])


async def test_payments_never_use_foreign_subscription(
    registry: ToolRegistry, ctx: CaseContext, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx)
    out = await registry.call("get_my_payments", {}, ctx)
    assert "owner_only" not in out.content
    assert gateway.called("customer_transactions") == [(OWN_TG, 20)]
    account = await registry.call("get_my_account", {}, ctx)
    assert parse(account)["balance_rub"] == 150

    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    for tool in ["get_my_payments", "get_my_account", "get_my_subscription"]:
        out = await registry.call(tool, {}, ctx_unknown)
        assert "no account" in out.content
    assert gateway.called("customer_transactions") == [(OWN_TG, 20)]
    assert 999 not in ctx.known_amounts and 999 not in ctx_unknown.known_amounts


async def test_lookup_sent_link_without_ids(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    out = await registry.call("lookup_sent_link", {}, ctx)
    assert not out.is_error and parse(out)["links"] == []
    assert "no subscription links" in out.content
    assert gateway.called("customer_subscription_by_link_id") == []


async def test_lookup_sent_link_with_ids(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    ctx.sent_short_ids = ("foreign1", "foreign1", "bad", "own-short", "foreign2", "missing1")
    out = await registry.call("lookup_sent_link", {}, ctx)
    data = parse(out)
    assert [link["found"] for link in data["links"]] == [True, True, True]
    assert gateway.called("customer_subscription_by_link_id") == [
        ("foreign1",),
        ("own-short",),
        ("foreign2",),
    ]
    assert ctx.link_id == "foreign1" and ctx.is_own_subscription is False
    assert [link.get("current", False) for link in data["links"]] == [True, False, False]
    assert [link.get("visibility") for link in data["links"]] == ["owner_only", None, "owner_only"]
    assert {"2026-12-01", "2027-02-02", "77"} <= ctx.owner_only_values
    assert ctx.foreign_lookups == 2 and ctx.foreign_lookup is True
    for short in ["foreign1", "own-short", "foreign2"]:
        assert short not in out.content
    assert ctx.tool_calls == 1


async def test_lookup_sent_own_link(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    ctx.sent_short_ids = ("own-old1",)
    out = await registry.call("lookup_sent_link", {}, ctx)
    assert "owner_only" not in out.content
    assert ctx.link_id == "own-old1" and ctx.is_own_subscription is True
    assert ctx.owner_only_values == set()


async def test_source_down_is_reported_not_raised(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    out = await registry.call("get_my_devices", {}, ctx)
    assert out.is_error and "panel" in ctx.unavailable
    assert "panel" in out.content and "guess" in out.content


async def test_outputs_are_compact_json(registry: ToolRegistry, ctx: CaseContext) -> None:
    out = await registry.call("get_my_devices", {}, ctx)
    assert out.content == json.dumps(
        json.loads(out.content), ensure_ascii=False, separators=(",", ":")
    )


async def test_outputs_keep_only_known_columns(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    extra = {"device_key": "dev-secret-1", "request_ip": "203.0.113.7", "email": "a@example.com"}
    gateway.devices["own-short"][0].update(extra)
    gateway.requests["own-short"][0].update(extra)
    gateway.activity["own-short"][0].update(extra)
    gateway.subscriptions[OWN_TG][1].update(extra)
    for tool in ["get_my_subscription", *LINK_TOOLS_WITH_TARGET]:
        out = await registry.call(tool, {}, ctx)
        assert not out.is_error
        assert not any(v in out.content for v in extra.values()), tool


async def test_foreign_lookup_cap_counts_misses(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    out = await registry.call("lookup_subscription_link", {"short_id": "missing1"}, ctx_unknown)
    assert parse(out)["found"] is False
    assert not (
        await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    ).is_error
    out = await registry.call("lookup_subscription_link", {"short_id": "foreign2"}, ctx_unknown)
    assert out.is_error and "limit" in out.content
    ctx_unknown.sent_short_ids = ("foreign2",)
    out = await registry.call("lookup_sent_link", {}, ctx_unknown)
    assert out.is_error and "limit" in out.content
    assert gateway.called("customer_subscription_by_link_id") == [("missing1",), ("foreign1",)]
    assert ctx_unknown.link_id == "foreign1"


async def test_own_links_do_not_use_the_cap(registry: ToolRegistry, ctx: CaseContext) -> None:
    for _ in range(3):
        args = {"short_id": "own-old1"}
        assert not (await registry.call("lookup_subscription_link", args, ctx)).is_error
    assert ctx.foreign_lookups == 0 and ctx.foreign_lookup is False
    for short in ["foreign1", "foreign2"]:
        args = {"short_id": short}
        assert not (await registry.call("lookup_subscription_link", args, ctx)).is_error
    assert ctx.foreign_lookups == 2


async def test_sent_links_past_cap_are_skipped(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    ctx_unknown.foreign_lookups = 1
    ctx_unknown.sent_short_ids = ("foreign1", "foreign2")
    data = parse(await registry.call("lookup_sent_link", {}, ctx_unknown))
    assert data["links"][0]["found"] is True
    assert data["links"][1] == {"link": 2, "skipped": "lookup limit reached"}
    assert gateway.called("customer_subscription_by_link_id") == [("foreign1",)]


async def test_foreign_lookup_flag(registry: ToolRegistry, ctx_unknown: CaseContext) -> None:
    await registry.call("lookup_subscription_link", {"short_id": "missing1"}, ctx_unknown)
    assert ctx_unknown.foreign_lookup is False
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    assert ctx_unknown.foreign_lookup is True


async def test_owner_only_expiry_also_as_moscow_date(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    gateway.by_short["foreign1"][0]["end_date"] = datetime(2026, 11, 30, 22, 0, tzinfo=UTC)
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    assert {"2026-11-30", "30.11.2026", "2026-12-01", "01.12.2026"} <= ctx_unknown.owner_only_values


async def test_owner_only_dates_in_short_and_russian_forms(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    gateway.by_short["foreign1"][0]["end_date"] = datetime(2027, 1, 13, 22, 0, tzinfo=UTC)
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    # UTC day and Moscow day.
    assert {"13.01", "14.01", "13 января", "14 января"} <= ctx_unknown.owner_only_values


async def test_owner_only_russian_day_has_no_leading_zero(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    gateway.by_short["foreign1"][0]["end_date"] = "2026-03-05"
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    assert {"05.03", "5 марта"} <= ctx_unknown.owner_only_values
    assert "05 марта" not in ctx_unknown.owner_only_values


async def test_owner_only_short_date_blocks_the_draft(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    from support_agent.checks.post_check import Severity, check_draft

    gateway.by_short["foreign1"][0]["end_date"] = datetime(2027, 1, 14, tzinfo=UTC)
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    for text in ["она оплачена до 14.01", "до 14 января"]:
        findings = check_draft([text], ctx_unknown, set())
        assert any(f.rule == "foreign_value" and f.severity is Severity.BLOCK for f in findings)


async def test_owner_only_from_snapshot_strings(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    gateway.by_short["foreign1"][0]["end_date"] = "2026-11-30T22:00:00+00:00"
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    assert {"30.11.2026", "01.12.2026"} <= ctx_unknown.owner_only_values


async def test_owner_only_skips_agents_and_versions(
    registry: ToolRegistry, ctx_unknown: CaseContext, gateway: FakeGateway
) -> None:
    gateway.requests["foreign1"] = [
        {
            "request_at": datetime(2026, 11, 5, 12, 0),
            "user_agent": "AcmeApp/3.2.77 iOS 18",
            "config_format": "JSON",
        }
    ]
    gateway.devices["foreign1"][0]["device_model"] = " SM "
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx_unknown)
    await registry.call("get_subscription_requests", {}, ctx_unknown)
    await registry.call("get_my_devices", {}, ctx_unknown)
    values = ctx_unknown.owner_only_values
    assert not {"77", "18", "14", "SM", " SM "} & values
    assert {"2026-11-05", "05.11.2026"} <= values


async def test_parallel_lookup_cannot_unmark_foreign_devices(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    await registry.call("lookup_subscription_link", {"short_id": "foreign1"}, ctx)
    gateway.devices_delay = 0.05
    devices, own = await asyncio.gather(
        registry.call("get_my_devices", {}, ctx),
        registry.call("lookup_subscription_link", {"short_id": "own-short"}, ctx),
    )
    assert parse(devices)["visibility"] == "owner_only"
    assert "Pixel 8" in ctx.owner_only_values
    assert ctx.link_id == "own-short" and ctx.is_own_subscription is True


async def test_handlers_snapshot_the_target(ctx: CaseContext, gateway: FakeGateway) -> None:
    env = ToolEnv(gateway, FakeIncidents())
    await customer.lookup_subscription_link(env, {"short_id": "foreign1"}, ctx)
    gateway.devices_delay = 0.05
    devices, _ = await asyncio.gather(
        customer.get_my_devices(env, {}, ctx),
        customer.lookup_subscription_link(env, {"short_id": "own-short"}, ctx),
    )
    assert json.loads(devices)["visibility"] == "owner_only"


async def test_calls_of_one_case_run_one_at_a_time(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.devices_delay = 0.02
    await asyncio.gather(*(registry.call("get_my_devices", {}, ctx) for _ in range(3)))
    assert gateway.max_in_flight == 1 and ctx.tool_calls == 3


async def test_account_row_gone_after_resolution(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    await resolve_customer(ctx, gateway)
    gateway.customers.pop(OWN_TG)
    out = await registry.call("get_my_account", {}, ctx)
    assert not out.is_error and "no account" in out.content
