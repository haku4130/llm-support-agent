import json

import pytest

from support_agent.data.gateway import DataUnavailable
from support_agent.tools.base import CaseContext
from support_agent.tools.registry import ToolRegistry
from tests.tools.conftest import FakeGateway, FakeIncidents, parse

TOOL_ORDER = [
    "get_my_account",
    "get_my_subscription",
    "get_my_devices",
    "get_my_payments",
    "get_subscription_requests",
    "get_connection_activity",
    "lookup_sent_link",
    "lookup_subscription_link",
    "get_tariffs",
    "get_locations",
    "get_trial_days",
    "get_incidents",
]


async def test_tool_limit(registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway) -> None:
    ctx.tool_calls = 8
    assert (await registry.call("get_my_devices", {}, ctx)).is_error
    assert gateway.calls == []
    assert ctx.tool_calls == 9


async def test_eighth_call_is_allowed(registry: ToolRegistry, ctx: CaseContext) -> None:
    ctx.tool_calls = 7
    assert not (await registry.call("get_tariffs", {}, ctx)).is_error


async def test_limit_counts_error_calls(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    for _ in range(4):
        assert (await registry.call("no_such_tool", {}, ctx)).is_error
    for _ in range(4):
        args = {"short_id": "bad"}
        assert (await registry.call("lookup_subscription_link", args, ctx)).is_error
    assert ctx.tool_calls == 8
    out = await registry.call("get_tariffs", {}, ctx)
    assert out.is_error and "limit" in out.content
    assert gateway.calls == []


async def test_unknown_tool(registry: ToolRegistry, ctx: CaseContext) -> None:
    out = await registry.call("get_all_customers", {}, ctx)
    assert out.is_error and "get_all_customers" in out.content
    assert ctx.tool_calls == 1


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_tariffs", {"telegram_id": 5}),
        ("lookup_subscription_link", {}),
        ("lookup_subscription_link", {"short_id": 123456}),
        ("lookup_subscription_link", {"short_id": "foreign1", "user_id": 1}),
    ],
)
async def test_bad_arguments(
    registry: ToolRegistry,
    ctx: CaseContext,
    gateway: FakeGateway,
    name: str,
    args: dict[str, object],
) -> None:
    assert (await registry.call(name, args, ctx)).is_error
    assert gateway.calls == []


async def test_schemas_are_deterministic_and_strict(
    registry: ToolRegistry, gateway: FakeGateway, incidents: FakeIncidents
) -> None:
    schemas = registry.schemas()
    assert [s["name"] for s in schemas] == TOOL_ORDER
    other = ToolRegistry(gateway, incidents, tool_call_limit=3).schemas()
    assert json.dumps(schemas) == json.dumps(other)
    for s in schemas:
        assert set(s) == {"name", "description", "input_schema", "strict"}
        assert s["strict"] is True and s["description"]
        schema = s["input_schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])
    link = schemas[TOOL_ORDER.index("lookup_subscription_link")]["input_schema"]
    assert link["properties"]["short_id"]["type"] == "string"
    schemas[0]["name"] = "changed"
    assert registry.schemas()[0]["name"] == "get_my_account"


async def test_amounts_are_recorded(registry: ToolRegistry, ctx: CaseContext) -> None:
    out = await registry.call("get_tariffs", {}, ctx)
    assert 60 in ctx.known_amounts
    assert {300, 800} <= ctx.known_amounts
    tariff = parse(out)["tariffs"][0]
    assert tariff["device_price_rub"] == 60
    assert tariff["prices_by_days_rub"] == {"30": 300, "90": 800}
    assert "kopeks" not in out.content


async def test_amounts_from_list_period_prices(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.tariffs[0]["prices_by_days"] = [
        {"days": 30, "price_kopeks": 29950},
        {"months": 12, "price": "150000"},
        "junk",
        {"days": 7},
        {"days": 1, "price_kopeks": "n/a"},
    ]
    gateway.tariffs[0]["extra_device_minor"] = None
    out = await registry.call("get_tariffs", {}, ctx)
    tariff = parse(out)["tariffs"][0]
    assert tariff["prices_by_days_rub"] == [
        {"days": 30, "price_rub": 299.5},
        {"months": 12, "price_rub": 1500},
    ]
    assert tariff["device_price_rub"] is None
    assert ctx.known_amounts == {300, 1500}


@pytest.mark.parametrize("raw", ['{"30": 30000}', "not json", 42, None])
async def test_period_prices_other_shapes(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway, raw: object
) -> None:
    gateway.tariffs[0]["prices_by_days"] = raw
    out = await registry.call("get_tariffs", {}, ctx)
    assert not out.is_error
    assert (300 in ctx.known_amounts) == (raw == '{"30": 30000}')


async def test_locations_hide_hidden(registry: ToolRegistry, ctx: CaseContext) -> None:
    data = parse(await registry.call("get_locations", {}, ctx))
    assert data["locations"] == [
        {"name": "PT fast", "disabled": False},
        {"name": "IS old", "disabled": True},
    ]


async def test_trial_days(registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway) -> None:
    assert parse(await registry.call("get_trial_days", {}, ctx))["trial_days"] == 3
    gateway.trial = None
    data = parse(await registry.call("get_trial_days", {}, ctx))
    assert data["trial_days"] is None and "not configured" in data["note"]


async def test_get_incidents(registry: ToolRegistry, ctx: CaseContext) -> None:
    data = parse(await registry.call("get_incidents", {}, ctx))
    assert data["alerts"] == [{"check": "loc:IS", "detail": "node-b unreachable for 12 min"}]
    assert [n["name"] for n in data["nodes_down"]] == ["node-b"]
    assert data["nodes_down"][0]["since"].startswith("2026-11-07T09:30")
    assert "note" not in data and ctx.unavailable == set()


async def test_get_incidents_with_alerter_down(
    registry: ToolRegistry, ctx: CaseContext, incidents: FakeIncidents
) -> None:
    incidents.fail = True
    out = await registry.call("get_incidents", {}, ctx)
    data = parse(out)
    assert "alerts" not in data and [n["name"] for n in data["nodes_down"]] == ["node-b"]
    assert "incidents" in data["note"] and "guess" in data["note"]
    assert ctx.unavailable == {"incidents"}


async def test_get_incidents_with_panel_down(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    data = parse(await registry.call("get_incidents", {}, ctx))
    assert data["alerts"] and "nodes_down" not in data
    assert "panel" in data["note"]
    assert ctx.unavailable == {"panel"}


async def test_get_incidents_all_down(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway, incidents: FakeIncidents
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    incidents.fail = True
    out = await registry.call("get_incidents", {}, ctx)
    assert out.is_error and "panel" in out.content and "incidents" in out.content
    assert ctx.unavailable == {"panel", "incidents"}


async def test_unexpected_handler_failure_is_an_error(
    registry: ToolRegistry, ctx: CaseContext, gateway: FakeGateway
) -> None:
    gateway.tariffs = [{"unexpected": True}]
    out = await registry.call("get_tariffs", {}, ctx)
    assert out.is_error and "guess" in out.content
