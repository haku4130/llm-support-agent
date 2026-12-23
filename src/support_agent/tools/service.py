"""Tools about the service as a whole: tariffs, locations, trial, incidents."""

import json
import re
from typing import Any

from support_agent.data.gateway import DataUnavailable
from support_agent.tools.base import CaseContext, Tool, ToolEnv, ToolError, dump, rub, rub_rounded

_PRICE_KEY = re.compile(r"price|kopek|amount|cost", re.IGNORECASE)
_KOPEKS_SUFFIX = re.compile(r"_?kopeks?$", re.IGNORECASE)


def _kopeks(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def _period_prices(raw: object, amounts: set[int]) -> Any:
    """Prices in rubles from `prices_by_days`: a dict of period to kopeks, or a list of
    objects with price fields. What can't be parsed is dropped."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if isinstance(raw, dict):
        prices = {}
        for period, value in raw.items():
            kopeks = _kopeks(value)
            if kopeks is not None:
                prices[str(period)] = rub(kopeks)
                amounts.add(rub_rounded(kopeks))
        return prices
    if isinstance(raw, list):
        entries = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            entry: dict[str, Any] = {}
            has_price = False
            for key, value in item.items():
                kopeks = _kopeks(value)
                if _PRICE_KEY.search(key):
                    if kopeks is not None:
                        entry[_KOPEKS_SUFFIX.sub("", key) + "_rub"] = rub(kopeks)
                        amounts.add(rub_rounded(kopeks))
                        has_price = True
                elif value is None or isinstance(value, str | int | float | bool):
                    entry[key] = value
            if has_price:
                entries.append(entry)
        return entries
    return None


async def get_tariffs(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    tariffs = []
    for row in await env.gateway.active_tariffs():
        device_price = row["extra_device_minor"]
        if device_price is not None:
            ctx.known_amounts.add(rub_rounded(device_price))
        tariffs.append(
            {
                "name": row["name"],
                "device_limit": row["device_limit"],
                "device_limit_max": row["device_limit_max"],
                "device_price_rub": rub(device_price),
                "prices_by_days_rub": _period_prices(row["prices_by_days"], ctx.known_amounts),
            }
        )
    return dump({"tariffs": tariffs})


async def get_locations(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    rows = await env.gateway.locations()
    return dump(
        {
            "locations": [
                {"name": r["label"], "disabled": r["disabled"]} for r in rows if not r["hidden"]
            ]
        }
    )


async def get_trial_days(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    days = await env.gateway.trial_days()
    if days is None:
        return dump({"trial_days": None, "note": "The trial length is not configured."})
    return dump({"trial_days": days})


async def get_incidents(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    payload: dict[str, Any] = {}
    failed = []
    try:
        alerts = await env.incidents()
        payload["alerts"] = [{"check": i.check, "detail": i.detail} for i in alerts]
    except DataUnavailable as e:
        failed.append(e.source)
    try:
        nodes = await env.gateway.nodes_status()
        payload["nodes_down"] = [
            {
                "name": n["name"],
                "country_code": n["country_code"],
                "online": n["online"],
                "disabled": n["disabled"],
                "since": n["changed_at"],
            }
            for n in nodes
            if not n["online"] or n["disabled"]
        ]
    except DataUnavailable as e:
        failed.append(e.source)
    ctx.unavailable.update(failed)
    if not payload:
        raise ToolError(
            f"Incident sources unavailable: {', '.join(failed)}. Do not guess the service status."
        )
    if failed:
        payload["note"] = (
            f"Source unavailable: {', '.join(failed)}; that part is missing. Do not guess it."
        )
    return dump(payload)


TOOLS = (
    Tool(
        "get_tariffs",
        "Current tariffs: device limits, extra device price and period prices in rubles. "
        "Use for any price or tariff question.",
        get_tariffs,
    ),
    Tool(
        "get_locations",
        "Server locations available to customers, with disabled ones marked.",
        get_locations,
    ),
    Tool("get_trial_days", "Length of the free trial in days.", get_trial_days),
    Tool(
        "get_incidents",
        "Current service problems: monitoring alerts and nodes that are down. "
        "Use when the VPN does not work for the customer.",
        get_incidents,
    ),
)
