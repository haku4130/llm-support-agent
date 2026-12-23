"""Tools about the sender's account and the subscription under investigation.

Identity comes from CaseContext only. A subscription reached by a link that isn't the
sender's own is someone else's: everything about it is owner-only.
"""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from support_agent.data.gateway import DataUnavailable, Gateway, Row
from support_agent.tools.base import CaseContext, Tool, ToolEnv, ToolError, dump, rub, rub_rounded
from support_agent.weeks import MOSCOW

SHORT_ID = re.compile(r"[A-Za-z0-9_-]{6,64}")
ACTIVE_STATUSES = frozenset({"active", "trial", "limited"})
MAX_SENT_LINKS = 3
MAX_FOREIGN_LOOKUPS = 2
PAYMENTS_LIMIT = 20
REQUESTS_LIMIT = 30

NO_ACCOUNT = (
    "There is no account for this sender. Ask the customer for their subscription link "
    "or a screenshot of it."
)
NO_SUBSCRIPTION = "This account has no subscription."
OWNER_ONLY_NOTE = (
    "These facts are about someone else's subscription. They are for the support owner's "
    "card only and must not appear in the reply to the customer."
)

FOREIGN_LIMIT = (
    f"Lookup limit reached: at most {MAX_FOREIGN_LOOKUPS} lookups of links that aren't the "
    "sender's own per case. Draft with what you have."
)

# Owner-only fields by kind; anything else (status, platform, OS, user agent) isn't collected.
_DATE_FIELDS = frozenset(
    {"end_date", "created_at", "updated_at", "request_at", "online_at", "first_seen_at"}
)
_NUMBER_FIELDS = frozenset({"device_limit", "count", "user_id"})
_TEXT_FIELDS = frozenset({"device_model"})
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER = re.compile(r"\d{2,}")


async def _resolve(ctx: CaseContext, gateway: Gateway) -> None:
    if ctx.resolved:
        return
    telegram_id = ctx.sender.telegram_id
    if telegram_id is not None:
        customers = await gateway.customer_by_telegram(telegram_id)
        if customers:
            subscriptions = await gateway.customer_subscriptions(telegram_id)
            ctx.user_id = customers[0]["user_id"]
            ctx.own_short_ids = frozenset(s["link_id"] for s in subscriptions if s["link_id"])
            primary = _primary(subscriptions)
            if primary is not None and ctx.link_id is None:
                ctx.link_id = primary
                ctx.is_own_subscription = True
    ctx.resolved = True


async def resolve_customer(ctx: CaseContext, gateway: Gateway) -> None:
    """Bind the sender to their account and primary subscription; not a tool call."""
    async with ctx.lock:
        try:
            await _resolve(ctx, gateway)
        except DataUnavailable as e:
            ctx.unavailable.add(e.source)


def _primary(subscriptions: list[Row]) -> str | None:
    # Rows come newest end_date first.
    with_id = [s for s in subscriptions if s["link_id"]]
    active = [s for s in with_id if s["status"] in ACTIVE_STATUSES]
    chosen = active or with_id
    return str(chosen[0]["link_id"]) if chosen else None


# Explicit columns: nothing else (keys, IPs, ids) reaches the model, whatever a gateway returns.
SUBSCRIPTION_FIELDS = ("status", "is_trial", "end_date", "device_limit", "tariff_name")
DEVICE_FIELDS = ("platform", "os_version", "device_model", "created_at", "updated_at")
REQUEST_FIELDS = ("request_at", "user_agent", "config_format")
ACTIVITY_FIELDS = ("online_at", "first_seen_at", "node_name")


def _pick(row: Row, fields: tuple[str, ...]) -> dict[str, Any]:
    return {k: row[k] for k in fields}


def _subscription(row: Row) -> dict[str, Any]:
    return _pick(row, SUBSCRIPTION_FIELDS)


def _days(value: object) -> set[date]:
    """Calendar dates of a value: UTC and Moscow for a time (naive ones are UTC)."""
    if isinstance(value, str):
        text = value
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            match = _DATE.search(text)
            try:
                return {date.fromisoformat(match.group())} if match else set()
            except ValueError:
                return set()
    if isinstance(value, datetime):
        utc = value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
        return {utc.date(), utc.astimezone(MOSCOW).date()}
    if isinstance(value, date):
        return {value}
    return set()


_MONTHS_GENITIVE = (
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
)


def _date_forms(d: date) -> set[str]:
    """How a date shows up in a Russian reply: ISO, 14.01.2027, 14.01 and 14 января."""
    return {
        d.strftime("%Y-%m-%d"),
        d.strftime("%d.%m.%Y"),
        d.strftime("%d.%m"),
        f"{d.day} {_MONTHS_GENITIVE[d.month - 1]}",
    }


def _collect(value: object, out: set[str]) -> None:
    if isinstance(value, list | tuple):
        for v in value:
            _collect(v, out)
        return
    if not isinstance(value, dict):
        return
    for key, v in value.items():
        if key in _DATE_FIELDS:
            for d in _days(v):
                out.update(_date_forms(d))
        elif key in _NUMBER_FIELDS and isinstance(v, int) and not isinstance(v, bool):
            out.update(_NUMBER.findall(str(v)))
        elif key in _TEXT_FIELDS and isinstance(v, str) and len(v.strip()) >= 3:
            out.add(v.strip())
        else:
            _collect(v, out)


def _owner_only(payload: dict[str, Any], ctx: CaseContext) -> dict[str, Any]:
    _collect(payload, ctx.owner_only_values)
    return {"visibility": "owner_only", "note": OWNER_ONLY_NOTE, **payload}


def _for_target(payload: dict[str, Any], own: bool, ctx: CaseContext) -> str:
    return dump(payload if own else _owner_only(payload, ctx))


async def _target(env: ToolEnv, ctx: CaseContext) -> tuple[str, bool] | None:
    """The subscription under investigation and whether it's own, read together."""
    await _resolve(ctx, env.gateway)
    if ctx.link_id is None:
        return None
    return ctx.link_id, ctx.is_own_subscription


def _no_target(ctx: CaseContext) -> str:
    if ctx.user_id is None:
        return dump({"note": NO_ACCOUNT})
    return dump({"note": NO_SUBSCRIPTION})


@dataclass(frozen=True)
class _Link:
    found: bool
    own: bool = False
    payload: dict[str, Any] | None = None


async def _lookup(env: ToolEnv, ctx: CaseContext, short_id: str) -> _Link | None:
    """None when the foreign lookup cap is used up; the sender's own ids don't count."""
    await _resolve(ctx, env.gateway)
    if short_id not in ctx.own_short_ids:
        if ctx.foreign_lookups >= MAX_FOREIGN_LOOKUPS:
            return None
        ctx.foreign_lookups += 1
    rows = await env.gateway.customer_subscription_by_link_id(short_id)
    if not rows:
        return _Link(found=False)
    owners = await env.gateway.customer_by_link_id(short_id)
    own = ctx.user_id is not None and {o["user_id"] for o in owners} == {ctx.user_id}
    payload: dict[str, Any] = {"found": True, "subscription": _subscription(rows[0])}
    if not own:
        payload["owner"] = (
            {k: owners[0][k] for k in ("user_id", "status", "created_at")} if owners else None
        )
        payload = _owner_only(payload, ctx)
        ctx.foreign_lookup = True
    return _Link(found=True, own=own, payload=payload)


def _select(ctx: CaseContext, short_id: str, link: _Link) -> None:
    ctx.link_id = short_id
    ctx.is_own_subscription = link.own


async def get_my_account(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    await _resolve(ctx, env.gateway)
    if ctx.user_id is None or ctx.sender.telegram_id is None:
        return dump({"note": NO_ACCOUNT})
    rows = await env.gateway.customer_by_telegram(ctx.sender.telegram_id)
    if not rows:
        return dump({"note": NO_ACCOUNT})
    row = rows[0]
    ctx.known_amounts.add(rub_rounded(row["balance_minor"] or 0))
    return dump(
        {
            "user_id": row["user_id"],
            "status": row["status"],
            "balance_rub": rub(row["balance_minor"]),
            "created_at": row["created_at"],
        }
    )


async def get_my_subscription(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    await _resolve(ctx, env.gateway)
    if ctx.user_id is None or ctx.sender.telegram_id is None:
        return dump({"note": NO_ACCOUNT})
    rows = await env.gateway.customer_subscriptions(ctx.sender.telegram_id)
    if not rows:
        return dump({"subscriptions": [], "note": NO_SUBSCRIPTION})
    current = ctx.link_id if ctx.is_own_subscription else None
    return dump(
        {"subscriptions": [{**_subscription(r), "current": r["link_id"] == current} for r in rows]}
    )


async def get_my_payments(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    await _resolve(ctx, env.gateway)
    if ctx.user_id is None or ctx.sender.telegram_id is None:
        return dump({"note": NO_ACCOUNT})
    rows = await env.gateway.customer_transactions(ctx.sender.telegram_id, PAYMENTS_LIMIT)
    payments = []
    for r in rows:
        ctx.known_amounts.add(rub_rounded(r["amount_minor"]))
        payments.append(
            {
                "type": r["type"],
                "amount_rub": rub(r["amount_minor"]),
                "completed": r["completed"],
                "payment_method": r["payment_method"],
                "created_at": r["created_at"],
            }
        )
    return dump({"payments": payments})


async def get_my_devices(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    target = await _target(env, ctx)
    if target is None:
        return _no_target(ctx)
    short, own = target
    rows = await env.gateway.subscription_devices(short)
    devices = [_pick(r, DEVICE_FIELDS) for r in rows]
    return _for_target({"devices": devices, "count": len(devices)}, own, ctx)


async def get_subscription_requests(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    target = await _target(env, ctx)
    if target is None:
        return _no_target(ctx)
    short, own = target
    rows = await env.gateway.subscription_requests(short, REQUESTS_LIMIT)
    return _for_target({"requests": [_pick(r, REQUEST_FIELDS) for r in rows]}, own, ctx)


async def get_connection_activity(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    target = await _target(env, ctx)
    if target is None:
        return _no_target(ctx)
    short, own = target
    rows = await env.gateway.subscription_activity(short)
    activity = _pick(rows[0], ACTIVITY_FIELDS) if rows else None
    return _for_target({"activity": activity}, own, ctx)


async def lookup_subscription_link(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    short_id = args["short_id"]
    if not SHORT_ID.fullmatch(short_id):
        raise ToolError("short_id must be 6-64 characters of A-Z, a-z, 0-9, '_' or '-'.")
    link = await _lookup(env, ctx, short_id)
    if link is None:
        raise ToolError(FOREIGN_LIMIT)
    if not link.found:
        return dump({"found": False, "note": "No subscription matches this link."})
    _select(ctx, short_id, link)
    return dump(link.payload)


async def lookup_sent_link(env: ToolEnv, args: dict[str, Any], ctx: CaseContext) -> str:
    ids = [s for s in dict.fromkeys(ctx.sent_short_ids) if SHORT_ID.fullmatch(s)]
    if not ids:
        return dump({"links": [], "note": "The customer sent no subscription links in text."})
    links: list[dict[str, Any]] = []
    selected = False
    for n, short_id in enumerate(ids[:MAX_SENT_LINKS], start=1):
        link = await _lookup(env, ctx, short_id)
        if link is None:
            links.append({"link": n, "skipped": "lookup limit reached"})
            continue
        entry: dict[str, Any] = {"link": n, **(link.payload or {"found": False})}
        if link.found and not selected:
            _select(ctx, short_id, link)
            entry["current"] = selected = True
        links.append(entry)
    if all("skipped" in link for link in links):
        raise ToolError(FOREIGN_LIMIT)
    return dump({"links": links})


TOOLS = (
    Tool(
        "get_my_account",
        "The sender's bot account: status, balance, registration date. "
        "Use for balance or account questions.",
        get_my_account,
    ),
    Tool(
        "get_my_subscription",
        "All of the sender's own subscriptions: status, trial, end date, device limit, tariff. "
        "`current` marks the one under investigation.",
        get_my_subscription,
    ),
    Tool(
        "get_my_devices",
        "Devices registered on the subscription under investigation. "
        "Use for device limit and 'too many devices' problems.",
        get_my_devices,
    ),
    Tool(
        "get_my_payments",
        "The sender's latest payments and deposits, newest first. Use for payment questions.",
        get_my_payments,
    ),
    Tool(
        "get_subscription_requests",
        "Recent subscription fetches by VPN apps (time, user agent, response type) for the "
        "subscription under investigation. Use when the app does not update or import.",
        get_subscription_requests,
    ),
    Tool(
        "get_connection_activity",
        "Last time online, first connection and last node for the subscription under "
        "investigation. Use when the customer says the VPN does not connect.",
        get_connection_activity,
    ),
    Tool(
        "lookup_sent_link",
        "Look up the subscriptions behind links the customer sent in text (shown to you as a "
        "placeholder). Use when the sender has no account or uses someone else's subscription.",
        lookup_sent_link,
    ),
    Tool(
        "lookup_subscription_link",
        "Look up a subscription by the id from a link the customer showed on a screenshot "
        "(the part after the last '/'). Not for ids from other sources.",
        lookup_subscription_link,
        {"short_id": {"type": "string", "description": "Subscription id from the link."}},
    ),
)
