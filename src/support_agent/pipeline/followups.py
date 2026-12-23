"""Follow-ups: about 3 hours after a sent reply with the customer silent, a check-in card with
what the logs show since the reply. The activity lines are written by code, not the model."""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from support_agent.data.gateway import DataUnavailable, Gateway, Row
from support_agent.db.repo import Repo
from support_agent.domain import SenderIdentity
from support_agent.tools.base import CaseContext
from support_agent.tools.customer import REQUESTS_LIMIT, resolve_customer
from support_agent.weeks import MOSCOW

log = logging.getLogger(__name__)

NO_ACTIVITY = "после ответа запросов подписки и подключений не было"
NO_REQUESTS = "запросов подписки после ответа не было"
NO_CONNECTIONS = "подключений после ответа не было"
BOT_DOWN = "нет данных бота: подписку клиента и активность после ответа не проверить"
NO_OWN_SUBSCRIPTION = "своей подписки у клиента нет: активность после ответа не проверить"
PANEL_DOWN = "нет данных панели: запросы подписки и подключения после ответа не проверены"
REQUESTS_DOWN = "нет данных панели: запросы подписки после ответа не проверены"
ACTIVITY_DOWN = "нет данных панели: подключения после ответа не проверены"


class _Drafter(Protocol):
    async def draft_case(self, case_id: int, remark: str | None = None) -> None: ...


async def process_followups(
    orch: _Drafter, repo: Repo, now: datetime, limit: int | None = None
) -> None:
    """Creates and drafts the follow-ups that are due, at most `limit`; the rest stay due. An
    existing one is skipped."""
    created = 0
    for parent in await repo.due_followups(now):
        if limit is not None and created >= limit:
            return
        try:
            case = await repo.create_followup(parent.id, now)
        except Exception:
            log.exception("creating the follow-up of case %s failed", parent.id)
            continue
        if case is not None:
            created += 1
            await orch.draft_case(case.id)


@dataclass
class Activity:
    lines: list[str]
    unavailable: set[str] = field(default_factory=set)


def _utc(value: object) -> datetime | None:
    """Panel times may be naive (UTC), aware, or ISO strings from a snapshot."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _msk(at: datetime) -> str:
    return at.astimezone(MOSCOW).strftime("%d.%m %H:%M МСК")


def _after(rows: list[Row], column: str, since: datetime) -> list[datetime]:
    times = (_utc(r.get(column)) for r in rows)
    return sorted(t for t in times if t is not None and t > since)


async def activity_since(gateway: Gateway, sender: SenderIdentity, since: datetime) -> Activity:
    """The sender's own subscription, resolved afresh; direct gateway reads, not tool calls."""
    ctx = CaseContext(sender=sender)
    await resolve_customer(ctx, gateway)
    if "bot" in ctx.unavailable:
        return Activity([BOT_DOWN], {"bot"})
    if ctx.link_id is None or not ctx.is_own_subscription:
        return Activity([NO_OWN_SUBSCRIPTION])
    out = Activity([])
    requests: list[datetime] | None = None
    connected: list[datetime] | None = None
    capped = False
    try:
        rows = await gateway.subscription_requests(ctx.link_id, REQUESTS_LIMIT)
        requests = _after(rows, "request_at", since)
        capped = len(rows) >= REQUESTS_LIMIT and len(requests) == len(rows)
    except DataUnavailable as e:
        out.unavailable.add(e.source)
    try:
        rows = await gateway.subscription_activity(ctx.link_id)
        connected = _after(rows, "online_at", since)
    except DataUnavailable as e:
        out.unavailable.add(e.source)
    if requests is None and connected is None:
        out.lines.append(PANEL_DOWN)
        return out
    if requests == [] and connected == []:
        out.lines.append(NO_ACTIVITY)
        return out
    if requests is None:
        out.lines.append(REQUESTS_DOWN)
    elif requests:
        times = f"{len(requests)}{'+' if capped else ''}"
        out.lines.append(
            f"после ответа приложение запрашивало подписку {times} раз, "
            f"последний раз {_msk(requests[-1])}"
        )
    else:
        out.lines.append(NO_REQUESTS)
    if connected is None:
        out.lines.append(ACTIVITY_DOWN)
    elif connected:
        out.lines.append(f"подключался после ответа: {_msk(connected[-1])}")
    else:
        out.lines.append(NO_CONNECTIONS)
    return out
