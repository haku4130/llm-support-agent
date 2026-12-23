import logging
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from support_agent.db.repo import Repo, WeeklyStats
from support_agent.weeks import OWNER_TZ, local_midnight, week_key

log = logging.getLogger(__name__)

SEND_HOUR = 9
SENDING_TTL = timedelta(minutes=10)
RETRY_BACKOFF = timedelta(minutes=15)


class Notifier(Protocol):
    async def notify_strict(self, text: str) -> None: ...


def _share(part: int, whole: int) -> str:
    return "—" if whole == 0 else f"{round(part * 100 / whole)}%"


def render_weekly(stats: WeeklyStats) -> str:
    if stats.median_latency_s is None:
        latency = "нет данных"
    else:
        latency = f"{stats.median_latency_s / 60:.1f} мин"
    spend = stats.spend_usd.quantize(Decimal("0.01"))
    return "\n".join(
        [
            "Итоги недели",
            f"кейсов: {stats.cases}",
            f"отправлено без правок: {stats.sent_as_is} из {stats.cases}"
            f" ({_share(stats.sent_as_is, stats.cases)})",
            f"отправлено после замечаний: {stats.sent_after_remarks}",
            f"отвечено вручную: {stats.owner_replied}",
            f"отклонено: {stats.dismissed}",
            f"заблокировано проверкой: {stats.blocked}",
            f"неверных фактов: {stats.wrong_facts}",
            f"медианная задержка: {latency}",
            f"ранних стартов: {stats.early_starts}, клиент дописал: {stats.early_premature}",
            f"шумовых сообщений: {stats.noise_messages}",
            f"расход: ${spend:.2f}",
        ]
    )


async def maybe_send_weekly(repo: Repo, cards: Notifier, now: datetime) -> bool:
    """From Monday 09:00 owner time until sent: the Monday-to-Monday week that ended on this
    week's Monday. The key is claimed before sending, so concurrent ticks can't both send; a
    crashed claim is retaken after SENDING_TTL, a failed send is retried after RETRY_BACKOFF."""
    local = now.astimezone(OWNER_TZ)
    if local.weekday() == 0 and local.hour < SEND_HOUR:
        return False
    until = local_midnight(local, -local.weekday())
    since = local_midnight(local, -local.weekday() - 7)
    key = f"weekly_sent:{week_key(since)}"
    if not _due(await repo.get_state(key), now):
        return False
    claim = {"state": "sending", "at": now.isoformat()}
    if not await repo.claim_state(key, claim, now=now, sending_ttl=SENDING_TTL):
        return False
    try:
        stats = await repo.weekly_stats(since, until)
        await cards.notify_strict(render_weekly(stats))
    except Exception:
        log.exception("weekly summary failed, retrying after %s", RETRY_BACKOFF)
        failed = {"state": "failed", "retry_after": (now + RETRY_BACKOFF).isoformat()}
        await _mark(repo, key, failed)
        return False
    await _mark(repo, key, {"state": "sent", "at": now.isoformat()})
    return True


def _due(state: Any, now: datetime) -> bool:
    """False when the week is sent, being sent, or backing off; the claim re-checks atomically."""
    if not isinstance(state, dict):
        return True
    match state.get("state"):
        case "sending":
            return datetime.fromisoformat(state["at"]) < now - SENDING_TTL
        case "failed":
            return datetime.fromisoformat(state["retry_after"]) <= now
        case _:
            return False


async def _mark(repo: Repo, key: str, state: dict[str, str]) -> None:
    try:
        await repo.set_state(key, state)
    except Exception:
        log.exception("recording %s as %s failed", key, state["state"])
