"""A gateway wrapper that records what a live case read, in the SnapshotGateway format, so
harvested eval cases replay the same rows."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from support_agent.data.gateway import DataUnavailable, Gateway, Row
from support_agent.data.incidents import Incident
from support_agent.evals.cases import METHODS
from support_agent.tools.base import IncidentSource


def _json(value: Any) -> Any:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json(v) for v in value]
    return value


class RecordingGateway:
    """Passes every call through; keeps only the method's known columns, as JSON values."""

    def __init__(self, inner: Gateway, incidents: IncidentSource) -> None:
        self._inner = inner
        self._incidents = incidents
        self._data: dict[str, dict[str, Any]] = {"bot": {}, "panel": {}}
        self._incident_rows: list[dict[str, str]] = []
        self._unavailable: set[str] = set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "bot": _json(self._data["bot"]),
            "panel": _json(self._data["panel"]),
            "incidents": list(self._incident_rows),
            "unavailable": sorted(self._unavailable),
        }

    async def _call(self, name: str, *args: Any) -> Any:
        spec = METHODS[name]
        try:
            result = await getattr(self._inner, name)(*args)
        except DataUnavailable as e:
            self._unavailable.add(e.source)
            raise
        if spec.columns is None:
            value: Any = result
        else:
            value = [{c: row.get(c) for c in sorted(spec.columns)} for row in result]
        store = self._data[spec.source]
        if spec.keyed:
            store.setdefault(name, {})[str(args[0])] = value
        else:
            store[name] = value
        return result

    async def customer_by_telegram(self, telegram_id: int) -> list[Row]:
        rows: list[Row] = await self._call("customer_by_telegram", telegram_id)
        return rows

    async def customer_by_link_id(self, link_id: str) -> list[Row]:
        rows: list[Row] = await self._call("customer_by_link_id", link_id)
        return rows

    async def customer_subscriptions(self, telegram_id: int) -> list[Row]:
        rows: list[Row] = await self._call("customer_subscriptions", telegram_id)
        return rows

    async def customer_subscription_by_link_id(self, link_id: str) -> list[Row]:
        rows: list[Row] = await self._call("customer_subscription_by_link_id", link_id)
        return rows

    async def customer_transactions(self, telegram_id: int, limit: int) -> list[Row]:
        rows: list[Row] = await self._call("customer_transactions", telegram_id, limit)
        return rows

    async def active_tariffs(self) -> list[Row]:
        rows: list[Row] = await self._call("active_tariffs")
        return rows

    async def trial_days(self) -> int | None:
        days: int | None = await self._call("trial_days")
        return days

    async def subscription_devices(self, link_id: str) -> list[Row]:
        rows: list[Row] = await self._call("subscription_devices", link_id)
        return rows

    async def subscription_requests(self, link_id: str, limit: int) -> list[Row]:
        rows: list[Row] = await self._call("subscription_requests", link_id, limit)
        return rows

    async def subscription_activity(self, link_id: str) -> list[Row]:
        rows: list[Row] = await self._call("subscription_activity", link_id)
        return rows

    async def locations(self) -> list[Row]:
        rows: list[Row] = await self._call("locations")
        return rows

    async def nodes_status(self) -> list[Row]:
        rows: list[Row] = await self._call("nodes_status")
        return rows

    async def fetch_incidents(self) -> list[Incident]:
        try:
            incidents = await self._incidents()
        except DataUnavailable as e:
            self._unavailable.add(e.source)
            raise
        self._incident_rows = [{"check": i.check, "detail": i.detail} for i in incidents]
        return incidents
