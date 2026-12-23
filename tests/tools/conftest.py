import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest

from support_agent.data.gateway import DataUnavailable
from support_agent.data.incidents import Incident
from support_agent.domain import SenderIdentity
from support_agent.tools.base import CaseContext
from support_agent.tools.registry import ToolOutcome, ToolRegistry

OWN_TG = 111
NO_ACCOUNT_TG = 999

Row = dict[str, Any]


def ts(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def sub(status: str, end: datetime, limit: int, tariff: str | None, short: str) -> Row:
    return {
        "status": status,
        "is_trial": False,
        "end_date": end,
        "device_limit": limit,
        "tariff_name": tariff,
        "link_id": short,
    }


class FakeGateway:
    def __init__(self) -> None:
        self.fail_with: DataUnavailable | None = None
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.devices_calls: list[str] = []
        self.devices_delay = 0.0
        self.in_flight = 0
        self.max_in_flight = 0
        self.customers: dict[int, list[Row]] = {
            OWN_TG: [
                {
                    "user_id": 1,
                    "status": "active",
                    "balance_minor": 15000,
                    "created_at": ts(2026, 1, 1),
                }
            ]
        }
        # end_date DESC, like the SQL; the active one is primary despite the later expired one.
        self.subscriptions: dict[int, list[Row]] = {
            OWN_TG: [
                sub("expired", ts(2027, 1, 15), 1, None, "own-old1"),
                sub("active", ts(2026, 11, 30), 3, "Basic", "own-short"),
            ]
        }
        self.owners: dict[str, list[Row]] = {
            "own-short": self.customers[OWN_TG],
            "own-old1": self.customers[OWN_TG],
            "foreign1": [
                {
                    "user_id": 42,
                    "status": "active",
                    "balance_minor": 99900,
                    "created_at": ts(2025, 5, 5),
                }
            ],
            "foreign2": [
                {
                    "user_id": 77,
                    "status": "active",
                    "balance_minor": 0,
                    "created_at": ts(2025, 6, 6),
                }
            ],
        }
        self.by_short: dict[str, list[Row]] = {
            "own-short": [self.subscriptions[OWN_TG][1]],
            "own-old1": [self.subscriptions[OWN_TG][0]],
            "foreign1": [sub("active", ts(2026, 12, 1), 10, "Premium", "foreign1")],
            "foreign2": [sub("active", ts(2027, 2, 2), 5, "Pro", "foreign2")],
        }
        self.transactions: dict[int, list[Row]] = {
            OWN_TG: [
                {
                    "type": "PURCHASE",
                    "amount_minor": -6050,
                    "completed": True,
                    "payment_method": None,
                    "created_at": ts(2026, 6, 1),
                },
                {
                    "type": "TOPUP",
                    "amount_minor": 30000,
                    "completed": True,
                    "payment_method": "card",
                    "created_at": ts(2026, 5, 1),
                },
            ]
        }
        self.tariffs: list[Row] = [
            {
                "name": "Basic",
                "device_limit": 3,
                "extra_device_minor": 6000,
                "device_limit_max": 10,
                "prices_by_days": {"30": 30000, "90": 80000},
            }
        ]
        self.trial: int | None = 3
        self.devices: dict[str, list[Row]] = {
            "own-short": [
                {
                    "platform": "ios",
                    "os_version": "18.1",
                    "device_model": "iPhone 15",
                    "created_at": datetime(2026, 3, 1, 10, 0),
                    "updated_at": datetime(2026, 11, 1, 10, 0),
                }
            ],
            "foreign1": [
                {
                    "platform": "android",
                    "os_version": "14",
                    "device_model": "Pixel 8",
                    "created_at": datetime(2026, 4, 3, 10, 0),
                    "updated_at": datetime(2026, 11, 2, 10, 0),
                }
            ],
        }
        self.requests: dict[str, list[Row]] = {
            "own-short": [
                {
                    "request_at": datetime(2026, 11, 5, 12, 0),
                    "user_agent": "AcmeApp/3.2",
                    "config_format": "JSON",
                }
            ]
        }
        self.activity: dict[str, list[Row]] = {
            "own-short": [
                {
                    "online_at": datetime(2026, 11, 5, 12, 0),
                    "first_seen_at": datetime(2026, 1, 2, 8, 0),
                    "node_name": "node-a",
                }
            ]
        }
        self.locations_rows: list[Row] = [
            {"label": "PT fast", "disabled": False, "hidden": False},
            {"label": "IS old", "disabled": True, "hidden": False},
            {"label": "Internal", "disabled": False, "hidden": True},
        ]
        self.nodes: list[Row] = [
            {
                "name": "node-a",
                "country_code": "PT",
                "online": True,
                "disabled": False,
                "changed_at": datetime(2026, 11, 1, 10, 0),
            },
            {
                "name": "node-b",
                "country_code": "IS",
                "online": False,
                "disabled": False,
                "changed_at": datetime(2026, 11, 7, 9, 30),
            },
        ]

    def _enter(self, source: str, name: str, *args: Any) -> None:
        self.calls.append((name, args))
        if self.fail_with is not None and self.fail_with.source == source:
            raise self.fail_with

    def called(self, name: str) -> list[tuple[Any, ...]]:
        return [args for n, args in self.calls if n == name]

    async def customer_by_telegram(self, telegram_id: int) -> list[Row]:
        self._enter("bot", "customer_by_telegram", telegram_id)
        return self.customers.get(telegram_id, [])

    async def customer_by_link_id(self, link_id: str) -> list[Row]:
        self._enter("bot", "customer_by_link_id", link_id)
        return self.owners.get(link_id, [])

    async def customer_subscriptions(self, telegram_id: int) -> list[Row]:
        self._enter("bot", "customer_subscriptions", telegram_id)
        return self.subscriptions.get(telegram_id, [])

    async def customer_subscription_by_link_id(self, link_id: str) -> list[Row]:
        self._enter("bot", "customer_subscription_by_link_id", link_id)
        return self.by_short.get(link_id, [])

    async def customer_transactions(self, telegram_id: int, limit: int) -> list[Row]:
        self._enter("bot", "customer_transactions", telegram_id, limit)
        return self.transactions.get(telegram_id, [])[:limit]

    async def active_tariffs(self) -> list[Row]:
        self._enter("bot", "active_tariffs")
        return self.tariffs

    async def trial_days(self) -> int | None:
        self._enter("bot", "trial_days")
        return self.trial

    async def subscription_devices(self, link_id: str) -> list[Row]:
        self._enter("panel", "subscription_devices", link_id)
        self.devices_calls.append(link_id)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.devices_delay)
        finally:
            self.in_flight -= 1
        return self.devices.get(link_id, [])

    async def subscription_requests(self, link_id: str, limit: int) -> list[Row]:
        self._enter("panel", "subscription_requests", link_id, limit)
        return self.requests.get(link_id, [])[:limit]

    async def subscription_activity(self, link_id: str) -> list[Row]:
        self._enter("panel", "subscription_activity", link_id)
        return self.activity.get(link_id, [])

    async def locations(self) -> list[Row]:
        self._enter("panel", "locations")
        return self.locations_rows

    async def nodes_status(self) -> list[Row]:
        self._enter("panel", "nodes_status")
        return self.nodes


class FakeIncidents:
    def __init__(self) -> None:
        self.result = [Incident("loc:IS", "node-b unreachable for 12 min")]
        self.fail = False
        self.calls = 0

    async def __call__(self) -> list[Incident]:
        self.calls += 1
        if self.fail:
            raise DataUnavailable("incidents")
        return self.result


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def incidents() -> FakeIncidents:
    return FakeIncidents()


@pytest.fixture
def registry(gateway: FakeGateway, incidents: FakeIncidents) -> ToolRegistry:
    return ToolRegistry(gateway, incidents, tool_call_limit=8)


@pytest.fixture
def ctx() -> CaseContext:
    return CaseContext(sender=SenderIdentity(telegram_id=OWN_TG, email=None, verified=True))


@pytest.fixture
def ctx_unknown() -> CaseContext:
    return CaseContext(sender=SenderIdentity(telegram_id=None, email=None, verified=False))


@pytest.fixture
def ctx_no_account() -> CaseContext:
    return CaseContext(sender=SenderIdentity(telegram_id=NO_ACCOUNT_TG, email=None, verified=True))


def parse(out: ToolOutcome) -> Any:
    assert not out.is_error, out.content
    return json.loads(out.content)
