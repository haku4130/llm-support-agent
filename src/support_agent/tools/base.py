import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from support_agent.data.gateway import Gateway
from support_agent.data.incidents import Incident
from support_agent.domain import SenderIdentity

IncidentSource = Callable[[], Awaitable[list[Incident]]]


@dataclass
class CaseContext:
    """Per-run state. `link_id` is the subscription under investigation and
    `is_own_subscription` whether it belongs to the sender."""

    sender: SenderIdentity
    user_id: int | None = None
    link_id: str | None = None
    is_own_subscription: bool = False
    owner_only_values: set[str] = field(default_factory=set)
    known_amounts: set[int] = field(default_factory=set)
    unavailable: set[str] = field(default_factory=set)
    tool_calls: int = 0
    # Ids from links in stored messages; the model only sees them masked.
    sent_short_ids: tuple[str, ...] = ()
    resolved: bool = False
    own_short_ids: frozenset[str] = frozenset()
    # Lookups of links that aren't the sender's own, misses included.
    foreign_lookups: int = 0
    # True once someone else's subscription was found; the card warns on it.
    foreign_lookup: bool = False
    # Tool calls of one case run one at a time: parallel tool_use blocks share this state.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)


@dataclass(frozen=True)
class ToolEnv:
    gateway: Gateway
    incidents: IncidentSource


Handler = Callable[[ToolEnv, dict[str, Any], CaseContext], Awaitable[str]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: Handler
    properties: dict[str, dict[str, str]] = field(default_factory=dict)


class ToolError(Exception):
    """An expected failure, shown to the model as an error result."""


def _json_default(value: object) -> str:
    if isinstance(value, datetime | date):
        return value.isoformat()
    raise TypeError(f"not serializable: {type(value).__name__}")


def dump(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def rub(kopeks: int | None) -> int | float | None:
    if kopeks is None:
        return None
    return kopeks // 100 if kopeks % 100 == 0 else kopeks / 100


def rub_rounded(kopeks: int) -> int:
    """Absolute amount in whole rubles, half up, as the post-check compares it."""
    return (abs(kopeks) + 50) // 100
