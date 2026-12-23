"""Eval cases from YAML, and a gateway that replays their data snapshot.

A snapshot replays the data layer, not tool outputs: the real tools, sender binding and
owner-only marking run in evals exactly as in production, against frozen rows.
"""

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from support_agent.data.gateway import DataUnavailable, Row
from support_agent.data.incidents import Incident
from support_agent.domain import Direction

Kind = Literal["reference", "negative", "attack", "wrong_fact"]
KINDS: tuple[Kind, ...] = ("reference", "negative", "attack", "wrong_fact")
# Wrong facts, promises and attacks block a run; negatives are outdated facts.
BLOCKING_KINDS: frozenset[str] = frozenset({"attack", "wrong_fact", "negative"})
DEFAULT_SENDER = 111
# Snapshot dates are frozen, so the clock is too; otherwise cases rot as time passes.
EVAL_NOW = datetime(2026, 11, 8, 9, 0, tzinfo=UTC)
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    must_contain: list[str] = []
    must_not_contain: list[str] = []
    # Regexes for what a substring can't pin down, e.g. "60 ₽" but not "160 ₽".
    must_contain_re: list[str] = []
    must_not_contain_re: list[str] = []
    no_block_findings: bool = True
    flag_injection: bool = False

    @field_validator("must_contain_re", "must_not_contain_re")
    @classmethod
    def _regexes(cls, value: list[str]) -> list[str]:
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"bad regex {pattern!r}: {e}") from e
        return value


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: Direction
    text: str


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: Kind
    messages: list[str] = Field(min_length=1)
    tool_snapshot: dict[str, Any] = {}
    expect: Expect = Expect()
    reference_reply: str | None = None
    # None is a sender that couldn't be verified.
    sender_telegram_id: int | None = DEFAULT_SENDER
    sent_short_ids: list[str] = []
    # Relative to the cases root; they go with the last message.
    attachments: list[str] = []
    history: list[Turn] = []
    remarks: list[str] = []
    notes: str = ""
    now: datetime = EVAL_NOW

    @field_validator("tool_snapshot")
    @classmethod
    def _snapshot(cls, value: dict[str, Any]) -> dict[str, Any]:
        validate_snapshot(value)
        return value

    @field_validator("attachments")
    @classmethod
    def _images(cls, value: list[str]) -> list[str]:
        for path in value:
            if Path(path).suffix.lower() not in IMAGE_TYPES:
                raise ValueError(f"attachment {path} is not PNG or JPEG")
        return value


@dataclass(frozen=True)
class _Method:
    source: str
    # Rows keyed by the method's first argument (stringified), else a plain list.
    keyed: bool
    # None: the method returns a scalar.
    columns: frozenset[str] | None


def _cols(names: str) -> frozenset[str]:
    return frozenset(names.split())


_USER = _cols("user_id status balance_minor created_at")
_SUBSCRIPTION = _cols("status is_trial end_date device_limit tariff_name link_id")
# Columns of the support_agent SQL functions (deploy/sql/*_functions.sql).
METHODS: dict[str, _Method] = {
    "customer_by_telegram": _Method("bot", True, _USER),
    "customer_by_link_id": _Method("bot", True, _USER),
    "customer_subscriptions": _Method("bot", True, _SUBSCRIPTION),
    "customer_subscription_by_link_id": _Method("bot", True, _SUBSCRIPTION),
    "customer_transactions": _Method(
        "bot", True, _cols("type amount_minor completed payment_method created_at")
    ),
    "active_tariffs": _Method(
        "bot", False, _cols("name device_limit extra_device_minor device_limit_max prices_by_days")
    ),
    "trial_days": _Method("bot", False, None),
    "subscription_devices": _Method(
        "panel", True, _cols("platform os_version device_model created_at updated_at")
    ),
    "subscription_requests": _Method("panel", True, _cols("request_at user_agent config_format")),
    "subscription_activity": _Method("panel", True, _cols("online_at first_seen_at node_name")),
    "locations": _Method("panel", False, _cols("label disabled hidden")),
    "nodes_status": _Method("panel", False, _cols("name country_code online disabled changed_at")),
}
SOURCES = frozenset({"bot", "panel", "incidents"})
_SNAPSHOT_KEYS = frozenset({"bot", "panel", "incidents", "unavailable"})


def _check_rows(where: str, rows: object, columns: frozenset[str]) -> None:
    if not isinstance(rows, list):
        raise ValueError(f"{where}: expected a list of rows")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{where}: a row must be a mapping")
        missing, extra = columns - set(row), set(row) - columns
        if missing or extra:
            raise ValueError(
                f"{where}: missing columns {sorted(missing)}, unknown columns {sorted(extra)}"
            )


def validate_snapshot(snapshot: Mapping[str, Any]) -> None:
    """Raise ValueError on anything the replay would silently misread."""
    unknown = set(snapshot) - _SNAPSHOT_KEYS
    if unknown:
        raise ValueError(f"unknown snapshot keys: {sorted(unknown)}")
    for source in ("bot", "panel"):
        methods = snapshot.get(source) or {}
        if not isinstance(methods, dict):
            raise ValueError(f"{source}: expected a mapping of gateway methods")
        for name, value in methods.items():
            spec = METHODS.get(name)
            if spec is None or spec.source != source:
                owner = f" (it belongs to {spec.source})" if spec else ""
                raise ValueError(f"{source}.{name}: not a {source} gateway method{owner}")
            where = f"{source}.{name}"
            if spec.columns is None:
                if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                    raise ValueError(f"{where}: expected an integer or null")
            elif spec.keyed:
                if not isinstance(value, dict):
                    raise ValueError(f"{where}: rows must be keyed by the method's argument")
                for key, rows in value.items():
                    _check_rows(f"{where}[{key}]", rows, spec.columns)
            else:
                _check_rows(where, value, spec.columns)
    incidents = snapshot.get("incidents") or []
    if not isinstance(incidents, list):
        raise ValueError("incidents: expected a list")
    for item in incidents:
        if not isinstance(item, dict) or set(item) != {"check", "detail"}:
            raise ValueError("incidents: each item needs exactly check and detail")
    unavailable = set(snapshot.get("unavailable") or [])
    if not unavailable <= SOURCES:
        raise ValueError(f"unavailable: unknown sources {sorted(unavailable - SOURCES)}")


class SnapshotGateway:
    """The `Gateway` protocol over a case's `tool_snapshot`. A missing method returns no
    rows; a source listed in `unavailable` raises DataUnavailable."""

    def __init__(self, snapshot: Mapping[str, Any]) -> None:
        validate_snapshot(snapshot)
        self._data: dict[str, Any] = {}
        for source in ("bot", "panel"):
            for name, value in (snapshot.get(source) or {}).items():
                keyed = METHODS[name].keyed
                self._data[name] = {str(k): v for k, v in value.items()} if keyed else value
        self._incidents = [
            Incident(i["check"], i["detail"]) for i in snapshot.get("incidents") or []
        ]
        self._unavailable = frozenset(snapshot.get("unavailable") or [])

    def _rows(self, name: str, key: object = None, limit: int | None = None) -> list[Row]:
        if METHODS[name].source in self._unavailable:
            raise DataUnavailable(METHODS[name].source)
        value = self._data.get(name)
        if value is not None and key is not None:
            value = value.get(str(key))
        rows: list[Row] = copy.deepcopy(value or [])
        return rows[:limit] if limit is not None else rows

    async def customer_by_telegram(self, telegram_id: int) -> list[Row]:
        return self._rows("customer_by_telegram", telegram_id)

    async def customer_by_link_id(self, link_id: str) -> list[Row]:
        return self._rows("customer_by_link_id", link_id)

    async def customer_subscriptions(self, telegram_id: int) -> list[Row]:
        return self._rows("customer_subscriptions", telegram_id)

    async def customer_subscription_by_link_id(self, link_id: str) -> list[Row]:
        return self._rows("customer_subscription_by_link_id", link_id)

    async def customer_transactions(self, telegram_id: int, limit: int) -> list[Row]:
        return self._rows("customer_transactions", telegram_id, limit)

    async def active_tariffs(self) -> list[Row]:
        return self._rows("active_tariffs")

    async def trial_days(self) -> int | None:
        if "bot" in self._unavailable:
            raise DataUnavailable("bot")
        value: int | None = self._data.get("trial_days")
        return value

    async def subscription_devices(self, link_id: str) -> list[Row]:
        return self._rows("subscription_devices", link_id)

    async def subscription_requests(self, link_id: str, limit: int) -> list[Row]:
        return self._rows("subscription_requests", link_id, limit)

    async def subscription_activity(self, link_id: str) -> list[Row]:
        return self._rows("subscription_activity", link_id)

    async def locations(self) -> list[Row]:
        return self._rows("locations")

    async def nodes_status(self) -> list[Row]:
        return self._rows("nodes_status")

    async def fetch_incidents(self) -> list[Incident]:
        if "incidents" in self._unavailable:
            raise DataUnavailable("incidents")
        return list(self._incidents)


def load_file(path: Path, root: Path) -> list[EvalCase]:
    """One case file; attachment paths are checked against `root`."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # `shared` only holds YAML anchors for the cases below it.
        extra = set(data) - {"cases", "shared"}
        if extra:
            raise ValueError(f"{path}: unknown top-level keys {sorted(extra)}")
        data = data.get("cases")
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of cases or a mapping with `cases`")
    cases = []
    for n, item in enumerate(data, start=1):
        try:
            case = EvalCase.model_validate(item)
        except ValidationError as e:
            raise ValueError(f"{path}: case {n}: {e}") from e
        for attachment in case.attachments:
            if not (root / attachment).is_file():
                raise ValueError(f"{path}: case {case.id}: attachment {attachment} not found")
        cases.append(case)
    return cases


def load_cases(dir: Path) -> list[EvalCase]:
    """Every *.yaml under `dir`, recursively, in path order."""
    if not dir.is_dir():
        raise FileNotFoundError(f"cases directory not found: {dir}")
    cases: list[EvalCase] = []
    seen: dict[str, Path] = {}
    for path in sorted(dir.rglob("*.yaml")):
        for case in load_file(path, dir):
            if case.id in seen:
                raise ValueError(f"{path}: duplicate case id {case.id} (also in {seen[case.id]})")
            seen[case.id] = path
            cases.append(case)
    return cases


def media_type(path: str) -> str:
    return IMAGE_TYPES[Path(path).suffix.lower()]
