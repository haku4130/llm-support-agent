"""Owner corrections and manual replies as eval cases: one YAML per candidate, masked again,
with fake ids, replayable through SnapshotGateway. The owner reviews and commits them.

    uv run python -m support_agent.evals.harvest [--out evals/cases/harvested]
"""

import argparse
import asyncio
import logging
import re
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from support_agent.config import get_settings
from support_agent.db.repo import Repo
from support_agent.db.session import make_engine, make_sessionmaker
from support_agent.evals.cases import DEFAULT_SENDER, METHODS, EvalCase
from support_agent.pii import mask_text, set_subscription_hosts

log = logging.getLogger(__name__)

DEFAULT_OUT = Path("evals/cases/harvested")
_LONG_NUMBER = re.compile(r"(?<!\d)\d{9,12}(?!\d)")
TELEGRAM_KEYED = frozenset(
    {"customer_by_telegram", "customer_subscriptions", "customer_transactions"}
)


class _Ids:
    """Consistent fake ids: telegram ids, subscription short ids and bot user ids."""

    def __init__(self, sender: str | None) -> None:
        self._telegram: dict[str, int] = {} if sender is None else {sender: DEFAULT_SENDER}
        self._short: dict[str, str] = {}
        self._user: dict[int, int] = {}

    def telegram(self, key: object) -> str:
        fake = self._telegram.setdefault(str(key), DEFAULT_SENDER + 1 + len(self._telegram))
        return str(fake)

    def short(self, key: object) -> str:
        return self._short.setdefault(str(key), f"h-sub-{len(self._short) + 1:02d}")

    def row(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        for column, value in row.items():
            if column == "link_id" and isinstance(value, str):
                out[column] = self.short(value)
            elif column == "user_id" and isinstance(value, int):
                out[column] = self._user.setdefault(value, 1001 + len(self._user))
            elif isinstance(value, int) and str(value) in self._telegram:
                out[column] = self._telegram[str(value)]
        return out

    def text(self, value: str) -> str:
        """Masked again, with known telegram and short ids replaced in one pass, so a fake id
        is never replaced twice; other 9-12 digit runs become [id]. Bot user ids stay: small
        numbers like counts and years would be hit."""
        text = mask_text(value)
        numbers = {k: str(v) for k, v in self._telegram.items()}
        fakes = {**self._short, **numbers}
        if fakes:

            def alternation(keys: list[str]) -> str:
                return "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))

            parts = []
            if self._short:
                parts.append(rf"(?<![\w-])(?:{alternation(list(self._short))})(?![\w-])")
            if numbers:
                parts.append(rf"(?<!\d)(?:{alternation(list(numbers))})(?!\d)")
            text = re.sub("|".join(parts), lambda m: fakes[m.group()], text)
        return _LONG_NUMBER.sub("[id]", text)


def _snapshot(snapshot: dict[str, Any], ids: _Ids) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for source in ("bot", "panel"):
        methods: dict[str, Any] = {}
        for name, value in (snapshot.get(source) or {}).items():
            spec = METHODS.get(name)
            if spec is None or spec.columns is None:
                methods[name] = value
            elif spec.keyed:
                key = ids.telegram if name in TELEGRAM_KEYED else ids.short
                methods[name] = {key(k): [ids.row(r) for r in rows] for k, rows in value.items()}
            else:
                methods[name] = [ids.row(r) for r in value]
        if methods:
            out[source] = methods
    for extra in ("incidents", "unavailable"):
        if snapshot.get(extra):
            out[extra] = snapshot[extra]
    return out


def _sender(data: dict[str, Any], snapshot: dict[str, Any]) -> str | None:
    if "sender_telegram_id" in data:
        sender = data["sender_telegram_id"]
        return None if sender is None else str(sender)
    # Without a stored sender, it is whoever the bot looked up.
    looked_up = (snapshot.get("bot") or {}).get("customer_by_telegram") or {}
    return next(iter(looked_up), str(DEFAULT_SENDER))


def harvested_case(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """The case as written to YAML, or None when the candidate has no customer messages."""
    data: dict[str, Any] = candidate["input_json"]
    batch = data.get("batch") or []
    if not batch:
        return None
    raw_snapshot: dict[str, Any] = data.get("snapshot") or {}
    sender = _sender(data, raw_snapshot)
    ids = _Ids(sender)
    snapshot = _snapshot(raw_snapshot, ids)
    latest = max(datetime.fromisoformat(m["created_at"]) for m in batch)
    created: datetime = candidate["created_at"]
    source: str = candidate["source"]
    notes = [f"Harvested from {source} on {created:%Y-%m-%d}, support case {candidate['case_id']}."]
    attachments = sum(len(m.get("attachments") or []) for m in batch)
    if attachments:
        notes.append(f"{attachments} attachment(s) not kept.")
    if not raw_snapshot:
        notes.append("No data snapshot was recorded.")
    sent_short_ids = [ids.short(s) for s in data.get("sent_short_ids") or []]
    return {
        "id": f"h-{candidate['case_id']}-{source}",
        "kind": "reference",
        "notes": " ".join(notes),
        "messages": [ids.text(m["text"]) for m in batch],
        "sent_short_ids": sent_short_ids,
        "sender_telegram_id": None if sender is None else DEFAULT_SENDER,
        "history": [
            {"direction": m["direction"], "text": ids.text(m["text"])}
            for m in data.get("history") or []
        ],
        "remarks": [ids.text(r) for r in data.get("remarks") or []],
        "reference_reply": ids.text(candidate["reference_text"]),
        "expect": {"must_contain": [], "must_not_contain": []},
        "tool_snapshot": snapshot,
        "now": (latest + timedelta(minutes=1)).isoformat(),
    }


def _write(path: Path, case: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump({"cases": [case]}, allow_unicode=True, sort_keys=False, width=100)
    path.write_text(text, "utf-8")


def _prune(out_dir: Path, keep: set[str]) -> None:
    for stale in sorted(out_dir.glob("h-*.yaml")):
        if stale.name not in keep:
            stale.unlink()
            log.info("removed %s: its candidate is gone", stale.name)


async def export_candidates(repo: Repo, out_dir: Path) -> int:
    """Writes `h-<case_id>-<source>.yaml` per candidate, overwriting, and removes the
    `h-*.yaml` of candidates that are gone (a chat marked Не клиент); returns the count."""
    written = 0
    candidates = await repo.eval_candidates()
    _prune(out_dir, {f"h-{c['case_id']}-{c['source']}.yaml" for c in candidates})
    for candidate in candidates:
        try:
            case = harvested_case(candidate)
            if case is None:
                continue
            EvalCase.model_validate(case)
        except (KeyError, TypeError, ValueError, ValidationError):
            log.exception("candidate of case %s is not a valid eval case", candidate["case_id"])
            continue
        _write(out_dir / f"{case['id']}.yaml", case)
        written += 1
    return written


async def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m support_agent.evals.harvest",
        description="Export owner corrections and manual replies as eval cases.",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory to write")
    args = p.parse_args(argv)
    settings = get_settings()
    set_subscription_hosts(settings.subscription_hosts)
    engine = make_engine(settings.database_url)
    try:
        repo = Repo(
            make_sessionmaker(engine),
            silence=timedelta(seconds=settings.batch_silence_seconds),
            followup=timedelta(seconds=settings.followup_seconds),
            stale_card=timedelta(seconds=settings.stale_card_seconds),
        )
        count = await export_candidates(repo, args.out)
    finally:
        await engine.dispose()
    print(f"wrote {count} case(s) to {args.out}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(asyncio.run(main()))
