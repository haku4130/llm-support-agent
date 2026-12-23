import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy.engine import URL

from support_agent.config import get_settings
from support_agent.db.repo import Repo
from support_agent.domain import Direction, SenderIdentity
from support_agent.evals.cases import DEFAULT_SENDER, SnapshotGateway, load_cases
from support_agent.evals.harvest import export_candidates, main
from support_agent.tools.base import CaseContext
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry
from tests.db import conftest as db
from tests.db.conftest import MakeMsg

db_url, repo, now, make_msg = db.db_url, db.repo, db.now, db.make_msg

TG = 5550001234
SHORT = "realShort-777"
PHONE = "+7 912 345-67-89"
OTHER_ID = 98765432101


def snapshot(user_id: int = 4242) -> dict[str, Any]:
    user = {"user_id": user_id, "status": "active", "balance_minor": 0, "created_at": "2026-01-01"}
    sub = {
        "status": "active",
        "is_trial": False,
        "end_date": "2026-12-01T00:00:00+00:00",
        "device_limit": 3,
        "tariff_name": "Базовый",
        "link_id": SHORT,
    }
    return {
        "bot": {
            "customer_by_telegram": {str(TG): [user]},
            "customer_subscriptions": {str(TG): [sub]},
            "customer_by_link_id": {SHORT: [user]},
            "customer_subscription_by_link_id": {SHORT: [sub]},
            "trial_days": 3,
        },
        "panel": {
            "subscription_requests": {
                SHORT: [
                    {
                        "request_at": "2026-11-05T12:00:00",
                        "user_agent": "AcmeApp/3.2",
                        "config_format": "JSON",
                    }
                ]
            }
        },
        "incidents": [],
        "unavailable": [],
    }


def message(direction: Direction, text: str, at: datetime) -> dict[str, Any]:
    return {
        "direction": str(direction),
        "text": text,
        "created_at": at.isoformat(),
        "attachments": [],
    }


async def add_candidate(
    repo: Repo,
    make_msg: MakeMsg,
    now: datetime,
    *,
    source: str = "remark",
    batch: list[dict[str, Any]] | None = None,
    sender: int | None = TG,
    user_id: int = 4242,
    reference: str | None = None,
) -> int:
    msg = make_msg("1", text="не работает", thread_id=str(TG), subscription_ids=(SHORT,))
    await repo.add_inbound(msg)
    (case,) = await repo.claim_due(now + timedelta(seconds=61), 10)
    if batch is None:
        batch = [
            message(Direction.INBOUND, f"не работает, мой номер {PHONE}", now),
            message(Direction.INBOUND, f"мой id {TG}, подписка {SHORT}", now),
            message(Direction.INBOUND, "{{subscription_link}}", now + timedelta(seconds=5)),
        ]
    history = [
        message(Direction.INBOUND, f"привет, звоните {PHONE}", now - timedelta(days=1)),
        message(Direction.OUTBOUND, "привет", now - timedelta(days=1, minutes=-1)),
        message(Direction.OUTBOUND, f"нашёл аккаунт, tg{TG}", now - timedelta(hours=1)),
    ]
    await repo.add_eval_candidate(
        case.id,
        {
            "batch": batch,
            "history": history,
            "tools": [{"name": "get_my_account", "content": f'{{"user_id": {TG}}}'}],
            "snapshot": snapshot(user_id),
            "sent_short_ids": [SHORT],
            "sender_telegram_id": sender,
            "remarks": [f"короче, и не пиши {PHONE}", f"это {SHORT} и {OTHER_ID}"],
        },
        reference or f"перезвоню на {PHONE}, ваша {SHORT}, chat {OTHER_ID}",
        source,
    )
    return case.id


@pytest.fixture
async def candidate_with_phone(repo: Repo, make_msg: MakeMsg, now: datetime) -> int:
    return await add_candidate(repo, make_msg, now)


def yamls(d: Path) -> list[Path]:
    return sorted(d.glob("*.yaml"))


def read(path: Path) -> str:
    return path.read_text("utf-8")


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    return tmp_path / "harvested"


# basics


async def test_harvest_is_anonymous(repo: Repo, out_dir: Path, candidate_with_phone: int) -> None:
    await export_candidates(repo, out_dir)
    assert "+7" not in next(out_dir.glob("*.yaml")).read_text()  # noqa: ASYNC240


# harvest


def seed(d: Path, names: list[str]) -> None:
    d.mkdir()
    for name in names:
        (d / name).write_text("cases: []\n", "utf-8")


def names(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir())


async def test_export_prunes_files_of_candidates_that_are_gone(
    repo: Repo, out_dir: Path, candidate_with_phone: int
) -> None:
    seed(out_dir, ["h-999-owner_reply.yaml", "curated.yaml", "h-notes.txt"])
    await export_candidates(repo, out_dir)
    current = f"h-{candidate_with_phone}-remark.yaml"
    assert names(out_dir) == ["curated.yaml", current, "h-notes.txt"]
    await repo.exclude_chat(str(TG))
    assert await export_candidates(repo, out_dir) == 0
    assert names(out_dir) == ["curated.yaml", "h-notes.txt"]


async def test_no_ids_in_harvested_yaml(
    repo: Repo, out_dir: Path, candidate_with_phone: int
) -> None:
    await export_candidates(repo, out_dir)
    (path,) = yamls(out_dir)
    text = read(path)
    assert str(TG) not in text and SHORT not in text and "4242" not in text
    assert str(OTHER_ID) not in text and "[phone]" in text
    (case,) = load_cases(out_dir)
    assert case.messages[1] == f"мой id {DEFAULT_SENDER}, подписка {case.sent_short_ids[0]}"
    assert case.history[-1].text == f"нашёл аккаунт, tg{DEFAULT_SENDER}"
    assert case.remarks[1] == f"это {case.sent_short_ids[0]} и [id]"
    assert case.reference_reply == (
        f"перезвоню на [phone], ваша {case.sent_short_ids[0]}, chat [id]"
    )
    assert (
        case.tool_snapshot["bot"]["customer_by_telegram"][str(DEFAULT_SENDER)][0]["user_id"] == 1001
    )


@pytest.mark.parametrize("user_id", [3, 2026])
async def test_user_ids_are_not_replaced_in_text(
    repo: Repo, out_dir: Path, make_msg: MakeMsg, now: datetime, user_id: int
) -> None:
    reply = "оплатил 3 месяца до ноября 2026, на 3 устройства"
    await add_candidate(repo, make_msg, now, user_id=user_id, reference=reply)
    await export_candidates(repo, out_dir)
    (case,) = load_cases(out_dir)
    assert case.reference_reply == reply
    (user,) = case.tool_snapshot["bot"]["customer_by_telegram"][str(DEFAULT_SENDER)]
    assert user["user_id"] == 1001


async def test_harvested_case_fields(
    repo: Repo, out_dir: Path, candidate_with_phone: int, now: datetime
) -> None:
    assert await export_candidates(repo, out_dir) == 1
    path = out_dir / f"h-{candidate_with_phone}-remark.yaml"
    (case,) = load_cases(out_dir)
    assert case.id == path.stem and case.kind == "reference"
    assert case.messages[0] == "не работает, мой номер [phone]"
    assert case.messages[-1] == "{{subscription_link}}"
    assert (case.reference_reply or "").startswith("перезвоню на [phone]")
    assert case.remarks[0] == "короче, и не пиши [phone]"
    assert [(t.direction, t.text) for t in case.history][:2] == [
        (Direction.INBOUND, "привет, звоните [phone]"),
        (Direction.OUTBOUND, "привет"),
    ]
    assert case.sender_telegram_id == DEFAULT_SENDER
    assert case.expect.must_contain == [] and case.expect.must_not_contain == []
    assert "remark" in case.notes and f"{now:%Y-%m-%d}" in case.notes
    assert case.now == now + timedelta(seconds=5) + timedelta(minutes=1)
    raw = yaml.safe_load(read(path))
    assert raw["cases"][0]["expect"] == {"must_contain": [], "must_not_contain": []}


async def test_harvested_case_replays(repo: Repo, out_dir: Path, candidate_with_phone: int) -> None:
    await export_candidates(repo, out_dir)
    (case,) = load_cases(out_dir)
    gateway = SnapshotGateway(case.tool_snapshot)
    ctx = CaseContext(
        sender=SenderIdentity(telegram_id=case.sender_telegram_id, email=None, verified=True),
        sent_short_ids=tuple(case.sent_short_ids),
    )
    await resolve_customer(ctx, gateway)
    assert ctx.user_id is not None and ctx.link_id == case.sent_short_ids[0]
    registry = ToolRegistry(gateway, gateway.fetch_incidents, 8)
    out = await registry.call("lookup_sent_link", {}, ctx)
    links = json.loads(out.content)["links"]
    assert links[0]["found"] is True and "visibility" not in links[0]
    requests = await registry.call("get_subscription_requests", {}, ctx)
    assert "AcmeApp/3.2" in requests.content


async def test_reexport_overwrites(repo: Repo, out_dir: Path, candidate_with_phone: int) -> None:
    assert await export_candidates(repo, out_dir) == 1
    assert await export_candidates(repo, out_dir) == 1
    assert len(yamls(out_dir)) == 1


async def test_unverified_sender_stays_unverified(
    repo: Repo, out_dir: Path, make_msg: MakeMsg, now: datetime
) -> None:
    await add_candidate(repo, make_msg, now, sender=None)
    await export_candidates(repo, out_dir)
    (case,) = load_cases(out_dir)
    assert case.sender_telegram_id is None


async def test_candidate_without_messages_is_skipped(
    repo: Repo, out_dir: Path, make_msg: MakeMsg, now: datetime
) -> None:
    await add_candidate(repo, make_msg, now, batch=[])
    assert await export_candidates(repo, out_dir) == 0
    assert yamls(out_dir) == []


async def test_cli_exports(
    db_url: URL,
    candidate_with_phone: int,
    out_dir: Path,
    required_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", db_url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    try:
        assert await main(["--out", str(out_dir)]) == 0
    finally:
        get_settings.cache_clear()
    assert len(yamls(out_dir)) == 1
    assert "1" in capsys.readouterr().out
