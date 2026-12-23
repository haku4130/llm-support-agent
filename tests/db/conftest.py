import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta

import asyncpg
import pytest
from sqlalchemy import update
from sqlalchemy.engine import URL

from support_agent.channels.base import SendResult
from support_agent.db.models import cases
from support_agent.db.repo import Case, Repo
from support_agent.db.session import make_engine, make_sessionmaker, upgrade_head
from support_agent.domain import Attachment, Channel, InboundMessage, SenderIdentity

SILENCE = timedelta(seconds=60)
FOLLOWUP = timedelta(seconds=10800)
STALE_CARD = timedelta(seconds=600)
THREAD = "1001"


@pytest.fixture
async def db_url(server: URL) -> AsyncIterator[URL]:
    name = f"t_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(
        host=server.host,
        port=server.port,
        user=server.username,
        password=server.password,
        database="postgres",
    )
    await admin.execute(f'create database "{name}"')
    try:
        url = server.set(database=name)
        engine = make_engine(url)
        await upgrade_head(engine)
        await engine.dispose()
        yield url
    finally:
        await admin.execute(f'drop database "{name}" with (force)')
        await admin.close()


async def _repo(url: URL) -> AsyncIterator[Repo]:
    engine = make_engine(url)
    try:
        yield Repo(
            make_sessionmaker(engine), silence=SILENCE, followup=FOLLOWUP, stale_card=STALE_CARD
        )
    finally:
        await engine.dispose()


@pytest.fixture
async def repo(db_url: URL) -> AsyncIterator[Repo]:
    async for r in _repo(db_url):
        yield r


@pytest.fixture
async def repo2(db_url: URL) -> AsyncIterator[Repo]:
    """Separate engine, so its calls run on their own connections."""
    async for r in _repo(db_url):
        yield r


@pytest.fixture
def now() -> datetime:
    return datetime.now(UTC)


MakeMsg = Callable[..., InboundMessage]


@pytest.fixture
def make_msg(now: datetime) -> MakeMsg:
    def make(
        external_id: str,
        seconds: float = 0,
        *,
        text: str = "не работает",
        thread_id: str = THREAD,
        attachments: tuple[Attachment, ...] = (),
        subscription_ids: tuple[str, ...] = (),
    ) -> InboundMessage:
        return InboundMessage(
            channel=Channel.TELEGRAM_DM,
            thread_id=thread_id,
            external_id=external_id,
            sender=SenderIdentity(telegram_id=int(thread_id), email=None, verified=True),
            text=text,
            attachments=attachments,
            received_at=now + timedelta(seconds=seconds),
            subscription_ids=subscription_ids,
        )

    return make


@pytest.fixture
def msg(make_msg: MakeMsg) -> InboundMessage:
    return make_msg("1")


@pytest.fixture
def later_msg(make_msg: MakeMsg) -> InboundMessage:
    return make_msg("2", 10)


async def age_case(repo: Repo, case_id: int, by: timedelta) -> None:
    """Staleness is measured on the database clock, which a test cannot move."""
    async with repo._tx() as s:
        await s.execute(
            update(cases).where(cases.c.id == case_id).values(updated_at=cases.c.updated_at - by)
        )


DRAFT = {"messages": ["Привет", "Попробуйте переподключиться"]}


@pytest.fixture
async def drafting_case(repo: Repo, msg: InboundMessage, now: datetime) -> Case:
    await repo.add_inbound(msg)
    (case,) = await repo.claim_due(now + timedelta(seconds=71), 10)
    return case


@pytest.fixture
async def awaiting_case(repo: Repo, drafting_case: Case) -> Case:
    return await repo.set_draft(drafting_case.id, DRAFT, [], {"tools": []}, 555)


@pytest.fixture
def sent_at(now: datetime) -> datetime:
    return now + timedelta(seconds=120)


@pytest.fixture
async def sent_case(repo: Repo, awaiting_case: Case, sent_at: datetime) -> Case:
    assert await repo.begin_send(awaiting_case.id) is not None
    return await repo.finish_send(awaiting_case.id, SendResult(sent=2, total=2), sent_at)
