import asyncio
from collections.abc import Awaitable, Callable, Collection
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any

import pytest
from anthropic.types.beta import BetaMessage

from support_agent.cards.render import CardView, draft_rev
from support_agent.channels.base import ChannelSink, OnPart, SendResult
from support_agent.db.repo import Case, Repo
from support_agent.domain import Channel, InboundMessage, OwnerReply
from support_agent.kb.loader import KnowledgeBase
from support_agent.pipeline.orchestrator import Orchestrator
from tests.agent.fakes import FakeLlm, RecordingTracer, Response, final
from tests.db import conftest as db
from tests.db.conftest import MakeMsg
from tests.tools.conftest import OWN_TG, FakeGateway, FakeIncidents

# Shared with tests/db; the Postgres container is the session one from tests/conftest.py.
db_url, repo, now, make_msg = db.db_url, db.repo, db.now, db.make_msg

THREAD = str(OWN_TG)
REF_KEY = b"card-bot-token"


def rev_of(case: Case) -> str:
    """The rev of the draft the case holds, as its send button carries it."""
    return draft_rev(list((case.draft or {}).get("messages") or []))


class FakeCards:
    def __init__(self) -> None:
        self.published: list[tuple[Case, CardView]] = []
        self.updates: list[tuple[int, CardView]] = []
        self.notifications: list[str] = []
        self.views: list[CardView] = []
        self._ids = 100
        self.fail_publish = 0
        self.fail_update = 0
        # When set, publish waits on it after signalling publish_started.
        self.publish_gate: asyncio.Event | None = None
        self.publish_started = asyncio.Event()

    @property
    def published_count(self) -> int:
        return len(self.published)

    @property
    def cases(self) -> list[Case]:
        return [case for case, _ in self.published]

    @property
    def last_view(self) -> CardView:
        return self.views[-1]

    async def publish(self, case: Case, view: CardView) -> int:
        if self.fail_publish:
            self.fail_publish -= 1
            raise RuntimeError("telegram down")
        if self.publish_gate is not None:
            self.publish_started.set()
            await self.publish_gate.wait()
        self._ids += 1
        self.published.append((case, view))
        self.views.append(view)
        return self._ids

    async def update(self, message_id: int, view: CardView) -> None:
        if self.fail_update:
            self.fail_update -= 1
            raise RuntimeError("telegram down")
        self.updates.append((message_id, view))
        self.views.append(view)

    async def notify(self, text: str) -> None:
        self.notifications.append(text)

    async def notify_strict(self, text: str) -> None:
        self.notifications.append(text)


class FakeAdapter:
    """Delivers parts in order. `fail_after` stops with an error once that many are delivered
    in all, `raise_after` raises there, and `hang_after` blocks there until cancelled."""

    channel = Channel.TELEGRAM_DM

    def __init__(self) -> None:
        self.sends = 0
        self.sent_texts: list[str] = []
        self.threads: list[str] = []
        self.fail_after: int | None = None
        self.raise_after: int | None = None
        self.hang_after: int | None = None
        self.hanging = asyncio.Event()
        self._ids = count(1)

    async def start(self, sink: ChannelSink) -> None:
        pass

    async def send(
        self,
        thread_id: str,
        messages: list[str],
        skip: Collection[int] = (),
        on_part: OnPart | None = None,
    ) -> SendResult:
        self.sends += 1
        self.threads.append(thread_id)
        sent = sum(1 for i in range(len(messages)) if i in skip)
        for index in range(len(messages)):
            if index in skip:
                continue
            if sent == self.fail_after:
                return SendResult(sent, len(messages), "FloodWait 30s")
            if sent == self.raise_after:
                raise ConnectionError("connection lost")
            if sent == self.hang_after:
                self.hanging.set()
                await asyncio.Event().wait()
            await asyncio.sleep(0)
            self.sent_texts.append(messages[index])
            sent += 1
            if on_part is not None:
                await on_part(index, f"ext-{next(self._ids)}")
        return SendResult(sent, len(messages))


class ScriptedLlm(FakeLlm):
    """FakeLlm that can pause before request `pause_at` and run a hook on every request."""

    def __init__(self, responses: list[Response]) -> None:
        super().__init__(responses)
        self.pause_at: int | None = None
        self.hook: Callable[[int], Awaitable[None]] | None = None
        self._reached = asyncio.Event()
        self._release = asyncio.Event()

    async def create(self, **kwargs: Any) -> BetaMessage:
        n = len(self.requests) + 1
        if self.hook is not None:
            await self.hook(n)
        if n == self.pause_at:
            self._reached.set()
            await self._release.wait()
        return await super().create(**kwargs)

    async def reached(self) -> None:
        await asyncio.wait_for(self._reached.wait(), 10)

    def release(self) -> None:
        self._release.set()


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


@pytest.fixture
def after_silence(now: datetime) -> datetime:
    return now + timedelta(seconds=61)


@pytest.fixture
def after_later(now: datetime) -> datetime:
    return now + timedelta(seconds=151)


@pytest.fixture
def clock(after_silence: datetime) -> Clock:
    return Clock(after_silence)


@pytest.fixture
def msg(make_msg: MakeMsg) -> InboundMessage:
    return make_msg("1", text="не работает впн", thread_id=THREAD)


@pytest.fixture
def later_msg(make_msg: MakeMsg) -> InboundMessage:
    return make_msg("2", 90, text="и на телефоне тоже не открывается", thread_id=THREAD)


@pytest.fixture
def msgs3(make_msg: MakeMsg) -> list[InboundMessage]:
    return [make_msg(str(i), i * 0.1, text=f"часть {i}", thread_id=THREAD) for i in range(1, 4)]


@pytest.fixture
def reply(now: datetime) -> OwnerReply:
    return OwnerReply(
        Channel.TELEGRAM_DM, THREAD, "перезапустите приложение", now + timedelta(seconds=100)
    )


@pytest.fixture
def llm() -> ScriptedLlm:
    return ScriptedLlm([final() for _ in range(6)])


@pytest.fixture
def cards() -> FakeCards:
    return FakeCards()


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def adapter() -> FakeAdapter:
    return FakeAdapter()


@pytest.fixture
def tracer() -> RecordingTracer:
    return RecordingTracer()


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    d = tmp_path / "kb"
    d.mkdir()
    (d / "devices.md").write_text("# Устройства\n\nслоты освобождаются в кабинете\n", "utf-8")
    kb = KnowledgeBase()
    kb.load(d)
    return kb


MakeOrch = Callable[..., Orchestrator]


@pytest.fixture
def make_orch(
    repo: Repo,
    llm: ScriptedLlm,
    gateway: FakeGateway,
    kb: KnowledgeBase,
    cards: FakeCards,
    tracer: RecordingTracer,
    clock: Clock,
    adapter: FakeAdapter,
) -> MakeOrch:
    def make(**overrides: Any) -> Orchestrator:
        deps: dict[str, Any] = {
            "repo": repo,
            "llm": llm,
            "gateway": gateway,
            "incidents": FakeIncidents(),
            "kb": kb,
            "cards": cards,
            "tracer": tracer,
            "ref_key": REF_KEY,
            "now": clock,
            "adapter": adapter,
            "subscription_base_url": "https://links.acmevpn.example/",
            "weekly": False,
        }
        return Orchestrator(**{**deps, **overrides})

    return make


@pytest.fixture
def orch(make_orch: MakeOrch) -> Orchestrator:
    return make_orch()


@pytest.fixture
async def awaiting_case(
    orch: Orchestrator,
    repo: Repo,
    msg: InboundMessage,
    after_silence: datetime,
    cards: FakeCards,
) -> Case:
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1
    case = await repo.latest_case(THREAD)
    assert case is not None
    return case
