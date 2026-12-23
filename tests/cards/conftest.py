import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from itertools import count
from typing import Any

import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramAPIError
from aiogram.methods import EditMessageText, SendMessage, TelegramMethod
from aiogram.types import CallbackQuery, Chat, InlineKeyboardMarkup, Message, User

from support_agent.agent.schema import KbSuggestion
from support_agent.cards.bot import CardBot
from support_agent.cards.render import CardView
from support_agent.checks.post_check import Finding, Severity
from support_agent.config import Settings
from support_agent.domain import CaseStatus, Channel

OPS = -1001234567890
TOPIC = 77
OWNER = 5001
STRANGER = 6002
CARD_ID = 900
CASE_ID = 12
REV = "abcd1234"


class FakeSession(BaseSession):
    """Answers Bot API calls in memory; `fail` raises the given error once per entry."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[TelegramMethod[Any]] = []
        self.fail: list[type[TelegramAPIError] | tuple[type[TelegramAPIError], str]] = []
        self._ids = count(1000)

    async def close(self) -> None:
        pass

    async def make_request(
        self,
        bot: Bot,
        method: TelegramMethod[Any],
        timeout: int | None = None,  # noqa: ASYNC109
    ) -> Any:
        self.requests.append(method)
        if self.fail:
            spec = self.fail.pop(0)
            error, text = spec if isinstance(spec, tuple) else (spec, "telegram down")
            raise error(method=method, message=text)
        if isinstance(method, SendMessage):
            return Message(
                message_id=next(self._ids),
                date=datetime.now(UTC),
                chat=Chat(id=int(method.chat_id), type="supergroup"),
                message_thread_id=method.message_thread_id,
                text=method.text,
            )
        return True

    async def stream_content(self, *args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        yield b""

    def of(self, kind: type[TelegramMethod[Any]]) -> list[Any]:
        return [r for r in self.requests if isinstance(r, kind)]

    @property
    def sent(self) -> list[SendMessage]:
        return self.of(SendMessage)

    @property
    def edits(self) -> list[EditMessageText]:
        return self.of(EditMessageText)


class FakeCase:
    def __init__(self, case_id: int) -> None:
        self.id = case_id


class FakeOrch:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.cards: dict[int, int] = {CARD_ID: CASE_ID}
        self.not_customer_refusal: str | None = None
        self.confirm_refusal: str | None = None
        # The card the first Не клиент tap renders, through `bot`, as the orchestrator does.
        self.bot: CardBot | None = None
        self.confirm_view: CardView | None = None
        self.kb_refusal: str | None = None
        self.send_refusal: str | None = None
        self.answer_note: str | None = None

    async def send_case(
        self, case_id: int, rev: str, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None:
        self.calls.append(("send_case", case_id, rev))
        if self.send_refusal is None and ack is not None:
            await ack()
        return self.send_refusal

    async def refresh_card(self, case_id: int) -> None:
        self.calls.append(("refresh_card", case_id))

    async def draft_case(self, case_id: int, remark: str | None = None) -> None:
        self.calls.append(("draft_case", case_id, remark))

    async def dismiss_case(self, case_id: int) -> None:
        self.calls.append(("dismiss_case", case_id))

    async def confirm_not_customer(self, case_id: int) -> str | None:
        self.calls.append(("confirm_not_customer", case_id))
        if self.confirm_refusal is None and self.bot and self.confirm_view:
            await self.bot.update(CARD_ID, self.confirm_view)
        return self.confirm_refusal

    async def answer_anyway(
        self, case_id: int, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None:
        self.calls.append(("answer_anyway", case_id))
        if self.answer_note is None and ack is not None:
            await ack()
        return self.answer_note

    async def mark_not_customer(self, case_id: int) -> str | None:
        self.calls.append(("mark_not_customer", case_id))
        return self.not_customer_refusal

    async def accept_kb(
        self, case_id: int, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None:
        self.calls.append(("accept_kb", case_id))
        if self.kb_refusal is None and ack is not None:
            await ack()
        return self.kb_refusal

    async def case_by_card_message(self, message_id: int) -> FakeCase | None:
        case_id = self.cards.get(message_id)
        return None if case_id is None else FakeCase(case_id)


@pytest.fixture
def view() -> CardView:
    return CardView(
        ref="a1b2c3",
        channel=Channel.TELEGRAM_DM,
        investigation=["аккаунт найден", "подписка активна до 30.11"],
        messages=["Здравствуйте! Переподключитесь, пожалуйста"],
        findings=[],
        needs_owner_action=None,
        suspected_injection=False,
        unavailable=set(),
        failure=None,
        status_line=None,
        can_send=True,
        is_new_chat=False,
        kb_suggestion=None,
        case_id=CASE_ID,
        status=CaseStatus.AWAITING_OWNER,
    )


@pytest.fixture
def blocked_view(view: CardView) -> CardView:
    view.findings = [
        Finding("link_not_allowed", Severity.BLOCK, "Ссылка не из списка: evil.example"),
        Finding("foreign_subscription", Severity.WARN, "В деле чужая подписка"),
    ]
    view.unavailable = {"panel", "bot"}
    view.can_send = False
    return view


@pytest.fixture
def kb_view(view: CardView) -> CardView:
    view.kb_suggestion = KbSuggestion(file="devices.md", text="слоты освобождаются в кабинете")
    return view


def buttons(rendered: tuple[str, InlineKeyboardMarkup]) -> list[str]:
    return [b.text for row in rendered[1].inline_keyboard for b in row]


def callback_data(rendered: tuple[str, InlineKeyboardMarkup]) -> list[str]:
    return [b.callback_data or "" for row in rendered[1].inline_keyboard for b in row]


@pytest.fixture
def settings(required_env: None, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("OPS_CHAT_ID", str(OPS))
    monkeypatch.setenv("CARDS_TOPIC_ID", str(TOPIC))
    monkeypatch.setenv("OWNER_TELEGRAM_ID", str(OWNER))
    return Settings(_env_file=None)


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture
def tg(session: FakeSession) -> Bot:
    return Bot("42:TEST", session=session)


@pytest.fixture
def orch() -> FakeOrch:
    return FakeOrch()


@pytest.fixture
def dispatcher() -> Dispatcher:
    return Dispatcher()


class FakeTime:
    """The bot's monotonic clock and sleep: a sleep waits until `wake`."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []
        self._wake = asyncio.Event()

    def clock(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        await self._wake.wait()

    async def wake(self, after: float) -> None:
        self.t += after
        self._wake.set()
        for _ in range(10):
            await asyncio.sleep(0)


@pytest.fixture
def time() -> FakeTime:
    return FakeTime()


@pytest.fixture
async def bot(
    tg: Bot,
    settings: Settings,
    orch: FakeOrch,
    dispatcher: Dispatcher,
    view: CardView,
    time: FakeTime,
) -> AsyncIterator[CardBot]:
    bot = CardBot(
        tg, settings, orchestrator=orch, dispatcher=dispatcher, clock=time.clock, sleep=time.sleep
    )
    orch.bot = bot
    orch.confirm_view = replace(view, is_new_chat=True, confirm_not_customer=True)
    yield bot
    await bot.close()


def user(user_id: int) -> User:
    return User(id=user_id, is_bot=False, first_name="u")


def card_message(tg: Bot, message_id: int = CARD_ID, text: str = "карточка") -> Message:
    return Message(
        message_id=message_id,
        date=datetime.now(UTC),
        chat=Chat(id=OPS, type="supergroup"),
        message_thread_id=TOPIC,
        from_user=User(id=42, is_bot=True, first_name="cards"),
        text=text,
    ).as_(tg)


def make_callback(tg: Bot, user_id: int, data: str) -> CallbackQuery:
    return CallbackQuery(
        id="cb1",
        from_user=user(user_id),
        chat_instance="ci",
        data=data,
        message=card_message(tg),
    ).as_(tg)


def make_message(
    tg: Bot,
    user_id: int,
    text: str,
    reply_to: Message | None = None,
    *,
    chat_id: int = OPS,
    thread_id: int | None = TOPIC,
) -> Message:
    return Message(
        message_id=5000,
        date=datetime.now(UTC),
        chat=Chat(id=chat_id, type="supergroup"),
        message_thread_id=thread_id,
        from_user=user(user_id),
        text=text,
        reply_to_message=reply_to,
    ).as_(tg)


@pytest.fixture
def stranger_callback(tg: Bot) -> CallbackQuery:
    return make_callback(tg, STRANGER, f"send:{CASE_ID}")
