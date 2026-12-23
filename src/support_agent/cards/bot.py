"""The card bot: posts cards to the owner's ops topic and takes their button taps and remarks.
Only the owner acts; anyone else gets a silent callback answer."""

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Protocol, TypeVar

from aiogram import Bot, Dispatcher
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import (
    CallbackQuery,
    ForceReply,
    LinkPreviewOptions,
    Message,
    ReplyParameters,
)

from support_agent.cards.render import (
    ACTIONS,
    ANSWER,
    FIX,
    KB,
    NOT_CUSTOMER,
    NOT_CUSTOMER_CONFIRM,
    SELF,
    SEND,
    STALE_CARD,
    CardView,
    escape,
    render_card,
)
from support_agent.config import Settings
from support_agent.db.repo import Case

log = logging.getLogger(__name__)
_T = TypeVar("_T")

FIX_PROMPT = (
    "ответьте на это сообщение замечанием к черновику. "
    "если в черновике неверный факт, начните замечание с «факт:»"
)
STALE_PROMPT = "не нашёл карточку для этого ответа: нажмите «Исправить» ещё раз"
SENDING = "отправляю"
DRAFTING_ANYWAY = "готовлю черновик"
CONFIRM_NOT_CUSTOMER = "нажмите ещё раз, чтобы удалить переписку и трейсы"
STALE_CONFIRM = "подтверждение устарело, нажмите «Не клиент» снова"
CONFIRM_SECONDS = 60
MAX_PROMPTS = 256
_IGNORED_EDITS = ("message is not modified", "message to edit not found")
_NO_PREVIEW = LinkPreviewOptions(disabled=True)
# A URL button to a user Telegram won't link to: privacy settings, or a user it doesn't know.
_BUTTON_REFUSALS = ("BUTTON_USER_PRIVACY_RESTRICTED", "BUTTON_USER_INVALID", "BUTTON_URL_INVALID")


class _CaseRef(Protocol):
    @property
    def id(self) -> int: ...


class CardActions(Protocol):
    async def send_case(
        self, case_id: int, rev: str, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None: ...

    async def refresh_card(self, case_id: int) -> None: ...

    async def draft_case(self, case_id: int, remark: str | None = None) -> None: ...

    async def dismiss_case(self, case_id: int) -> None: ...

    async def answer_anyway(
        self, case_id: int, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None: ...

    async def confirm_not_customer(self, case_id: int) -> str | None: ...

    async def mark_not_customer(self, case_id: int) -> str | None: ...

    async def accept_kb(
        self, case_id: int, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None: ...

    async def case_by_card_message(self, message_id: int) -> _CaseRef | None: ...


MAX_ID_DIGITS = 12
_HEX = frozenset("0123456789abcdef")


def _parse(data: str | None) -> tuple[str, int, str | None] | None:
    """`<action>:<case_id>`, and for send `send:<case_id>:<draft rev>`; an old send button
    without the rev parses with rev None."""
    parts = (data or "").split(":")
    action, raw_id = parts[0], parts[1] if len(parts) > 1 else ""
    if action not in ACTIONS or len(parts) not in ((2, 3) if action == SEND else (2,)):
        return None
    if not (raw_id.isascii() and raw_id.isdecimal() and len(raw_id) <= MAX_ID_DIGITS):
        return None
    rev = parts[2] if len(parts) == 3 else None
    if rev is not None and (len(rev) != 8 or not set(rev) <= _HEX):
        return None
    return action, int(raw_id), rev


class CardBot:
    """A CardSink on aiogram. `orchestrator` may be bound after construction, since the
    orchestrator needs the bot as its card sink."""

    def __init__(
        self,
        bot: Bot,
        settings: Settings,
        *,
        orchestrator: CardActions | None = None,
        dispatcher: Dispatcher | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._bot = bot
        self._chat_id = settings.ops_chat_id
        self._topic_id = settings.cards_topic_id
        self._owner_id = settings.owner_telegram_id
        self.orchestrator = orchestrator
        self._dispatcher = dispatcher or Dispatcher()
        self._dispatcher.callback_query.register(self.on_callback)
        self._dispatcher.message.register(self.on_message)
        # Исправить prompt message id -> case id; lost on restart, the reply then gets a hint.
        self._prompts: OrderedDict[int, int] = OrderedDict()
        # Case id -> when its card began asking to confirm Не клиент. Any other render of the
        # card drops it; lost on restart, the second tap is then refused as stale.
        self._confirms: dict[int, float] = {}
        self._expiries: set[asyncio.Task[None]] = set()
        # Chat links Telegram refused as a button: privacy settings, or a tg://user link to
        # someone the bot never saw. Cards go without them; lost on restart.
        self._refused_links: set[str] = set()

    async def run(self) -> None:
        await self._dispatcher.start_polling(
            self._bot, allowed_updates=["message", "callback_query"], handle_signals=False
        )

    async def check(self) -> None:
        """Raises unless the Bot API accepts the token."""
        await self._bot.get_me()

    async def close(self) -> None:
        for task in self._expiries:
            task.cancel()
        await self._bot.session.close()

    # CardSink

    async def publish(self, case: Case, view: CardView) -> int:
        self._confirms.pop(view.case_id, None)

        async def send(view: CardView) -> int:
            text, keyboard = render_card(view)
            message = await self._bot.send_message(
                chat_id=self._chat_id,
                message_thread_id=self._topic_id,
                text=text,
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard if keyboard.inline_keyboard else None,
                link_preview_options=_NO_PREVIEW,
            )
            return message.message_id

        return await self._with_chat_button(view, send)

    async def _with_chat_button(
        self, view: CardView, write: Callable[[CardView], Awaitable[_T]]
    ) -> _T:
        if view.chat_url in self._refused_links:
            view = replace(view, chat_url=None)
        try:
            return await write(view)
        except TelegramBadRequest as e:
            if view.chat_url is None or not any(s in e.message for s in _BUTTON_REFUSALS):
                raise
            log.warning("card of case %s: Открыть чат refused, sent without it", view.case_id)
            self._refused_links.add(view.chat_url)
            return await write(replace(view, chat_url=None))

    async def update(self, message_id: int, view: CardView) -> None:
        """Raises on failure so the orchestrator retries; an unchanged or deleted card is done."""
        self._confirms.pop(view.case_id, None)

        async def edit(view: CardView) -> None:
            text, keyboard = render_card(view)
            await self._bot.edit_message_text(
                chat_id=self._chat_id,
                message_id=message_id,
                text=text,
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
                link_preview_options=_NO_PREVIEW,
            )

        try:
            await self._with_chat_button(view, edit)
        except TelegramBadRequest as e:
            if not any(s in e.message for s in _IGNORED_EDITS):
                raise
            if "not found" in e.message:
                log.warning("card %s is gone, not updated", message_id)
        if view.confirm_not_customer:
            stamp = self._clock()
            self._confirms[view.case_id] = stamp
            task = asyncio.create_task(self._expire_confirm(view.case_id, stamp))
            self._expiries.add(task)
            task.add_done_callback(self._expiries.discard)

    async def notify(self, text: str) -> None:
        await self._post(escape(text))

    async def notify_strict(self, text: str) -> None:
        """Raises on a Telegram error, for callers that retry."""
        await self._send(escape(text))

    # handlers

    async def on_callback(self, callback: CallbackQuery) -> None:
        if callback.from_user.id != self._owner_id or self.orchestrator is None:
            await self._answer(callback)
            return
        parsed = _parse(callback.data)
        if parsed is None:
            await self._answer(callback)
            return
        action, case_id, rev = parsed
        orch = self.orchestrator
        if action == SEND:
            if rev is None:
                await self._answer(callback, STALE_CARD)
                await orch.refresh_card(case_id)
                return
            taken: str = rev
            # Acked once the send is taken; a refusal is the answer text.
            await self._acting(callback, lambda ack: orch.send_case(case_id, taken, ack), SENDING)
        elif action == FIX:
            await self._answer(callback)
            card_id = callback.message.message_id if callback.message else None
            prompt = await self._post(FIX_PROMPT, reply_to=card_id, force_reply=True)
            if prompt is not None:
                self._remember_prompt(prompt.message_id, case_id)
        elif action == SELF:
            await self._answer(callback)
            await orch.dismiss_case(case_id)
        elif action == ANSWER:
            # Acked once the draft is under way: it outlasts the callback's time limit.
            await self._acting(
                callback, lambda ack: orch.answer_anyway(case_id, ack), DRAFTING_ANYWAY
            )
        elif action == NOT_CUSTOMER:
            # The first tap only turns the button into a confirmation.
            answer = None
            try:
                answer = await orch.confirm_not_customer(case_id) or CONFIRM_NOT_CUSTOMER
            finally:
                await self._answer(callback, answer)
        elif action == NOT_CUSTOMER_CONFIRM:
            stamp = self._confirms.pop(case_id, None)
            if stamp is None or self._clock() - stamp > CONFIRM_SECONDS:
                await self._answer(callback, STALE_CONFIRM)
                await orch.refresh_card(case_id)
                return
            # Answered after the action: a refusal is the answer text.
            refusal = None
            try:
                refusal = await orch.mark_not_customer(case_id)
            finally:
                await self._answer(callback, refusal)
            if refusal is not None:
                await orch.refresh_card(case_id)
        elif action == KB:
            # Acked before the commit and push, which can outlast the callback's time limit;
            # a refusal is the answer text.
            await self._acting(callback, lambda ack: orch.accept_kb(case_id, ack))

    async def on_message(self, message: Message) -> None:
        """A remark is the owner's reply, in the cards topic, to a card or its prompt."""
        if message.from_user is None or message.from_user.id != self._owner_id:
            return
        if message.chat.id != self._chat_id or message.message_thread_id != self._topic_id:
            return
        target = message.reply_to_message
        if target is None or not message.text or self.orchestrator is None:
            return
        case_id = self._prompts.get(target.message_id)
        if case_id is None:
            case = await self.orchestrator.case_by_card_message(target.message_id)
            case_id = None if case is None else case.id
        if case_id is None:
            if target.text == FIX_PROMPT:
                await self._post(STALE_PROMPT, reply_to=message.message_id)
            return
        await self.orchestrator.draft_case(case_id, remark=message.text)

    # helpers

    async def _acting(
        self,
        callback: CallbackQuery,
        act: Callable[[Callable[[], Awaitable[None]]], Awaitable[str | None]],
        ack_text: str | None = None,
    ) -> None:
        """Runs an action that acks the callback itself once it is under way; otherwise the
        answer is its refusal, or empty."""
        answered = False

        async def ack() -> None:
            nonlocal answered
            answered = True
            await self._answer(callback, ack_text)

        refusal = None
        try:
            refusal = await act(ack)
        finally:
            if not answered:
                await self._answer(callback, refusal)

    async def _expire_confirm(self, case_id: int, stamp: float) -> None:
        """Turns the confirmation back into «Не клиент» unless the card changed meanwhile."""
        await self._sleep(CONFIRM_SECONDS)
        if self._confirms.get(case_id) != stamp or self.orchestrator is None:
            return
        del self._confirms[case_id]
        try:
            await self.orchestrator.refresh_card(case_id)
        except Exception:
            log.exception("reverting the Не клиент confirmation of case %s failed", case_id)

    def _remember_prompt(self, message_id: int, case_id: int) -> None:
        self._prompts[message_id] = case_id
        while len(self._prompts) > MAX_PROMPTS:
            self._prompts.popitem(last=False)

    async def _answer(self, callback: CallbackQuery, text: str | None = None) -> None:
        try:
            await callback.answer(text)
        except TelegramAPIError:
            log.exception("answering a callback failed")

    async def _send(
        self, text: str, *, reply_to: int | None = None, force_reply: bool = False
    ) -> Message:
        return await self._bot.send_message(
            chat_id=self._chat_id,
            message_thread_id=self._topic_id,
            text=text,
            parse_mode=ParseMode.HTML,
            reply_parameters=(
                None
                if reply_to is None
                else ReplyParameters(message_id=reply_to, allow_sending_without_reply=True)
            ),
            reply_markup=ForceReply(input_field_placeholder="замечание") if force_reply else None,
            link_preview_options=_NO_PREVIEW,
        )

    async def _post(
        self, text: str, *, reply_to: int | None = None, force_reply: bool = False
    ) -> Message | None:
        """Logs and returns None on failure: these posts are not retried."""
        try:
            return await self._send(text, reply_to=reply_to, force_reply=force_reply)
        except TelegramAPIError:
            log.exception("notify to the cards topic failed")
            return None
