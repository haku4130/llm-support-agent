"""Telegram DMs of the support account through a Telethon userbot.

Only private chats with people are read; excluded chats are dropped before anything in
them is looked at. Nothing is ever marked read. The session must stay on the server's
own IP: no proxy or VPN in front of it."""

import asyncio
import logging
import re
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import Any, Protocol

from telethon import TelegramClient, errors, events
from telethon.tl import types

from support_agent.channels.base import ChannelAdapter, ChannelSink, OnPart, SendResult
from support_agent.domain import (
    MAX_IMAGE_BYTES,
    Attachment,
    Channel,
    InboundMessage,
    OwnerReply,
    SenderIdentity,
)
from support_agent.pii import extract_subscription_ids, mask_text
from support_agent.pipeline.noise import STICKER

log = logging.getLogger(__name__)

PAUSE_SECONDS = 1.0
OWN_IDS_KEPT = 200
# Telegram's service notifications: login codes and security alerts.
SERVICE_NOTIFICATIONS_ID = 777000

VOICE = "[голосовое сообщение, не расшифровано]"
VIDEO = "[видео]"
IMAGE = "[изображение]"
IMAGE_TOO_BIG = f"[изображение больше {MAX_IMAGE_BYTES // 2**20} МБ, не загружено]"
IMAGE_FAILED = "[изображение не загружено]"
BLOCKED = "пользователь заблокировал аккаунт"
NO_ACCESS = "нет доступа к собеседнику, ответьте вручную"
# Waits between the attempts to store an update while the service DB is down: three in ~30 s.
RETRY_DELAYS = (10.0, 20.0)
LOST_MESSAGE = "сообщение клиента не сохранено (БД недоступна), проверьте чат {ref}"
LOST_REPLY = "ответ владельца не сохранён (БД недоступна), проверьте чат {ref}"
_EXT = re.compile(r"[a-z0-9]{1,8}")
# A looked-up username is kept this long, a failed lookup's fallback much shorter.
USERNAME_TTL = 3600.0
LOOKUP_FAILED_TTL = 300.0
LOOKUP_TIMEOUT = 3.0


def session_file(path: Path) -> Path:
    """The file Telethon uses for a session path: it appends .session when it is missing."""
    return path if path.name.endswith(".session") else path.with_name(f"{path.name}.session")


class ExcludedChats(Protocol):
    async def excluded_thread_ids(self) -> frozenset[str]: ...


class _RecentIds:
    """The last OWN_IDS_KEPT ids sent to one thread. Telethon doesn't dispatch updates
    caused by our own requests, so most ids are never claimed and must age out."""

    def __init__(self) -> None:
        self._order: deque[int] = deque()
        self._ids: set[int] = set()

    def add(self, msg_id: int) -> None:
        if len(self._order) >= OWN_IDS_KEPT:
            self._ids.discard(self._order.popleft())
        self._order.append(msg_id)
        self._ids.add(msg_id)

    def claim(self, msg_id: int) -> bool:
        if msg_id not in self._ids:
            return False
        self._ids.discard(msg_id)
        return True

    def __len__(self) -> int:
        return len(self._ids)


class TelegramDmAdapter(ChannelAdapter):
    channel = Channel.TELEGRAM_DM

    def __init__(
        self,
        client: TelegramClient,
        repo: ExcludedChats,
        excluded: frozenset[int],
        *,
        pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
        alert: Callable[[str], Awaitable[None]] | None = None,
        ref: Callable[[str], str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`alert` tells the owner of an update that could not be stored; `ref` names its
        chat there without the id."""
        self._client = client
        self._clock = clock
        # Thread id -> (username or None, until when it holds); memory only.
        self._usernames: dict[str, tuple[str | None, float]] = {}
        self._repo = repo
        self._excluded = excluded
        self._pause = pause
        self._alert = alert
        self._ref = ref
        self._sink: ChannelSink | None = None
        self._me: int | None = None
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._own: defaultdict[str, _RecentIds] = defaultdict(_RecentIds)
        # Set while connected and authorised.
        self.ready = asyncio.Event()

    async def start(self, sink: ChannelSink) -> None:
        """Returns when the client disconnects. Handlers go in before any await, so
        caught-up updates are not dispatched to nobody. On failure the handlers are removed
        and the client disconnected before the error propagates."""
        self._sink = sink
        self._remove_handlers()
        self._client.add_event_handler(self._on_incoming, events.NewMessage(incoming=True))
        self._client.add_event_handler(self._on_outgoing, events.NewMessage(outgoing=True))
        try:
            if not self._client.is_connected():
                await self._client.connect()
            await self._me_id()
            self.ready.set()
            await self._client.run_until_disconnected()
        except BaseException:
            self.ready.clear()
            self._remove_handlers()
            try:
                await self._client.disconnect()
            except Exception:
                log.warning("disconnecting after a failed start failed", exc_info=True)
            raise
        self.ready.clear()
        self._remove_handlers()

    async def send(
        self,
        thread_id: str,
        messages: list[str],
        skip: Collection[int] = (),
        on_part: OnPart | None = None,
    ) -> SendResult:
        pending = [i for i in range(len(messages)) if i not in skip]
        sent = len(messages) - len(pending)
        async with self._locks[thread_id]:
            for n, i in enumerate(pending):
                if n:
                    await self._pause(PAUSE_SECONDS)
                try:
                    # parse_mode=None: the text goes out exactly as the owner approved it.
                    msg = await self._client.send_message(
                        int(thread_id), messages[i], link_preview=False, parse_mode=None
                    )
                except errors.FloodWaitError as e:
                    return SendResult(sent, len(messages), f"FloodWait {e.seconds}s")
                except errors.UserIsBlockedError:
                    return SendResult(sent, len(messages), BLOCKED)
                except ValueError:
                    # No access hash for this user in the session: never look in dialogs.
                    return SendResult(sent, len(messages), NO_ACCESS)
                except (errors.RPCError, OSError) as e:
                    return SendResult(sent, len(messages), type(e).__name__)
                self._own[thread_id].add(msg.id)
                sent += 1
                if on_part is not None:
                    await on_part(i, str(msg.id))
        return SendResult(sent, len(messages))

    async def chat_link(self, thread_id: str) -> str:
        """Opens the chat: t.me by username, else tg://user, which opens only for an account
        that has seen the user, as the support account has. The username is looked up through
        the session, never through dialogs, and kept in memory only."""
        now = self._clock()
        cached = self._usernames.get(thread_id)
        if cached is not None and cached[1] > now:
            username = cached[0]
        else:
            try:
                username = await self._username(int(thread_id))
                self._usernames[thread_id] = (username, now + USERNAME_TTL)
            except Exception as e:
                # The type only: Telethon puts the user id in some messages (KeyError).
                log.warning("looking up a chat link failed: %s", type(e).__name__)
                username = None
                self._usernames[thread_id] = (None, now + LOOKUP_FAILED_TTL)
        return f"https://t.me/{username}" if username else f"tg://user?id={int(thread_id)}"

    async def _username(self, user_id: int) -> str | None:
        """Raises ValueError for a user the session has no access hash for."""
        user = await asyncio.wait_for(
            self._client.get_entity(types.PeerUser(user_id)), LOOKUP_TIMEOUT
        )
        if not isinstance(user, types.User):
            return None
        if user.username:
            return str(user.username)
        active = [u.username for u in user.usernames or () if u.active]
        return active[0] if active else None

    async def to_inbound(self, event: Any) -> InboundMessage | None:
        message = event.message
        thread_id = await self._thread(message)
        if thread_id is None:
            return None
        raw, attachments = await self._content(message, download=True)
        return InboundMessage(
            channel=self.channel,
            thread_id=thread_id,
            external_id=str(message.id),
            sender=SenderIdentity(telegram_id=message.sender_id, email=None, verified=True),
            text=mask_text(raw),
            attachments=attachments,
            received_at=message.date,
            subscription_ids=extract_subscription_ids(raw),
        )

    async def on_outgoing(self, event: Any) -> None:
        """A message sent from this account: ours if `send` recorded its id, otherwise the
        owner's own reply. The lock covers an update that comes before send_message returns."""
        message = event.message
        if not message.is_private or message.chat_id is None:
            return
        async with self._locks[str(message.chat_id)]:
            own = self._own.get(str(message.chat_id))
            if own is not None and own.claim(message.id):
                return

        async def store() -> None:
            thread_id = await self._thread(message)
            if thread_id is None or self._sink is None:
                return
            raw, _ = await self._content(message, download=False)
            await self._sink.on_owner_reply(
                OwnerReply(self.channel, thread_id, raw, message.date, external_id=str(message.id))
            )

        await self._with_retries(message, store, LOST_REPLY)

    async def _on_incoming(self, event: Any) -> None:
        converted: list[InboundMessage | None] = []

        async def store() -> None:
            # Converted once: a retry doesn't download the images again.
            if not converted:
                converted.append(await self.to_inbound(event))
            msg = converted[0]
            if msg is not None and self._sink is not None:
                await self._sink.on_message(msg)

        try:
            await self._with_retries(event.message, store, LOST_MESSAGE)
        except Exception:
            log.exception("incoming Telegram message failed")

    async def _with_retries(
        self, message: Any, store: Callable[[], Awaitable[None]], lost: str
    ) -> None:
        """Runs `store`, again after each of RETRY_DELAYS while it fails: the exclusion check
        and the sink need the service DB. When every attempt fails, the owner is told which
        chat to check and the last error propagates."""
        for delay in (*RETRY_DELAYS, None):
            try:
                await store()
                return
            except Exception:
                if delay is None:
                    await self._tell_lost(message, lost)
                    raise
                log.warning("storing a Telegram update failed, retrying in %s s", delay)
            await self._pause(delay)

    async def _tell_lost(self, message: Any, lost: str) -> None:
        chat_id = getattr(message, "chat_id", None)
        private = getattr(message, "is_private", False)
        if self._alert is None or self._ref is None or not private or chat_id is None:
            return
        if chat_id in self._excluded or chat_id == SERVICE_NOTIFICATIONS_ID:
            return
        try:
            await self._alert(lost.format(ref=self._ref(str(chat_id))))
        except Exception:
            log.exception("telling the owner of a lost update failed")

    async def _on_outgoing(self, event: Any) -> None:
        try:
            await self.on_outgoing(event)
        except Exception:
            log.exception("outgoing Telegram message failed")

    def _remove_handlers(self) -> None:
        self._client.remove_event_handler(self._on_incoming)
        self._client.remove_event_handler(self._on_outgoing)

    async def _me_id(self) -> int:
        if self._me is None:
            me = await self._client.get_me()
            if me is None:
                raise RuntimeError("the Telethon session is not authorised")
            self._me = int(me.id)
        return self._me

    async def _thread(self, message: Any) -> str | None:
        """The thread of a private chat with a person that is not excluded, else None.
        Peer and exclusion checks come before the chat entity or the content is read."""
        chat_id = message.chat_id
        if not message.is_private or chat_id is None:
            return None
        if chat_id in (await self._me_id(), SERVICE_NOTIFICATIONS_ID):
            return None
        if chat_id in self._excluded or str(chat_id) in await self._repo.excluded_thread_ids():
            return None
        chat = message.chat
        if chat is None:
            chat = await self._refetch_chat(message)
            if chat is None:
                # Losing a customer's message is worse than a rare bot DM.
                log.warning("no entity for a private chat, taken as a person")
                return str(chat_id)
        if not isinstance(chat, types.User) or chat.bot:
            return None
        return str(chat_id)

    async def _refetch_chat(self, message: Any) -> Any:
        """Short updates (updateShortMessage, the usual form of a private text message) carry
        no entities, not even for a stranger's first message. The one message is fetched again
        by id: its result brings the user, and Telethon stores the access hash in the session,
        so a reply can be sent later. Never message.get_chat(), whose cache-miss path reads the
        latest messages of up to 100 dialogs, excluded ones included."""
        try:
            fresh = await self._client.get_messages(None, ids=message.id)
        except (errors.RPCError, OSError, ValueError):
            log.warning("refetching message %s failed", message.id, exc_info=True)
            return None
        if fresh is None or fresh.chat_id != message.chat_id:
            return None
        chat = fresh.chat
        return chat if isinstance(chat, types.User) else None

    async def _content(self, message: Any, *, download: bool) -> tuple[str, tuple[Attachment, ...]]:
        text: str = message.raw_text or ""
        note, attachments = await self._media(message, download)
        if note:
            text = f"{text}\n{note}" if text else note
        return text, attachments

    async def _media(
        self, message: Any, download: bool
    ) -> tuple[str | None, tuple[Attachment, ...]]:
        # A link preview's photo or document is not something the person sent.
        if message.media is None or isinstance(message.media, types.MessageMediaWebPage):
            return None, ()
        if message.sticker:
            return STICKER, ()
        if message.voice or message.audio:
            return VOICE, ()
        if message.video or message.video_note:
            return VIDEO, ()
        file = message.file
        if file is None:
            return None, ()
        mime: str = file.mime_type or ""
        if message.photo or mime.startswith("image/"):
            if not download:
                return IMAGE, ()
            return await self._image(message, mime or "image/jpeg", file.size)
        ext = (file.ext or "").lstrip(".").lower()
        return f"[файл: {ext if _EXT.fullmatch(ext) else 'bin'}]", ()

    async def _image(
        self, message: Any, mime: str, size: int | None
    ) -> tuple[str | None, tuple[Attachment, ...]]:
        if size is not None and size > MAX_IMAGE_BYTES:
            return IMAGE_TOO_BIG, ()
        try:
            data = await self._client.download_media(message, file=bytes)
        except (errors.RPCError, OSError):
            log.warning("downloading image %s failed", message.id, exc_info=True)
            return IMAGE_FAILED, ()
        if not isinstance(data, bytes):
            return IMAGE_FAILED, ()
        if len(data) > MAX_IMAGE_BYTES:
            return IMAGE_TOO_BIG, ()
        return None, (Attachment(mime, data),)
