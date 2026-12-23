import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine
from datetime import UTC, datetime
from itertools import count
from typing import Any
from unittest.mock import ANY

import pytest
from telethon import errors, events
from telethon.tl import types
from telethon.tl.custom import Message

from support_agent.channels.base import SendResult
from support_agent.channels.telegram_dm import NO_ACCESS, OWN_IDS_KEPT, TelegramDmAdapter
from support_agent.domain import Channel, InboundMessage, OwnerReply, SenderIdentity

ME = 1000
NOW = datetime(2026, 11, 8, 12, 0, tzinfo=UTC)
PERSON = types.User(
    id=111,
    access_hash=11,
    first_name="Иван",
    last_name="Петров",
    username="example_user",
    phone="79991234567",
)
BOT = types.User(id=222, access_hash=22, first_name="Бот", username="some_bot", bot=True)
SETTINGS_EXCLUDED = types.User(id=333, access_hash=33, first_name="Мама")
REPO_EXCLUDED = types.User(id=444, access_hash=44, first_name="Друг")
SERVICE = types.User(id=777000, access_hash=77, first_name="Telegram")
SELF = types.User(
    id=ME, access_hash=1, first_name="Support", username="acme_support_demo", is_self=True
)
GROUP = types.Chat(
    id=5, title="группа", photo=types.ChatPhotoEmpty(), participants_count=3, date=NOW, version=1
)
CHANNEL = types.Channel(
    id=6, title="канал", photo=types.ChatPhotoEmpty(), date=NOW, broadcast=True, access_hash=66
)
ENTITIES = {u.id: u for u in (PERSON, BOT, SETTINGS_EXCLUDED, REPO_EXCLUDED, SERVICE, SELF)}
ENTITIES |= {-GROUP.id: GROUP, -1000000000000 - CHANNEL.id: CHANNEL}
_file_ids = count(1)


class FakeClient:
    """Records what the adapter asks of Telegram; nothing touches the network."""

    def __init__(self) -> None:
        self._self_id = ME
        self._mb_entity_cache: dict[int, Any] = {}
        self.handlers: list[tuple[Callable[[Any], Coroutine[Any, Any, None]], Any]] = []
        self.sent: list[tuple[int, str, dict[str, Any]]] = []
        self.downloads: list[int] = []
        self.read_acks = 0
        self.fail_on: int | None = None
        self.error: Exception = errors.FloodWaitError(request=None, capture=30)
        self.echo_outgoing = False
        self.echoes: list[asyncio.Task[None]] = []
        self.last_sent_event: Any = None
        self.download_error: Exception | None = None
        self.connected = True
        self.connects = 0
        self.connect_error: Exception | None = None
        self.disconnects = 0
        self.me: Any = SELF
        self.running = asyncio.Event()
        self._disconnected = asyncio.Event()
        # Users whose access hash the session holds; send_message to anyone else raises.
        self.known: set[int] = set(ENTITIES) | {1}
        # What messages.getMessages returns, by message id.
        self.server: dict[int, Any] = {}
        self.refetch_error: Exception | None = None
        self.refetches: list[Any] = []
        self.dialog_fetches = 0
        self.entity_lookups: list[int] = []
        self.entity_error: Exception | None = None
        self._ids = count(500)

    def add_event_handler(self, callback: Any, event: Any) -> None:
        self.handlers.append((callback, event))

    def remove_event_handler(self, callback: Any, event: Any = None) -> int:
        before = len(self.handlers)
        self.handlers = [(cb, ev) for cb, ev in self.handlers if cb != callback]
        return before - len(self.handlers)

    def handler(self, *, outgoing: bool) -> Callable[[Any], Coroutine[Any, Any, None]]:
        return next(cb for cb, ev in self.handlers if ev.outgoing is outgoing)

    def is_connected(self) -> bool:
        return self.connected

    async def connect(self) -> None:
        self.connects += 1
        if self.connect_error is not None:
            raise self.connect_error
        self.connected = True

    async def disconnect(self) -> None:
        self.disconnects += 1
        self.connected = False
        self._disconnected.set()

    async def get_me(self) -> Any:
        return self.me

    async def run_until_disconnected(self) -> None:
        self.running.set()
        await self._disconnected.wait()

    async def get_messages(self, entity: Any, *, ids: Any) -> Any:
        assert entity is None
        self.refetches.append(ids)
        if self.refetch_error is not None:
            raise self.refetch_error
        msg = self.server.get(ids)
        if msg is not None and msg.chat is not None:
            self.known.add(msg.chat.id)  # Telethon stores the result's users in the session
        return msg

    async def get_entity(self, entity: Any) -> Any:
        assert isinstance(entity, types.PeerUser)
        self.entity_lookups.append(entity.user_id)
        if self.entity_error is not None:
            raise self.entity_error
        if entity.user_id not in self.known:
            raise ValueError(f"Could not find the input entity for {entity}")
        return ENTITIES[entity.user_id]

    def iter_dialogs(self, *args: Any, **kwargs: Any) -> Any:
        self.dialog_fetches += 1
        raise AssertionError("dialogs must never be fetched")

    async def send_message(self, entity: int, message: str, **kwargs: Any) -> Any:
        if entity not in self.known:
            raise ValueError(f"Could not find the input entity for PeerUser(user_id={entity})")
        self.sent.append((entity, message, kwargs))
        if self.fail_on == len(self.sent):
            raise self.error
        msg = make_message(types.PeerUser(entity), message, out=True, msg_id=next(self._ids))
        self.last_sent_event = events.NewMessage.Event(msg)
        if self.echo_outgoing:
            # Telethon 1.45 doesn't dispatch updates of its own requests; the lock covers
            # a path that does, with the update coming before send_message returns.
            echo = self.handler(outgoing=True)(self.last_sent_event)
            self.echoes.append(asyncio.create_task(echo))
            for _ in range(5):
                await asyncio.sleep(0)
        return msg

    async def download_media(self, message: Any, file: Any = None) -> bytes:
        assert file is bytes
        self.downloads.append(message.id)
        if self.download_error is not None:
            raise self.download_error
        return b"image-bytes"

    async def send_read_acknowledge(self, *args: Any, **kwargs: Any) -> None:
        self.read_acks += 1


class FakeRepo:
    async def excluded_thread_ids(self) -> frozenset[str]:
        return frozenset({str(REPO_EXCLUDED.id)})


class FakeSink:
    """`fail` makes every call raise; `failures` only that many calls."""

    def __init__(self) -> None:
        self.messages: list[InboundMessage] = []
        self.owner_replies: list[OwnerReply] = []
        self.fail = False
        self.failures = 0
        self.calls = 0

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise ConnectionRefusedError("database is down")
        if self.fail:
            raise RuntimeError("sink is down")

    async def on_message(self, msg: InboundMessage) -> None:
        self._maybe_fail()
        self.messages.append(msg)

    async def on_owner_reply(self, reply: OwnerReply) -> None:
        self._maybe_fail()
        self.owner_replies.append(reply)


_CLIENT = FakeClient()


def make_message(
    peer: Any,
    text: str = "",
    *,
    media: Any = None,
    out: bool = False,
    msg_id: int = 42,
    from_id: Any = None,
    fwd_from: Any = None,
    entities: dict[int, Any] = ENTITIES,
) -> Any:
    msg = Message(
        id=msg_id,
        peer_id=peer,
        date=NOW,
        message=text,
        out=out,
        media=media,
        from_id=from_id,
        fwd_from=fwd_from,
    )
    msg._finish_init(_CLIENT, entities, None)
    return msg


def make_event(peer: Any = None, text: str = "", **kwargs: Any) -> Any:
    return events.NewMessage.Event(make_message(peer or types.PeerUser(PERSON.id), text, **kwargs))


def document(mime: str, *attributes: Any, size: int = 1000) -> Any:
    doc = types.Document(
        id=next(_file_ids),
        access_hash=1,
        file_reference=b"",
        date=NOW,
        mime_type=mime,
        size=size,
        dc_id=2,
        attributes=list(attributes),
    )
    return types.MessageMediaDocument(document=doc)


def photo(size: int = 1000) -> Any:
    sizes = [types.PhotoSize(type="y", w=800, h=600, size=size)]
    ph = types.Photo(
        id=next(_file_ids), access_hash=1, file_reference=b"", date=NOW, sizes=sizes, dc_id=2
    )
    return types.MessageMediaPhoto(photo=ph)


async def no_pause(seconds: float) -> None:
    pass


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def sink() -> FakeSink:
    return FakeSink()


async def running(a: TelegramDmAdapter, client: FakeClient, sink: FakeSink) -> asyncio.Task[None]:
    task = asyncio.create_task(a.start(sink))
    await asyncio.wait_for(client.running.wait(), 1)
    return task


@pytest.fixture
async def adapter(client: FakeClient, sink: FakeSink) -> AsyncIterator[TelegramDmAdapter]:
    a = TelegramDmAdapter(client, FakeRepo(), frozenset({SETTINGS_EXCLUDED.id}), pause=no_pause)
    task = await running(a, client, sink)
    yield a
    await client.disconnect()
    await task


@pytest.fixture
def event() -> Any:
    return make_event(text="не работает впн")


@pytest.fixture
def event_from_excluded() -> Any:
    return make_event(types.PeerUser(SETTINGS_EXCLUDED.id), "личное")


@pytest.fixture
def event_from_bot() -> Any:
    return make_event(types.PeerUser(BOT.id), "/start")


@pytest.fixture
def event_in_group() -> Any:
    return make_event(types.PeerChat(GROUP.id), "всем привет", from_id=types.PeerUser(PERSON.id))


@pytest.fixture
def voice_event() -> Any:
    return make_event(media=document("audio/ogg", types.DocumentAttributeAudio(3, voice=True)))


@pytest.fixture
def outgoing_event() -> Any:
    return make_event(text="сейчас посмотрю", out=True, msg_id=900)


# basics


async def test_excluded_chat_is_dropped(
    adapter: TelegramDmAdapter, event_from_excluded: Any
) -> None:
    assert await adapter.to_inbound(event_from_excluded) is None


async def test_bot_and_group_are_dropped(
    adapter: TelegramDmAdapter, event_from_bot: Any, event_in_group: Any
) -> None:
    assert await adapter.to_inbound(event_from_bot) is None
    assert await adapter.to_inbound(event_in_group) is None


async def test_no_names_in_inbound(adapter: TelegramDmAdapter, event: Any) -> None:
    msg = await adapter.to_inbound(event)
    assert "Иван" not in repr(msg) and "example_user" not in repr(msg)


async def test_voice_becomes_a_note(adapter: TelegramDmAdapter, voice_event: Any) -> None:
    msg = await adapter.to_inbound(voice_event)
    assert msg is not None and "не расшифровано" in msg.text


async def test_own_send_is_not_an_owner_reply(
    adapter: TelegramDmAdapter, sink: FakeSink, client: FakeClient
) -> None:
    await adapter.send("111", ["привет"])
    await adapter.on_outgoing(client.last_sent_event)
    assert sink.owner_replies == []


async def test_manual_reply_is_detected(
    adapter: TelegramDmAdapter, sink: FakeSink, outgoing_event: Any
) -> None:
    await adapter.on_outgoing(outgoing_event)
    assert len(sink.owner_replies) == 1


async def test_flood_wait_returns_partial(adapter: TelegramDmAdapter, client: FakeClient) -> None:
    client.fail_on = 3
    assert await adapter.send("1", ["a", "b", "c"]) == SendResult(2, 3, ANY)


async def test_read_ack_is_never_called(
    adapter: TelegramDmAdapter, client: FakeClient, event: Any
) -> None:
    await adapter.to_inbound(event)
    assert client.read_acks == 0


# identity and filtering


async def test_inbound_identity(adapter: TelegramDmAdapter, event: Any) -> None:
    assert await adapter.to_inbound(event) == InboundMessage(
        channel=Channel.TELEGRAM_DM,
        thread_id="111",
        external_id="42",
        sender=SenderIdentity(telegram_id=PERSON.id, email=None, verified=True),
        text="не работает впн",
        attachments=(),
        received_at=NOW,
    )


async def test_channel_saved_messages_and_service_account_are_dropped(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    channel_post = make_event(types.PeerChannel(CHANNEL.id), "новость")
    saved = make_event(types.PeerUser(ME), "заметка себе")
    login_code = make_event(types.PeerUser(SERVICE.id), "Login code: 12345")
    for ev in (channel_post, saved, login_code):
        assert await adapter.to_inbound(ev) is None


async def test_chat_excluded_in_repo_is_dropped(adapter: TelegramDmAdapter) -> None:
    assert await adapter.to_inbound(make_event(types.PeerUser(REPO_EXCLUDED.id), "x")) is None


async def test_exclusion_is_checked_before_download(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    for user in (SETTINGS_EXCLUDED, REPO_EXCLUDED):
        assert await adapter.to_inbound(make_event(types.PeerUser(user.id), media=photo())) is None
    assert client.downloads == []


async def test_subscription_id_is_kept_and_text_masked(adapter: TelegramDmAdapter) -> None:
    raw = "моя ссылка https://links.acmevpn.example/ExAmPlE2, тел +7 999 123-45-67"
    msg = await adapter.to_inbound(make_event(text=raw))
    assert msg is not None
    assert msg.subscription_ids == ("ExAmPlE2",)
    assert "{{subscription_link}}" in msg.text and "[phone]" in msg.text
    assert "ExAmPlE2" not in msg.text and "999" not in msg.text


async def test_no_sender_details_anywhere(adapter: TelegramDmAdapter, sink: FakeSink) -> None:
    produced = [
        await adapter.to_inbound(make_event(text="привет")),
        await adapter.to_inbound(make_event(media=photo(), text="скрин")),
    ]
    await adapter.on_outgoing(make_event(text="ок, смотрю", out=True, msg_id=901))
    dump = repr(produced) + repr(sink.owner_replies)
    for detail in ("Иван", "Петров", "example_user", "79991234567"):
        assert detail not in dump


# media


@pytest.mark.parametrize(
    ("media", "note"),
    [
        (
            document("audio/ogg", types.DocumentAttributeAudio(3, voice=True)),
            "[голосовое сообщение, не расшифровано]",
        ),
        (
            document("audio/mpeg", types.DocumentAttributeAudio(90, title="t")),
            "[голосовое сообщение, не расшифровано]",
        ),
        (document("video/mp4", types.DocumentAttributeVideo(5, 640, 480)), "[видео]"),
        (
            document("video/mp4", types.DocumentAttributeVideo(5, 240, 240, round_message=True)),
            "[видео]",
        ),
        (
            document(
                "image/webp",
                types.DocumentAttributeSticker("😀", types.InputStickerSetEmpty()),
                types.DocumentAttributeImageSize(512, 512),
            ),
            "[стикер]",
        ),
        (
            document("application/pdf", types.DocumentAttributeFilename("Иван_Петров.pdf")),
            "[файл: pdf]",
        ),
        (
            document("application/x-weird", types.DocumentAttributeFilename("x.ИванП")),
            "[файл: bin]",
        ),
        (document("application/x-weird"), "[файл: bin]"),
        (photo(size=6 * 1024 * 1024), "[изображение больше 5 МБ, не загружено]"),
        (
            document("image/png", size=5 * 1024 * 1024 + 1),
            "[изображение больше 5 МБ, не загружено]",
        ),
    ],
)
async def test_media_notes(
    adapter: TelegramDmAdapter, client: FakeClient, media: Any, note: str
) -> None:
    msg = await adapter.to_inbound(make_event(media=media))
    assert msg is not None
    assert msg.text == note and msg.attachments == ()
    assert client.downloads == []


async def test_note_goes_after_the_caption(adapter: TelegramDmAdapter) -> None:
    msg = await adapter.to_inbound(make_event(text="чек", media=document("application/pdf")))
    assert msg is not None and msg.text == "чек\n[файл: pdf]"


async def test_photo_and_image_document_are_downloaded(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    shot = await adapter.to_inbound(make_event(text="скрин", media=photo(), msg_id=1))
    png = await adapter.to_inbound(make_event(media=document("image/png"), msg_id=2))
    assert shot is not None and png is not None
    assert shot.text == "скрин" and shot.attachments[0].media_type == "image/jpeg"
    assert png.text == "" and png.attachments[0].media_type == "image/png"
    assert shot.attachments[0].data == b"image-bytes"
    assert client.downloads == [1, 2] and client.read_acks == 0


async def test_failed_download_keeps_the_message(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    client.download_error = errors.FileReferenceExpiredError(request=None)
    msg = await adapter.to_inbound(make_event(text="скрин", media=photo()))
    assert msg is not None
    assert msg.text == "скрин\n[изображение не загружено]" and msg.attachments == ()


async def test_link_preview_is_not_downloaded(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    page = types.WebPage(
        id=1, url="https://e.com", display_url="e.com", hash=0, photo=photo().photo
    )
    msg = await adapter.to_inbound(
        make_event(text="https://e.com", media=types.MessageMediaWebPage(webpage=page))
    )
    assert msg is not None and msg.text == "https://e.com" and msg.attachments == ()
    assert client.downloads == []


# sending


async def test_send_uses_plain_text_without_preview(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    assert await adapter.send("111", ["a", "b"]) == SendResult(2, 2, None)
    assert [(e, m) for e, m, _ in client.sent] == [(111, "a"), (111, "b")]
    assert all(kw["link_preview"] is False for _, _, kw in client.sent)
    assert all(kw["parse_mode"] is None for _, _, kw in client.sent)


async def test_parts_are_paced(client: FakeClient, sink: FakeSink) -> None:
    pauses: list[float] = []

    async def pause(seconds: float) -> None:
        pauses.append(seconds)

    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=pause)
    await a.send("111", ["a", "b", "c"])
    assert len(pauses) == 2 and all(0.5 <= p <= 2 for p in pauses)


async def test_echo_before_send_returns_is_ignored(
    adapter: TelegramDmAdapter, client: FakeClient, sink: FakeSink
) -> None:
    client.echo_outgoing = True
    assert await adapter.send("111", ["a", "b"]) == SendResult(2, 2, None)
    await asyncio.gather(*client.echoes)
    assert len(client.echoes) == 2 and sink.owner_replies == []


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (errors.FloodWaitError(request=None, capture=30), "FloodWait 30s"),
        (errors.UserIsBlockedError(request=None), "пользователь заблокировал аккаунт"),
        (errors.PeerIdInvalidError(request=None), "PeerIdInvalidError"),
        (ConnectionError("reset"), "ConnectionError"),
    ],
)
async def test_send_errors_stop_with_partial(
    adapter: TelegramDmAdapter, client: FakeClient, error: Exception, text: str
) -> None:
    client.fail_on, client.error = 2, error
    assert await adapter.send("111", ["a", "b", "c"]) == SendResult(1, 3, text)
    assert len(client.sent) == 2


async def test_skip_resumes_and_sent_is_cumulative(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    parts: list[tuple[int, str | None]] = []

    async def on_part(index: int, external_id: str | None) -> None:
        parts.append((index, external_id))

    assert await adapter.send("111", ["a", "b", "c"], skip={0}, on_part=on_part) == SendResult(
        3, 3, None
    )
    assert [m for _, m, _ in client.sent] == ["b", "c"]
    assert parts == [(1, "500"), (2, "501")]


async def test_skip_with_failure_counts_earlier_parts(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    client.fail_on = 2
    assert await adapter.send("111", ["a", "b", "c"], skip={0}) == SendResult(2, 3, ANY)


async def test_skip_leaves_out_parts_delivered_out_of_order(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    parts: list[int] = []

    async def on_part(index: int, external_id: str | None) -> None:
        parts.append(index)

    assert await adapter.send("111", ["a", "b", "c"], skip={1}, on_part=on_part) == SendResult(
        3, 3, None
    )
    assert [m for _, m, _ in client.sent] == ["a", "c"] and parts == [0, 2]


# outgoing


async def test_owner_reply_fields(
    adapter: TelegramDmAdapter, sink: FakeSink, outgoing_event: Any
) -> None:
    await adapter.on_outgoing(outgoing_event)
    assert sink.owner_replies == [
        OwnerReply(Channel.TELEGRAM_DM, "111", "сейчас посмотрю", NOW, external_id="900")
    ]


async def test_outgoing_filters(adapter: TelegramDmAdapter, sink: FakeSink) -> None:
    for peer in (
        types.PeerUser(ME),
        types.PeerUser(BOT.id),
        types.PeerUser(SETTINGS_EXCLUDED.id),
        types.PeerUser(REPO_EXCLUDED.id),
        types.PeerChat(GROUP.id),
    ):
        await adapter.on_outgoing(make_event(peer, "текст", out=True, from_id=types.PeerUser(ME)))
    assert sink.owner_replies == []


async def test_outgoing_media_gives_a_note(
    adapter: TelegramDmAdapter, sink: FakeSink, client: FakeClient
) -> None:
    await adapter.on_outgoing(make_event(media=photo(), out=True, msg_id=1))
    await adapter.on_outgoing(
        make_event(media=document("application/pdf"), text="инструкция", out=True, msg_id=2)
    )
    assert [r.text for r in sink.owner_replies] == ["[изображение]", "инструкция\n[файл: pdf]"]
    assert client.downloads == []


# start and handlers


async def test_start_registers_both_handlers_and_runs(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    builders = [ev for _, ev in client.handlers]
    assert all(isinstance(b, events.NewMessage) for b in builders)
    assert sorted((b.incoming, b.outgoing) for b in builders) == [(False, True), (True, False)]
    assert client.running.is_set() and client.connects == 0


async def test_incoming_handler_feeds_the_sink(
    adapter: TelegramDmAdapter, client: FakeClient, sink: FakeSink, event: Any
) -> None:
    await client.handler(outgoing=False)(event)
    await client.handler(outgoing=False)(make_event(types.PeerUser(BOT.id), "x"))
    assert [m.external_id for m in sink.messages] == ["42"]


async def test_handler_exception_is_logged_not_raised(
    adapter: TelegramDmAdapter,
    client: FakeClient,
    sink: FakeSink,
    event: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink.fail = True
    with caplog.at_level(logging.ERROR, logger="support_agent.channels.telegram_dm"):
        await client.handler(outgoing=False)(event)
        await client.handler(outgoing=True)(object())
    assert len(caplog.records) == 2
    assert all(r.exc_info for r in caplog.records)


async def test_start_returns_on_disconnect_and_removes_handlers(
    client: FakeClient, sink: FakeSink
) -> None:
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    task = await running(a, client, sink)
    await client.disconnect()
    await asyncio.wait_for(task, 1)
    assert client.handlers == [] and client.disconnects == 1


async def test_start_connects_when_not_connected(client: FakeClient, sink: FakeSink) -> None:
    client.connected = False
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    task = await running(a, client, sink)
    assert client.connects == 1 and len(client.handlers) == 2
    await client.disconnect()
    await task


async def test_unauthorised_session_raises_and_leaves_no_handlers(
    client: FakeClient, sink: FakeSink
) -> None:
    client.me = None
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    with pytest.raises(RuntimeError, match="not authorised"):
        await a.start(sink)
    assert client.handlers == [] and client.disconnects == 1


async def test_failed_connect_cleans_up(client: FakeClient, sink: FakeSink) -> None:
    client.connected, client.connect_error = False, ConnectionError("no route")
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    with pytest.raises(ConnectionError):
        await a.start(sink)
    assert client.handlers == [] and client.disconnects == 1


async def test_second_start_does_not_double_register(
    adapter: TelegramDmAdapter, client: FakeClient, sink: FakeSink
) -> None:
    second = asyncio.create_task(adapter.start(sink))
    for _ in range(5):
        await asyncio.sleep(0)
    assert len(client.handlers) == 2
    await client.disconnect()
    await asyncio.wait_for(second, 1)


async def test_start_after_a_failed_start_registers_once(
    client: FakeClient, sink: FakeSink
) -> None:
    client.me = None
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    with pytest.raises(RuntimeError):
        await a.start(sink)
    client.me, client._disconnected = SELF, asyncio.Event()
    task = await running(a, client, sink)
    assert len(client.handlers) == 2
    await client.disconnect()
    await task


# entities: short updates carry none; never a dialogs fetch

NEWBIE = types.User(id=555, access_hash=55, first_name="Новый", username="new_person")


def short_event(user_id: int, text: str, *, out: bool = False, msg_id: int = 77) -> Any:
    """What Telethon dispatches for updateShortMessage: no users, so no chat entity."""
    update = types.UpdateShortMessage(
        id=msg_id, user_id=user_id, message=text, pts=10, pts_count=1, date=NOW, out=out
    )
    ev = events.NewMessage.build(update, None, ME)
    ev._set_client(_CLIENT)
    assert ev.message.chat is None and ev.message.input_chat is None
    return ev


def on_server(client: FakeClient, user: Any, text: str, *, out: bool = False) -> None:
    client.server[77] = make_message(
        types.PeerUser(user.id), text, out=out, msg_id=77, entities={user.id: user}
    )


def rpc_calls(client: FakeClient) -> int:
    return (
        len(client.refetches)
        + len(client.sent)
        + len(client.downloads)
        + client.dialog_fetches
        + client.read_acks
    )


async def test_no_refetch_when_the_update_has_the_entity(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    for ev in (
        make_event(text="привет"),
        make_event(media=photo()),
        make_event(types.PeerUser(BOT.id), "/start"),
        make_event(types.PeerChat(GROUP.id), "x", from_id=types.PeerUser(PERSON.id)),
        make_event(types.PeerUser(SETTINGS_EXCLUDED.id), "x"),
    ):
        await client.handler(outgoing=False)(ev)
    await client.handler(outgoing=True)(make_event(text="ответ", out=True, msg_id=902))
    assert client.refetches == [] and client.dialog_fetches == 0


async def test_strangers_first_short_update_is_accepted_and_seeds_the_user(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    on_server(client, NEWBIE, "как купить")
    msg = await adapter.to_inbound(short_event(NEWBIE.id, "как купить"))
    assert msg is not None and msg.thread_id == "555" and msg.text == "как купить"
    assert msg.sender == SenderIdentity(telegram_id=NEWBIE.id, email=None, verified=True)
    assert client.refetches == [77] and client.dialog_fetches == 0
    assert "Новый" not in repr(msg) and "new_person" not in repr(msg)
    assert await adapter.send("555", ["здравствуйте"]) == SendResult(1, 1, None)


async def test_bot_found_by_refetch_is_dropped(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    on_server(client, BOT, "новости")
    assert await adapter.to_inbound(short_event(BOT.id, "новости")) is None


async def test_owner_first_short_update_is_an_owner_reply(
    adapter: TelegramDmAdapter, client: FakeClient, sink: FakeSink
) -> None:
    on_server(client, NEWBIE, "добрый день", out=True)
    await adapter.on_outgoing(short_event(NEWBIE.id, "добрый день", out=True))
    assert sink.owner_replies == [
        OwnerReply(Channel.TELEGRAM_DM, "555", "добрый день", NOW, external_id="77")
    ]
    assert client.refetches == [77]


@pytest.mark.parametrize(
    "failure",
    [
        errors.MessageIdInvalidError(request=None),
        ConnectionError("reset"),
        ValueError("no entity"),
        None,  # deleted meanwhile: MessageEmpty, which get_messages returns as None
        "other chat",
    ],
)
async def test_refetch_failure_still_gives_the_message(
    adapter: TelegramDmAdapter,
    client: FakeClient,
    caplog: pytest.LogCaptureFixture,
    failure: Any,
) -> None:
    if isinstance(failure, Exception):
        client.refetch_error = failure
    elif failure == "other chat":
        on_server(client, PERSON, "чужое")
    with caplog.at_level(logging.WARNING, logger="support_agent.channels.telegram_dm"):
        msg = await adapter.to_inbound(short_event(NEWBIE.id, "как купить"))
    assert msg is not None and msg.thread_id == "555" and msg.text == "как купить"
    assert msg.sender.telegram_id == NEWBIE.id
    assert "taken as a person" in caplog.text and client.dialog_fetches == 0
    assert str(NEWBIE.id) not in caplog.text


async def test_excluded_short_update_makes_no_rpc(
    adapter: TelegramDmAdapter, client: FakeClient, sink: FakeSink
) -> None:
    for user in (SETTINGS_EXCLUDED, REPO_EXCLUDED):
        await client.handler(outgoing=False)(short_event(user.id, "личное"))
        await client.handler(outgoing=True)(short_event(user.id, "личное", out=True))
    assert rpc_calls(client) == 0 and sink.messages == [] and sink.owner_replies == []


async def test_send_without_access_hash_stops_with_a_note(
    adapter: TelegramDmAdapter, client: FakeClient
) -> None:
    assert await adapter.send("666", ["a", "b"]) == SendResult(0, 2, NO_ACCESS)
    assert NO_ACCESS == "нет доступа к собеседнику, ответьте вручную"
    assert client.dialog_fetches == 0


async def test_forward_keeps_the_chat_partner_as_sender(adapter: TelegramDmAdapter) -> None:
    fwd = types.MessageFwdHeader(date=NOW, from_id=types.PeerUser(NEWBIE.id))
    msg = await adapter.to_inbound(make_event(text="пересылаю", fwd_from=fwd))
    assert msg is not None and msg.thread_id == "111"
    assert msg.sender == SenderIdentity(telegram_id=PERSON.id, email=None, verified=True)


# own ids


async def test_own_ids_are_bounded_per_thread(adapter: TelegramDmAdapter, sink: FakeSink) -> None:
    texts = [f"m{i}" for i in range(OWN_IDS_KEPT + 50)]
    assert (await adapter.send("111", texts)).sent == len(texts)
    assert len(adapter._own["111"]) == OWN_IDS_KEPT
    await adapter.on_outgoing(make_event(text="m-last", out=True, msg_id=500 + len(texts) - 1))
    assert sink.owner_replies == []
    await adapter.on_outgoing(make_event(text="m0", out=True, msg_id=500))
    assert [r.external_id for r in sink.owner_replies] == ["500"]


async def test_ready_is_set_once_authorised_and_cleared_on_exit(
    client: FakeClient, sink: FakeSink
) -> None:
    client.connected = False
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    assert not a.ready.is_set()
    task = await running(a, client, sink)
    assert a.ready.is_set()
    await client.disconnect()
    await task
    assert not a.ready.is_set()


async def test_unauthorised_session_is_never_ready(client: FakeClient, sink: FakeSink) -> None:
    client.me = None
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    with pytest.raises(RuntimeError):
        await a.start(sink)
    assert not a.ready.is_set()


# the service DB down


class Alerts:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def __call__(self, text: str) -> None:
        self.sent.append(text)


@pytest.fixture
async def retrying(
    client: FakeClient, sink: FakeSink
) -> AsyncIterator[tuple[TelegramDmAdapter, Alerts, list[float]]]:
    alerts, pauses = Alerts(), []

    async def pause(seconds: float) -> None:
        pauses.append(seconds)

    a = TelegramDmAdapter(
        client, FakeRepo(), frozenset(), pause=pause, alert=alerts, ref=lambda t: f"ref-{t}"
    )
    task = await running(a, client, sink)
    yield a, alerts, pauses
    await client.disconnect()
    await task


async def test_inbound_is_retried_while_the_db_is_down(
    retrying: tuple[TelegramDmAdapter, Alerts, list[float]],
    client: FakeClient,
    sink: FakeSink,
    event: Any,
) -> None:
    _, alerts, pauses = retrying
    sink.failures = 2
    await client.handler(outgoing=False)(event)
    assert [m.external_id for m in sink.messages] == ["42"]
    assert pauses == [10, 20] and alerts.sent == []


async def test_inbound_lost_after_the_retries_alerts_the_owner(
    retrying: tuple[TelegramDmAdapter, Alerts, list[float]],
    client: FakeClient,
    sink: FakeSink,
    event: Any,
) -> None:
    _, alerts, pauses = retrying
    sink.failures = 3
    await client.handler(outgoing=False)(event)
    assert sink.messages == [] and sink.calls == 3 and sum(pauses) == 30
    assert alerts.sent == [
        f"сообщение клиента не сохранено (БД недоступна), проверьте чат ref-{PERSON.id}"
    ]
    assert "не работает" not in alerts.sent[0]


async def test_owner_reply_lost_after_the_retries_alerts_the_owner(
    retrying: tuple[TelegramDmAdapter, Alerts, list[float]],
    client: FakeClient,
    sink: FakeSink,
    outgoing_event: Any,
) -> None:
    _, alerts, _ = retrying
    sink.failures = 3
    await client.handler(outgoing=True)(outgoing_event)
    assert sink.owner_replies == [] and sink.calls == 3
    assert alerts.sent == [
        f"ответ владельца не сохранён (БД недоступна), проверьте чат ref-{PERSON.id}"
    ]


async def test_owner_reply_is_retried_while_the_db_is_down(
    retrying: tuple[TelegramDmAdapter, Alerts, list[float]],
    client: FakeClient,
    sink: FakeSink,
    outgoing_event: Any,
) -> None:
    _, alerts, _ = retrying
    sink.failures = 1
    await client.handler(outgoing=True)(outgoing_event)
    assert len(sink.owner_replies) == 1 and alerts.sent == []


class Ticks:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


async def test_chat_link_by_username_is_cached_for_an_hour(client: FakeClient) -> None:
    ticks = Ticks()
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause, clock=ticks)
    assert await a.chat_link(str(PERSON.id)) == "https://t.me/example_user"
    ticks.t = 3599
    assert await a.chat_link(str(PERSON.id)) == "https://t.me/example_user"
    assert client.entity_lookups == [PERSON.id]
    ticks.t = 3601
    await a.chat_link(str(PERSON.id))
    assert client.entity_lookups == [PERSON.id, PERSON.id]
    assert client.dialog_fetches == 0


async def test_chat_link_without_username_is_by_id(client: FakeClient) -> None:
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    assert await a.chat_link(str(REPO_EXCLUDED.id)) == f"tg://user?id={REPO_EXCLUDED.id}"
    assert await a.chat_link("999") == "tg://user?id=999"


async def test_chat_link_takes_an_active_collectible_username(client: FakeClient) -> None:
    ENTITIES[PERSON.id] = types.User(
        id=PERSON.id,
        access_hash=11,
        usernames=[
            types.Username("old_name", active=False),
            types.Username("ivan_new", active=True),
        ],
    )
    try:
        a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
        assert await a.chat_link(str(PERSON.id)) == "https://t.me/ivan_new"
    finally:
        ENTITIES[PERSON.id] = PERSON


async def test_a_failed_lookup_falls_back_and_retries_sooner(client: FakeClient) -> None:
    ticks = Ticks()
    client.entity_error = errors.FloodWaitError(request=None, capture=30)
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause, clock=ticks)
    assert await a.chat_link(str(PERSON.id)) == f"tg://user?id={PERSON.id}"
    client.entity_error = None
    ticks.t = 301
    assert await a.chat_link(str(PERSON.id)) == "https://t.me/example_user"


@pytest.mark.parametrize("error", [KeyError(PERSON.id), TimeoutError()])
async def test_any_lookup_error_falls_back_without_the_id_in_the_log(
    client: FakeClient, error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    client.entity_error = error
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    with caplog.at_level(logging.WARNING):
        assert await a.chat_link(str(PERSON.id)) == f"tg://user?id={PERSON.id}"
        await a.chat_link(str(PERSON.id))
    assert client.entity_lookups == [PERSON.id]
    assert str(PERSON.id) not in caplog.text


async def test_a_hung_lookup_times_out(client: FakeClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import support_agent.channels.telegram_dm as dm

    async def hang(entity: Any) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr(dm, "LOOKUP_TIMEOUT", 0.01)
    monkeypatch.setattr(client, "get_entity", hang)
    a = TelegramDmAdapter(client, FakeRepo(), frozenset(), pause=no_pause)
    assert await a.chat_link(str(PERSON.id)) == f"tg://user?id={PERSON.id}"
