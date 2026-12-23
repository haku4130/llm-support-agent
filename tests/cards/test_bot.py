import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import AnswerCallbackQuery, GetMe, SendMessage
from aiogram.types import (
    CallbackQuery,
    ForceReply,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Update,
)

from support_agent.cards.bot import FIX_PROMPT, CardBot
from support_agent.cards.render import CardView, render_card
from support_agent.domain import CaseStatus
from tests.cards.conftest import (
    CARD_ID,
    CASE_ID,
    OPS,
    OWNER,
    REV,
    STRANGER,
    TOPIC,
    FakeOrch,
    FakeSession,
    FakeTime,
    card_message,
    make_callback,
    make_message,
)

# basics


async def test_stranger_is_ignored(
    bot: CardBot, stranger_callback: CallbackQuery, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(stranger_callback)
    assert orch.calls == []
    [answer] = session.requests
    assert isinstance(answer, AnswerCallbackQuery) and answer.text is None


# callbacks


@pytest.mark.parametrize(
    ("data", "call"),
    [
        (f"send:{CASE_ID}:{REV}", ("send_case", CASE_ID, REV)),
        (f"self:{CASE_ID}", ("dismiss_case", CASE_ID)),
        (f"nc:{CASE_ID}", ("confirm_not_customer", CASE_ID)),
    ],
)
async def test_owner_buttons_act(
    bot: CardBot,
    tg: Bot,
    orch: FakeOrch,
    session: FakeSession,
    data: str,
    call: tuple[Any, ...],
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, data))
    assert orch.calls == [call]
    assert session.of(AnswerCallbackQuery)


async def test_callback_is_answered_before_the_action(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    seen: list[int] = []

    async def send_case(
        case_id: int, rev: str, ack: Callable[[], Awaitable[None]] | None = None
    ) -> str | None:
        assert ack is not None
        await ack()
        seen.append(len(session.of(AnswerCallbackQuery)))
        return None

    orch.send_case = send_case  # type: ignore[method-assign]
    await bot.on_callback(make_callback(tg, OWNER, f"send:{CASE_ID}:{REV}"))
    assert seen == [1]


@pytest.mark.parametrize(
    "data",
    [
        "",
        "send",
        "send:x",
        "boom:12",
        "send:12:1",
        "send:12:ABCD1234",
        "send:12:abcd12345",
        "self:12:abcd1234",
        "self:١٢",
        "self:٣",
        "self:1234567890123",
        "nc:-1",
    ],
)
async def test_malformed_callback_is_answered_and_ignored(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession, data: str
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, data))
    assert orch.calls == []
    assert [type(r) for r in session.requests] == [AnswerCallbackQuery]


async def test_not_customer_refusal_is_the_answer(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    orch.not_customer_refusal = "идёт отправка, нажмите после неё"
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    answers = session.of(AnswerCallbackQuery)
    assert answers[-1].text == orch.not_customer_refusal
    # The card shows its state again, without the confirmation.
    assert orch.calls[-1] == ("refresh_card", CASE_ID)


async def test_send_refusal_is_the_answer(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    orch.send_refusal = "карточка устарела, обновляю"
    await bot.on_callback(make_callback(tg, OWNER, f"send:{CASE_ID}:{REV}"))
    [answer] = session.of(AnswerCallbackQuery)
    assert answer.text == orch.send_refusal


async def test_old_send_button_refreshes_the_card(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"send:{CASE_ID}"))
    assert orch.calls == [("refresh_card", CASE_ID)]
    [answer] = session.of(AnswerCallbackQuery)
    assert answer.text == "карточка устарела, обновляю"


async def test_twelve_digit_case_id_is_accepted(bot: CardBot, tg: Bot, orch: FakeOrch) -> None:
    await bot.on_callback(make_callback(tg, OWNER, "self:999999999999"))
    assert orch.calls == [("dismiss_case", 999999999999)]


async def test_kb_button_accepts_the_suggestion(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"kb:{CASE_ID}"))
    assert orch.calls == [("accept_kb", CASE_ID)]
    (answer,) = session.of(AnswerCallbackQuery)
    assert answer.text is None


async def test_kb_refusal_is_the_answer(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    orch.kb_refusal = "правка базы недоступна для этой карточки"
    await bot.on_callback(make_callback(tg, OWNER, f"kb:{CASE_ID}"))
    (answer,) = session.of(AnswerCallbackQuery)
    assert answer.text == "правка базы недоступна для этой карточки"


async def test_answer_anyway_drafts_past_the_filter(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"ans:{CASE_ID}"))
    assert orch.calls == [("answer_anyway", CASE_ID)]
    (answer,) = session.of(AnswerCallbackQuery)
    assert answer.text == "готовлю черновик"


async def test_answer_anyway_note_is_the_answer(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    orch.answer_note = "черновик без фильтра будет в следующем раунде"
    await bot.on_callback(make_callback(tg, OWNER, f"ans:{CASE_ID}"))
    (answer,) = session.of(AnswerCallbackQuery)
    assert answer.text == "черновик без фильтра будет в следующем раунде"


async def test_answer_anyway_ignores_strangers(bot: CardBot, tg: Bot, orch: FakeOrch) -> None:
    await bot.on_callback(make_callback(tg, STRANGER, f"ans:{CASE_ID}"))
    assert orch.calls == []


async def test_kb_button_ignores_strangers(bot: CardBot, tg: Bot, orch: FakeOrch) -> None:
    await bot.on_callback(make_callback(tg, STRANGER, f"kb:{CASE_ID}"))
    assert orch.calls == []


async def test_failed_answer_still_acts(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    session.fail.append(TelegramNetworkError)
    await bot.on_callback(make_callback(tg, OWNER, f"send:{CASE_ID}:{REV}"))
    assert orch.calls == [("send_case", CASE_ID, REV)]


async def test_stranger_answer_failure_is_swallowed(
    bot: CardBot, stranger_callback: CallbackQuery, session: FakeSession
) -> None:
    session.fail.append(TelegramNetworkError)
    await bot.on_callback(stranger_callback)


# Исправить


def test_fix_prompt_mentions_fact_remarks() -> None:
    assert "факт:" in FIX_PROMPT
    assert FIX_PROMPT == (
        "ответьте на это сообщение замечанием к черновику. "
        "если в черновике неверный факт, начните замечание с «факт:»"
    )


async def test_fix_asks_for_a_reply_and_the_reply_redrafts(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    orch.cards = {}
    await bot.on_callback(make_callback(tg, OWNER, f"fix:{CASE_ID}"))
    [prompt] = session.sent
    assert prompt.text == FIX_PROMPT
    assert isinstance(prompt.reply_markup, ForceReply)
    assert (prompt.chat_id, prompt.message_thread_id) == (OPS, TOPIC)
    assert prompt.reply_parameters is not None
    assert prompt.reply_parameters.message_id == CARD_ID
    assert orch.calls == []
    prompt_message = card_message(tg, 1000, FIX_PROMPT)
    await bot.on_message(make_message(tg, OWNER, "короче", prompt_message))
    assert orch.calls == [("draft_case", CASE_ID, "короче")]


async def test_reply_to_the_card_redrafts(bot: CardBot, tg: Bot, orch: FakeOrch) -> None:
    await bot.on_message(make_message(tg, OWNER, "без смайликов", card_message(tg)))
    assert orch.calls == [("draft_case", CASE_ID, "без смайликов")]


async def test_reply_to_a_forgotten_prompt_gets_a_hint(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_message(make_message(tg, OWNER, "короче", card_message(tg, 4321, FIX_PROMPT)))
    assert orch.calls == []
    [hint] = session.sent
    assert "Исправить" in hint.text


async def test_owner_chatter_in_topic_is_ignored(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_message(make_message(tg, OWNER, "заметка себе"))
    await bot.on_message(make_message(tg, OWNER, "ответ", card_message(tg, 4321, "что-то")))
    assert orch.calls == [] and session.requests == []


async def test_stranger_message_in_topic_is_ignored(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_message(make_message(tg, STRANGER, "короче", card_message(tg)))
    assert orch.calls == [] and session.requests == []


async def test_owner_reply_outside_the_topic_is_ignored(
    bot: CardBot, tg: Bot, orch: FakeOrch
) -> None:
    await bot.on_message(make_message(tg, OWNER, "x", card_message(tg), thread_id=None))
    await bot.on_message(make_message(tg, OWNER, "x", card_message(tg), chat_id=-1))
    assert orch.calls == []


# publish and update


async def test_publish_posts_to_cards_topic(
    bot: CardBot, session: FakeSession, view: CardView
) -> None:
    message_id = await bot.publish(None, view)  # type: ignore[arg-type]
    [sent] = session.sent
    assert message_id == 1000
    assert (sent.chat_id, sent.message_thread_id, sent.parse_mode) == (OPS, TOPIC, "HTML")
    assert sent.text == render_card(view)[0]
    assert sent.reply_markup == render_card(view)[1]
    assert sent.link_preview_options == LinkPreviewOptions(disabled=True)


async def test_update_edits_the_card(bot: CardBot, session: FakeSession, view: CardView) -> None:
    view.status, view.status_line, view.can_send = CaseStatus.SENT, "отправлено", False
    await bot.update(CARD_ID, view)
    [edit] = session.edits
    assert (edit.chat_id, edit.message_id, edit.parse_mode) == (OPS, CARD_ID, "HTML")
    assert edit.reply_markup is not None and edit.reply_markup.inline_keyboard == []


@pytest.mark.parametrize(
    "description",
    [
        "Bad Request: message is not modified: specified new message content and reply markup "
        "are exactly the same as a current content and reply markup of the message",
        "Bad Request: message to edit not found",
    ],
)
async def test_update_ignores_unchanged_or_deleted_card(
    bot: CardBot, session: FakeSession, view: CardView, description: str
) -> None:
    session.fail.append((TelegramBadRequest, description))
    await bot.update(CARD_ID, view)


async def test_update_raises_other_errors_for_the_retry(
    bot: CardBot, session: FakeSession, view: CardView
) -> None:
    session.fail.append(TelegramNetworkError)
    with pytest.raises(TelegramNetworkError):
        await bot.update(CARD_ID, view)
    session.fail.append((TelegramBadRequest, "Bad Request: can't parse entities"))
    with pytest.raises(TelegramBadRequest):
        await bot.update(CARD_ID, view)


async def test_publish_raises_for_the_retry(
    bot: CardBot, session: FakeSession, view: CardView
) -> None:
    session.fail.append(TelegramNetworkError)
    with pytest.raises(TelegramNetworkError):
        await bot.publish(None, view)  # type: ignore[arg-type]


async def test_notify_posts_escaped_text_and_survives_errors(
    bot: CardBot, session: FakeSession, caplog: pytest.LogCaptureFixture
) -> None:
    await bot.notify("a <b> & c")
    [sent] = session.sent
    assert sent.text == "a &lt;b&gt; &amp; c" and sent.message_thread_id == TOPIC
    session.fail.append(TelegramNetworkError)
    with caplog.at_level(logging.ERROR):
        await bot.notify("x")
    assert "notify" in caplog.text


async def test_notify_strict_raises_on_telegram_errors(bot: CardBot, session: FakeSession) -> None:
    await bot.notify_strict("a <b>")
    assert session.sent[-1].text == "a &lt;b&gt;"
    session.fail.append(TelegramNetworkError)
    with pytest.raises(TelegramNetworkError):
        await bot.notify_strict("x")


# dispatcher


async def test_dispatcher_routes_callbacks_and_messages(
    bot: CardBot, tg: Bot, dispatcher: Dispatcher, orch: FakeOrch
) -> None:
    await dispatcher.feed_update(
        tg, Update(update_id=1, callback_query=make_callback(tg, OWNER, f"self:{CASE_ID}"))
    )
    await dispatcher.feed_update(
        tg, Update(update_id=2, message=make_message(tg, OWNER, "короче", card_message(tg)))
    )
    assert orch.calls == [("dismiss_case", CASE_ID), ("draft_case", CASE_ID, "короче")]


async def test_run_polls_only_messages_and_callbacks(
    bot: CardBot, tg: Bot, dispatcher: Dispatcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def start_polling(*bots: Bot, **kwargs: Any) -> None:
        calls.append((bots, kwargs))

    monkeypatch.setattr(dispatcher, "start_polling", start_polling)
    await bot.run()
    [(bots, kwargs)] = calls
    assert bots == (tg,)
    assert kwargs["allowed_updates"] == ["message", "callback_query"]


async def test_unbound_bot_ignores_owner(tg: Bot, settings: Any, session: FakeSession) -> None:
    card_bot = CardBot(tg, settings)
    await card_bot.on_callback(make_callback(tg, OWNER, f"send:{CASE_ID}"))
    assert [type(r) for r in session.requests] == [AnswerCallbackQuery]
    assert not session.of(SendMessage)


async def test_check_calls_get_me(bot: CardBot, session: FakeSession) -> None:
    await bot.check()
    assert len(session.of(GetMe)) == 1


async def test_check_raises_when_telegram_refuses(bot: CardBot, session: FakeSession) -> None:
    session.fail.append(TelegramNetworkError)
    with pytest.raises(TelegramNetworkError):
        await bot.check()


# Не клиент in two taps

CONFIRM = "нажмите ещё раз, чтобы удалить переписку и трейсы"
STALE_CONFIRM = "подтверждение устарело, нажмите «Не клиент» снова"


def card_buttons(session: FakeSession) -> list[str]:
    markup = session.edits[-1].reply_markup
    assert isinstance(markup, InlineKeyboardMarkup)
    return [b.callback_data or "" for row in markup.inline_keyboard for b in row]


async def test_one_not_customer_tap_deletes_nothing(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    assert orch.calls == [("confirm_not_customer", CASE_ID)]
    assert f"nc2:{CASE_ID}" in card_buttons(session)
    [answer] = session.of(AnswerCallbackQuery)
    assert answer.text == CONFIRM


async def test_two_not_customer_taps_delete(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession, time: FakeTime
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    time.t += 59
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert orch.calls == [
        ("confirm_not_customer", CASE_ID),
        ("mark_not_customer", CASE_ID),
    ]
    assert session.of(AnswerCallbackQuery)[-1].text is None


async def test_a_stale_confirmation_is_refused(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession, time: FakeTime
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    time.t += 61
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert ("mark_not_customer", CASE_ID) not in orch.calls
    assert orch.calls[-1] == ("refresh_card", CASE_ID)
    assert session.of(AnswerCallbackQuery)[-1].text == STALE_CONFIRM


async def test_a_confirmation_without_a_first_tap_is_refused(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert orch.calls == [("refresh_card", CASE_ID)]
    assert session.of(AnswerCallbackQuery)[-1].text == STALE_CONFIRM


async def test_a_card_rendered_again_drops_the_confirmation(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession, view: CardView
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    view.is_new_chat = True
    await bot.update(CARD_ID, view)
    assert f"nc:{CASE_ID}" in card_buttons(session)
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert ("mark_not_customer", CASE_ID) not in orch.calls
    assert session.of(AnswerCallbackQuery)[-1].text == STALE_CONFIRM


async def test_a_strangers_confirmation_is_ignored(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    await bot.on_callback(make_callback(tg, STRANGER, f"nc2:{CASE_ID}"))
    assert orch.calls == [("confirm_not_customer", CASE_ID)]
    assert session.of(AnswerCallbackQuery)[-1].text is None
    # The owner's confirmation still stands.
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert orch.calls[-1] == ("mark_not_customer", CASE_ID)


async def test_the_confirmation_reverts_after_a_minute(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession, time: FakeTime
) -> None:
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    await time.wake(after=60)
    assert time.sleeps == [60] and orch.calls[-1] == ("refresh_card", CASE_ID)
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert ("mark_not_customer", CASE_ID) not in orch.calls
    assert session.of(AnswerCallbackQuery)[-1].text == STALE_CONFIRM


async def test_a_refused_first_tap_answers_the_refusal(
    bot: CardBot, tg: Bot, orch: FakeOrch, session: FakeSession
) -> None:
    orch.confirm_refusal = "черновик ещё пишется, нажмите после обновления карточки"
    await bot.on_callback(make_callback(tg, OWNER, f"nc:{CASE_ID}"))
    assert session.of(AnswerCallbackQuery)[-1].text == orch.confirm_refusal
    await bot.on_callback(make_callback(tg, OWNER, f"nc2:{CASE_ID}"))
    assert ("mark_not_customer", CASE_ID) not in orch.calls


def urls(markup: Any) -> list[str]:
    assert isinstance(markup, InlineKeyboardMarkup)
    return [b.url for row in markup.inline_keyboard for b in row if b.url]


@pytest.mark.parametrize(
    "description",
    ["Bad Request: BUTTON_USER_PRIVACY_RESTRICTED", "Bad Request: BUTTON_USER_INVALID"],
)
async def test_a_refused_chat_button_is_dropped(
    bot: CardBot, session: FakeSession, view: CardView, description: str
) -> None:
    linked = replace(view, chat_url="tg://user?id=111")
    session.fail.append((TelegramBadRequest, description))
    await bot.publish(None, linked)  # type: ignore[arg-type]
    first, retry = session.sent
    assert urls(first.reply_markup) == ["tg://user?id=111"] and urls(retry.reply_markup) == []
    await bot.update(CARD_ID, linked)
    (edit,) = session.edits
    assert urls(edit.reply_markup) == []


async def test_other_errors_with_a_chat_button_still_raise(
    bot: CardBot, session: FakeSession, view: CardView
) -> None:
    session.fail.append((TelegramBadRequest, "Bad Request: can't parse entities"))
    with pytest.raises(TelegramBadRequest):
        await bot.publish(None, replace(view, chat_url="https://t.me/example_user"))  # type: ignore[arg-type]
    assert len(session.sent) == 1


async def test_a_refused_link_is_not_tried_again_but_a_new_one_is(
    bot: CardBot, session: FakeSession, view: CardView
) -> None:
    session.fail.append((TelegramBadRequest, "Bad Request: BUTTON_USER_INVALID"))
    await bot.update(CARD_ID, replace(view, chat_url="tg://user?id=111"))
    await bot.update(CARD_ID, replace(view, chat_url="tg://user?id=111"))
    await bot.update(CARD_ID, replace(view, chat_url="https://t.me/example_user"))
    assert [urls(e.reply_markup) for e in session.edits] == [
        ["tg://user?id=111"],
        [],
        [],
        ["https://t.me/example_user"],
    ]


async def test_an_unchanged_card_after_a_refused_button_is_done(
    bot: CardBot, session: FakeSession, view: CardView
) -> None:
    session.fail.append((TelegramBadRequest, "Bad Request: BUTTON_USER_INVALID"))
    session.fail.append((TelegramBadRequest, "Bad Request: message is not modified"))
    await bot.update(CARD_ID, replace(view, chat_url="tg://user?id=111"))
    assert len(session.edits) == 2
