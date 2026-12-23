import hashlib
import re
from dataclasses import replace
from html.parser import HTMLParser

import pytest

from support_agent.agent.schema import KbSuggestion
from support_agent.cards.render import CARD_LIMIT, CardView, draft_rev, render_card, tg_len
from support_agent.checks.post_check import Finding, Severity
from support_agent.domain import CaseStatus
from tests.cards.conftest import buttons, callback_data

ALLOWED_TAGS = {"b", "i", "code", "blockquote", "u", "s", "pre"}
ENTITY = re.compile(r"&(lt|gt|amp|quot|#\d+|#x[0-9a-fA-F]+);")


class TelegramHtml(HTMLParser):
    """Fails on anything Telegram's HTML parser would reject in our cards."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in ALLOWED_TAGS, tag
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack[-1] == tag, (self.stack, tag)
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        assert "<" not in data and ">" not in data
        self.text.append(data)


def assert_valid_html(text: str) -> None:
    parser = TelegramHtml()
    parser.feed(text)
    parser.close()
    assert parser.stack == []
    for m in re.finditer("&", text):
        assert ENTITY.match(text, m.start()), text[m.start() : m.start() + 10]


# basics


def test_no_send_button_when_blocked(view: CardView) -> None:
    view.can_send = False
    assert "Отправить" not in buttons(render_card(view))


def test_customer_text_is_escaped(view: CardView) -> None:
    view.messages = ["<b>x</b>"]
    assert "&lt;b&gt;" in render_card(view)[0]


def test_long_card_fits(view: CardView) -> None:
    view.investigation = ["x" * 5000]
    assert len(render_card(view)[0]) <= 4096


def test_card_shows_missing_data(view: CardView) -> None:
    view.unavailable = {"panel"}
    assert "panel" in render_card(view)[0]


# buttons


def test_buttons_of_a_sendable_draft(view: CardView) -> None:
    rendered = render_card(view)
    assert buttons(rendered) == ["Отправить", "Исправить", "Отвечу сам"]
    rev = draft_rev(view.messages)
    assert callback_data(rendered) == [f"send:12:{rev}", "fix:12", "self:12"]


def test_draft_rev_names_the_templates() -> None:
    assert draft_rev(["a", "b"]) == hashlib.sha256(b"a\n\x1eb").hexdigest()[:8]
    assert draft_rev(["a", "b"]) != draft_rev(["a\n", "b"]) != draft_rev(["ab"])
    assert draft_rev(["{{subscription_link}}"]) != draft_rev(["[ссылка подписки клиента]"])


def test_new_chat_gets_not_customer_button(view: CardView) -> None:
    view.is_new_chat = True
    rendered = render_card(view)
    assert "Не клиент" in buttons(rendered) and "nc:12" in callback_data(rendered)


def test_kb_suggestion_gets_its_button(kb_view: CardView) -> None:
    rendered = render_card(kb_view)
    assert "Принять правку базы" in buttons(rendered) and "kb:12" in callback_data(rendered)
    assert "devices.md" in rendered[0]


def test_accepted_suggestion_has_no_button(kb_view: CardView) -> None:
    kb_view.kb_accepted = True
    rendered = render_card(kb_view)
    assert "Принять правку базы" not in buttons(rendered) and "devices.md" in rendered[0]


def test_callback_data_fits_telegram_limit(view: CardView) -> None:
    view.case_id = 2**63 - 1
    view.is_new_chat = True
    view.kb_suggestion = KbSuggestion(file="a.md", text="t")
    for data in callback_data(render_card(view)):
        assert len(data.encode()) < 64


def test_drafting_card_offers_only_dismiss(view: CardView) -> None:
    view.status = CaseStatus.DRAFTING
    view.can_send = False
    view.is_new_chat = True
    view.status_line = "перерабатываю черновик по замечанию"
    assert buttons(render_card(view)) == ["Отвечу сам"]


def test_collecting_card_offers_closing(view: CardView) -> None:
    view.status = CaseStatus.COLLECTING
    view.can_send = False
    view.is_new_chat = True
    view.status_line = "клиент дописал, обновляю черновик"
    assert buttons(render_card(view)) == ["Отвечу сам", "Не клиент"]


@pytest.mark.parametrize(
    ("status", "line", "title"),
    [
        (CaseStatus.SENT, "отправлено", "ушло клиенту"),
        (CaseStatus.DISMISSED, "отвечу сам", "черновик, не отправлен"),
        (CaseStatus.OWNER_REPLIED, "ответили вручную", "черновик, не отправлен"),
    ],
)
def test_closed_card_folds_the_draft_and_check(
    view: CardView, status: CaseStatus, line: str, title: str
) -> None:
    view.status, view.status_line, view.can_send = status, line, False
    text, keyboard = render_card(view)
    assert keyboard.inline_keyboard == []
    head, folded = text.split("\n", 1)
    assert line in head and view.ref in head
    assert folded.startswith("<blockquote expandable>") and folded.endswith("</blockquote>")
    assert title in folded
    assert folded.index(view.messages[0]) < folded.index(view.investigation[0])
    assert "Отправить" not in text and view.status_line not in folded
    assert_valid_html(text)


def test_closed_card_numbers_the_parts(view: CardView) -> None:
    view.status, view.can_send = CaseStatus.SENT, False
    view.messages = ["добрый вечер", "скиньте ссылку"]
    text, _ = render_card(view)
    assert "1/2" in text and "2/2" in text
    assert_valid_html(text)


def test_closed_card_without_a_draft_is_one_line(view: CardView) -> None:
    view.status, view.can_send = CaseStatus.OWNER_REPLIED, False
    view.messages, view.investigation = [], []
    text, _ = render_card(view)
    assert "\n" not in text and "ответили вручную" in text


def test_not_customer_card_is_one_line(view: CardView) -> None:
    view.status, view.can_send = CaseStatus.NOT_CUSTOMER, False
    text, keyboard = render_card(view)
    assert "\n" not in text and "не клиент" in text and view.messages[0] not in text
    assert keyboard.inline_keyboard == []


def test_long_closed_card_fits(view: CardView) -> None:
    view.status, view.can_send = CaseStatus.SENT, False
    view.messages = ["д" * 3000, "е" * 3000]
    view.investigation = ["п" * 2000]
    text, _ = render_card(view)
    assert tg_len(text) <= CARD_LIMIT
    assert_valid_html(text)


@pytest.mark.parametrize("status", [CaseStatus.DISMISSED, CaseStatus.OWNER_REPLIED])
def test_closed_card_offers_a_draft_when_it_can(view: CardView, status: CaseStatus) -> None:
    view.status, view.can_send, view.can_answer = status, False, True
    rendered = render_card(view)
    assert buttons(rendered) == ["Всё же ответить"] and callback_data(rendered) == ["ans:12"]
    view.is_new_chat = True
    assert buttons(render_card(view)) == ["Всё же ответить", "Не клиент"]


@pytest.mark.parametrize(
    "status", [CaseStatus.SENT, CaseStatus.DISMISSED, CaseStatus.OWNER_REPLIED]
)
def test_closed_card_of_a_new_chat_keeps_not_customer(view: CardView, status: CaseStatus) -> None:
    view.status, view.can_send, view.is_new_chat = status, False, True
    rendered = render_card(view)
    assert buttons(rendered) == ["Не клиент"] and callback_data(rendered) == ["nc:12"]


def test_not_customer_card_of_a_new_chat_has_no_buttons(view: CardView) -> None:
    view.status, view.can_send, view.is_new_chat = CaseStatus.NOT_CUSTOMER, False, True
    assert render_card(view)[1].inline_keyboard == []


# layout


def test_several_messages_are_numbered(view: CardView) -> None:
    view.messages = ["первое", "второе"]
    text = render_card(view)[0]
    assert "1/2" in text and "2/2" in text
    assert text.index("первое") < text.index("второе")


def test_single_message_is_not_numbered(view: CardView) -> None:
    assert "1/1" not in render_card(view)[0]


def test_placeholder_shows_as_customer_link(view: CardView) -> None:
    view.messages = ["ваша ссылка: {{subscription_link}}"]
    text = render_card(view)[0]
    assert "[ссылка подписки клиента]" in text and "{{subscription_link}}" not in text


def test_block_and_warn_are_marked_distinctly(blocked_view: CardView) -> None:
    text = render_card(blocked_view)[0]
    block_line = next(line for line in text.splitlines() if "evil.example" in line)
    warn_line = next(line for line in text.splitlines() if "чужая подписка" in line)
    assert "блок" in block_line and "блок" not in warn_line


def test_warnings_come_before_investigation_and_draft(blocked_view: CardView) -> None:
    blocked_view.suspected_injection = True
    blocked_view.failure = "internal_error:RuntimeError"
    blocked_view.needs_owner_action = "добавьте слот"
    text = render_card(blocked_view)[0]
    order = [
        "нет данных: bot, panel",
        "evil.example",
        "internal_error",
        "нужно ваше действие:",
        "аккаунт найден",
        "Переподключитесь",
    ]
    positions = [text.index(s) for s in order]
    assert positions == sorted(positions)
    assert "инъекц" in text[: positions[1]]


def test_header_has_channel_ref_and_status(view: CardView) -> None:
    view.status_line = "отправлено 2 из 3: flood"
    first, second = render_card(view)[0].splitlines()[:2]
    assert "Telegram" in first and "a1b2c3" in first and "ждёт решения" in first
    assert "отправлено 2 из 3: flood" in second


def test_card_renders_as_valid_html(blocked_view: CardView) -> None:
    blocked_view.needs_owner_action = "x"
    blocked_view.failure = "y"
    blocked_view.status_line = "z"
    blocked_view.kb_suggestion = KbSuggestion(file="f.md", text="t")
    blocked_view.messages = ["a", "b"]
    assert_valid_html(render_card(blocked_view)[0])


EVIL = 'a<i>&"b'
EVIL_ESCAPED = "a&lt;i&gt;&amp;&quot;b"


def _set(view: CardView, field: str) -> CardView:
    if field == "investigation":
        return replace(view, investigation=[EVIL])
    if field == "messages":
        return replace(view, messages=[EVIL])
    if field == "finding":
        return replace(view, findings=[Finding("r", Severity.WARN, EVIL)])
    if field == "unavailable":
        return replace(view, unavailable={EVIL})
    if field == "kb_file":
        return replace(view, kb_suggestion=KbSuggestion(file=EVIL, text="t"))
    if field == "kb_text":
        return replace(view, kb_suggestion=KbSuggestion(file="f.md", text=EVIL))
    changed = replace(view)
    setattr(changed, field, EVIL)
    return changed


@pytest.mark.parametrize(
    "field",
    [
        "ref",
        "investigation",
        "messages",
        "finding",
        "needs_owner_action",
        "unavailable",
        "failure",
        "status_line",
        "kb_file",
        "kb_text",
    ],
)
def test_every_dynamic_field_is_escaped(view: CardView, field: str) -> None:
    text = render_card(_set(view, field))[0]
    assert EVIL_ESCAPED in text and EVIL not in text
    assert_valid_html(text)


# trimming


def test_trim_cuts_investigation_first(view: CardView) -> None:
    view.investigation = [f"строка {i} " + "x" * 300 for i in range(30)]
    view.messages = ["короткий ответ", "второй ответ"]
    text = render_card(view)[0]
    assert tg_len(text) <= CARD_LIMIT
    assert "короткий ответ" in text and "второй ответ" in text
    assert "строка 0 " in text and "строка 29 " not in text and "…" in text


@pytest.mark.parametrize("filler", ["&", "<", '"', "x", "😀"])
def test_trim_of_huge_draft_keeps_html_valid(view: CardView, filler: str) -> None:
    view.investigation = [filler * 2000] * 3
    view.messages = [filler * 3000 for _ in range(4)]
    view.needs_owner_action = filler * 2000
    view.findings = [Finding("r", Severity.BLOCK, filler * 1000)]
    view.status_line = filler * 500
    text, keyboard = render_card(view)
    assert tg_len(text) <= CARD_LIMIT
    assert_valid_html(text)
    assert "…" in text and "a1b2c3" in text
    assert "Отправить" not in buttons((text, keyboard)) and "отправка выключена" in text


def test_trim_cuts_other_text_before_the_draft(view: CardView) -> None:
    view.needs_owner_action = "н" * 5000
    view.findings = [Finding("r", Severity.WARN, "д" * 2000)]
    view.failure = "f" * 2000
    view.messages = ["а" * 1500, "б" * 1500]
    rendered = render_card(view)
    assert tg_len(rendered[0]) <= CARD_LIMIT
    assert "а" * 1500 in rendered[0] and "б" * 1500 in rendered[0]
    assert "Отправить" in buttons(rendered) and "отправка выключена" not in rendered[0]


def test_many_findings_are_capped(view: CardView) -> None:
    view.findings = [Finding("r", Severity.WARN, f"находка {i}") for i in range(600)]
    text = render_card(view)[0]
    assert tg_len(text) <= CARD_LIMIT
    assert_valid_html(text)
    assert "находка 9" in text and "находка 10" not in text and "и ещё 590" in text
    assert view.messages[0] in text


def test_short_card_is_not_trimmed(view: CardView) -> None:
    assert "…" not in render_card(view)[0]


@pytest.mark.parametrize("status", [CaseStatus.AWAITING_OWNER, CaseStatus.SENT])
def test_a_first_not_customer_tap_turns_the_button_into_a_confirmation(
    view: CardView, status: CaseStatus
) -> None:
    view.status, view.is_new_chat, view.confirm_not_customer = status, True, True
    rendered = render_card(view)
    assert "Не клиент" not in buttons(rendered) and "Точно удалить?" in buttons(rendered)
    assert "nc2:12" in callback_data(rendered) and "nc:12" not in callback_data(rendered)


def test_gated_card_offers_a_draft_past_the_filter(view: CardView) -> None:
    gated = replace(
        view,
        messages=[],
        investigation=["фильтр нового чата: личная переписка"],
        can_send=False,
        is_new_chat=True,
        gated=True,
        status_line="похоже, не вопрос по VPN: черновик не писался",
    )
    rendered = render_card(gated)
    assert buttons(rendered) == ["Всё же ответить", "Исправить", "Отвечу сам", "Не клиент"]
    assert callback_data(rendered) == ["ans:12", "fix:12", "self:12", "nc:12"]
    text, _ = rendered
    assert "черновика нет" in text and "личная переписка" in text


def test_gated_card_closed_has_no_answer_button(view: CardView) -> None:
    closed = replace(view, gated=True, is_new_chat=True, status=CaseStatus.DISMISSED)
    assert "Всё же ответить" not in buttons(render_card(closed))


CHAT = "https://t.me/example_user"


def chat_buttons(rendered: tuple[str, object]) -> list[tuple[str, str | None]]:
    keyboard = rendered[1].inline_keyboard  # type: ignore[attr-defined]
    return [(b.text, b.url) for row in keyboard for b in row if b.url]


def test_an_open_card_ends_with_the_chat_button(view: CardView) -> None:
    rendered = render_card(replace(view, chat_url=CHAT))
    assert rendered[1].inline_keyboard[-1][0].url == CHAT
    assert chat_buttons(rendered) == [("Открыть чат", CHAT)]


def test_a_folded_card_keeps_the_chat_button(view: CardView) -> None:
    closed = replace(view, status=CaseStatus.SENT, chat_url=CHAT)
    assert chat_buttons(render_card(closed)) == [("Открыть чат", CHAT)]
    answer = replace(view, status=CaseStatus.OWNER_REPLIED, can_answer=True, chat_url=CHAT)
    assert buttons(render_card(answer)) == ["Всё же ответить", "Открыть чат"]


def test_no_chat_button_without_a_link_or_for_not_customer(view: CardView) -> None:
    assert chat_buttons(render_card(view)) == []
    gone = replace(view, status=CaseStatus.NOT_CUSTOMER, chat_url=CHAT)
    assert chat_buttons(render_card(gone)) == []
