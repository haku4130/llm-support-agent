"""The owner's card: Telegram HTML text and buttons. All card layout lives here."""

import hashlib
import hmac
import html
from dataclasses import dataclass

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from support_agent.agent.schema import KbSuggestion
from support_agent.checks.post_check import SUBSCRIPTION_PLACEHOLDER, Finding, Severity
from support_agent.db.models import OPEN_STATUSES
from support_agent.domain import CaseStatus, Channel

CARD_LIMIT = 4096
ELLIPSIS = "…"
LINK_SHOWN = "[ссылка подписки клиента]"
# The answer to a tap on a card that no longer matches its case.
STALE_CARD = "карточка устарела, обновляю"

SEND, FIX, SELF, NOT_CUSTOMER, KB = "send", "fix", "self", "nc", "kb"
# Всё же ответить: a draft past the new-chat filter, or after the owner's own reply.
ANSWER = "ans"
# The second Не клиент tap: only it deletes.
NOT_CUSTOMER_CONFIRM = "nc2"
ACTIONS = frozenset({SEND, FIX, SELF, NOT_CUSTOMER, NOT_CUSTOMER_CONFIRM, KB, ANSWER})

CHANNEL_LABELS = {Channel.TELEGRAM_DM: "Telegram ЛС"}
STATUS_LABELS = {
    CaseStatus.COLLECTING: "клиент пишет",
    CaseStatus.DRAFTING: "готовлю черновик",
    CaseStatus.AWAITING_OWNER: "ждёт решения",
    CaseStatus.SENT: "отправлено",
    CaseStatus.OWNER_REPLIED: "ответили вручную",
    CaseStatus.DISMISSED: "отвечу сам",
    CaseStatus.NOT_CUSTOMER: "не клиент",
    CaseStatus.SUPERSEDED: "клиент написал снова, ответ в новой карточке",
}
MAX_FINDINGS = 10
BLOCK_MARK = "<b>[блок]</b> "
WARN_MARK = "<b>[внимание]</b> "


@dataclass
class CardView:
    ref: str
    channel: Channel
    investigation: list[str]
    messages: list[str]
    findings: list[Finding]
    needs_owner_action: str | None
    suspected_injection: bool
    unavailable: set[str]
    failure: str | None
    status_line: str | None
    can_send: bool
    is_new_chat: bool
    kb_suggestion: KbSuggestion | None
    case_id: int
    status: CaseStatus
    kb_accepted: bool = False
    # A first Не клиент tap: the button asks to confirm.
    confirm_not_customer: bool = False
    # The new-chat filter stopped the draft.
    gated: bool = False
    # A closed card that can still get a draft: Всё же ответить.
    can_answer: bool = False
    # Opens the customer's chat: Открыть чат.
    chat_url: str | None = None


def case_ref(thread_id: str, key: bytes) -> str:
    """Short masked customer reference: the thread id never reaches the card."""
    return hmac.new(key, thread_id.encode(), hashlib.sha256).hexdigest()[:6]


def draft_rev(messages: list[str]) -> str:
    """Names the draft the owner saw; the send button carries it."""
    return hashlib.sha256("\n\x1e".join(messages).encode()).hexdigest()[:8]


def escape(text: str) -> str:
    return html.escape(text, quote=False).replace('"', "&quot;")


def tg_len(text: str) -> int:
    """Length as Telegram counts it, in UTF-16 code units."""
    return len(text.encode("utf-16-le")) // 2


@dataclass
class _Seg:
    """Literal markup around one dynamic text; only `text` is ever cut, so tags stay whole."""

    before: str = ""
    text: str = ""
    after: str = ""
    kind: str = ""


def _join(segs: list[_Seg]) -> str:
    return "".join(s.before + escape(s.text) + s.after for s in segs)


def _header(view: CardView) -> list[_Seg]:
    return [
        _Seg("<b>", CHANNEL_LABELS.get(view.channel, str(view.channel)), "</b> · <code>", "fixed"),
        _Seg("", view.ref, "</code> · ", "fixed"),
        _Seg("", STATUS_LABELS[view.status], kind="fixed"),
    ]


def _layout(view: CardView, keep: int, draft_cut: bool) -> list[_Seg]:
    segs = _header(view)
    if view.status_line:
        segs.append(_Seg("\n<i>", view.status_line, "</i>"))

    warnings: list[_Seg] = []
    if view.suspected_injection:
        warnings.append(_Seg(WARN_MARK, "возможна инъекция: клиент пытается управлять ассистентом"))
    if view.unavailable:
        warnings.append(_Seg(WARN_MARK, "нет данных: " + ", ".join(sorted(view.unavailable))))
    findings = sorted(view.findings, key=lambda f: f.severity is not Severity.BLOCK)
    for f in findings[:MAX_FINDINGS]:
        mark = BLOCK_MARK if f.severity is Severity.BLOCK else WARN_MARK
        warnings.append(_Seg(mark, f.detail))
    if len(findings) > MAX_FINDINGS:
        warnings.append(_Seg("", f"и ещё {len(findings) - MAX_FINDINGS}", kind="fixed"))
    if view.failure:
        warnings.append(_Seg(BLOCK_MARK + "черновик не готов: <code>", view.failure, "</code>"))
    for i, w in enumerate(warnings):
        w.before = ("\n\n" if i == 0 else "\n") + w.before
    segs += warnings

    if view.needs_owner_action:
        segs.append(_Seg("\n\n<b>нужно ваше действие:</b> ", view.needs_owner_action))

    if view.investigation:
        segs.append(_Seg("\n\n<b>проверка</b>"))
        segs += [_Seg("\n• ", line, kind="inv") for line in view.investigation[:keep]]
        if keep < len(view.investigation):
            segs.append(_Seg("\n• " + ELLIPSIS))

    title = "\n\n<b>черновик</b>"
    if draft_cut:
        title += " <i>(не поместился в карточку, отправка выключена)</i>"
    segs.append(_Seg(title))
    if not view.messages:
        segs.append(_Seg("\n<i>черновика нет</i>"))
    n = len(view.messages)
    for i, m in enumerate(view.messages, start=1):
        number = f"\n<b>{i}/{n}</b>" if n > 1 else ""
        text = m.replace(SUBSCRIPTION_PLACEHOLDER, LINK_SHOWN)
        segs.append(_Seg(number + "\n<blockquote>", text, "</blockquote>", kind="msg"))

    if view.kb_suggestion is not None:
        segs.append(_Seg("\n\n<b>правка базы</b> <code>", view.kb_suggestion.file, "</code>"))
        segs.append(_Seg("\n<blockquote>", view.kb_suggestion.text, "</blockquote>"))
    return segs


def _cut(text: str, units: int) -> str:
    """Drops at least `units` escaped UTF-16 units from the end, then adds the ellipsis."""
    dropped = 0
    end = len(text)
    while end > 0 and dropped < units:
        end -= 1
        dropped += tg_len(escape(text[end]))
    return text[:end] + ELLIPSIS


def _shrink(segs: list[_Seg], *, draft: bool) -> None:
    """Cuts the longest text of the draft, or of everything else, until the card fits."""
    over = tg_len(_join(segs)) - CARD_LIMIT
    while over > 0:
        pool = [
            s
            for s in segs
            if s.kind != "fixed" and (s.kind == "msg") == draft and s.text not in ("", ELLIPSIS)
        ]
        if not pool:
            return
        seg = max(pool, key=lambda s: tg_len(escape(s.text)))
        seg.text = _cut(seg.text, over + tg_len(ELLIPSIS))
        over = tg_len(_join(segs)) - CARD_LIMIT


def _fit(view: CardView) -> tuple[str, bool]:
    """Investigation lines go first, then other long texts, the draft last. A cut draft can't
    be sent: the owner would approve text they haven't seen."""
    for draft_cut in (False, True):
        keep = len(view.investigation)
        segs = _layout(view, keep, draft_cut)
        while keep > 0 and tg_len(_join(segs)) > CARD_LIMIT:
            keep -= 1
            segs = _layout(view, keep, draft_cut)
        _shrink(segs, draft=False)
        if not draft_cut and tg_len(_join(segs)) <= CARD_LIMIT:
            return _join(segs), False
    _shrink(segs, draft=True)
    return _join(segs), True


def _button(text: str, action: str, case_id: int, rev: str | None = None) -> InlineKeyboardButton:
    data = f"{action}:{case_id}" if rev is None else f"{action}:{case_id}:{rev}"
    return InlineKeyboardButton(text=text, callback_data=data)


def _not_customer(view: CardView) -> InlineKeyboardButton:
    if view.confirm_not_customer:
        return _button("Точно удалить?", NOT_CUSTOMER_CONFIRM, view.case_id)
    return _button("Не клиент", NOT_CUSTOMER, view.case_id)


def _chat_row(view: CardView) -> list[list[InlineKeyboardButton]]:
    if view.chat_url is None or view.status is CaseStatus.NOT_CUSTOMER:
        return []
    return [[InlineKeyboardButton(text="Открыть чат", url=view.chat_url)]]


def _keyboard(view: CardView, can_send: bool) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    awaiting = view.status is CaseStatus.AWAITING_OWNER
    if awaiting:
        first = [_button("Исправить", FIX, view.case_id)]
        if view.gated:
            first.insert(0, _button("Всё же ответить", ANSWER, view.case_id))
        if can_send:
            first.insert(0, _button("Отправить", SEND, view.case_id, draft_rev(view.messages)))
        rows.append(first)
    second = [_button("Отвечу сам", SELF, view.case_id)]
    # Not mid-draft: the running draft would write its trace again after the deletion.
    if view.is_new_chat and view.status is not CaseStatus.DRAFTING:
        second.append(_not_customer(view))
    rows.append(second)
    if awaiting and view.kb_suggestion is not None and not view.kb_accepted:
        rows.append([_button("Принять правку базы", KB, view.case_id)])
    return InlineKeyboardMarkup(inline_keyboard=rows + _chat_row(view))


def _folded(view: CardView) -> list[_Seg]:
    """A closed card: the header, then the draft and the check in a quote Telegram shows
    folded. Не клиент keeps one line: its chat's data is deleted."""
    segs = _header(view)
    if view.status is CaseStatus.NOT_CUSTOMER or not (view.messages or view.investigation):
        return segs
    title = "ушло клиенту" if view.status is CaseStatus.SENT else "черновик, не отправлен"
    segs.append(_Seg("\n<blockquote expandable><b>", title, "</b>", "fixed"))
    n = len(view.messages)
    for i, m in enumerate(view.messages, start=1):
        number = f"\n<b>{i}/{n}</b> " if n > 1 else "\n"
        segs.append(_Seg(number, m.replace(SUBSCRIPTION_PLACEHOLDER, LINK_SHOWN), kind="msg"))
    if view.investigation:
        segs.append(_Seg("\n\n<b>проверка</b>"))
        segs += [_Seg("\n• ", line, kind="inv") for line in view.investigation]
    segs[-1].after += "</blockquote>"
    _shrink(segs, draft=False)
    _shrink(segs, draft=True)
    return segs


def _closed_keyboard(view: CardView) -> InlineKeyboardMarkup:
    row = []
    if view.can_answer:
        row.append(_button("Всё же ответить", ANSWER, view.case_id))
    if view.is_new_chat and view.status is not CaseStatus.NOT_CUSTOMER:
        row.append(_not_customer(view))
    return InlineKeyboardMarkup(inline_keyboard=([row] if row else []) + _chat_row(view))


def render_card(view: CardView) -> tuple[str, InlineKeyboardMarkup]:
    """HTML for parse_mode=HTML and the buttons. A new chat's closed card keeps «Не клиент»,
    for a chat found out only after the reply."""
    if view.status not in OPEN_STATUSES:
        return _join(_folded(view)), _closed_keyboard(view)
    text, draft_cut = _fit(view)
    return text, _keyboard(view, view.can_send and not draft_cut)
