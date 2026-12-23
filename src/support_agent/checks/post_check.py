import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit

from support_agent.pii import EMAIL, HANDLE
from support_agent.tools.base import CaseContext

ALLOWED_HOSTS = frozenset({"acmevpn.example", "www.acmevpn.example", "cabinet.acmevpn.example"})
BOT_NAME = "acme_vpn_demo_bot"
SUBSCRIPTION_PLACEHOLDER = "{{subscription_link}}"
# TLD-shaped file extensions that appear in install instructions.
_FILE_EXTENSIONS = frozenset(
    "exe apk ipa dmg msi pkg deb rpm zip json txt conf cfg yaml yml png jpg jpeg gif pdf log "
    "ovpn plist mobileconfig".split()
)

MAX_MESSAGE_LEN = 20_000
_INVISIBLE = dict.fromkeys([*range(0x200B, 0x2010), 0x2060, 0xFEFF, *range(0x202A, 0x202F)])

_SCHEME_URL = re.compile(r"(?i)(?<![\w+.-])[a-z][a-z0-9+.-]*://\S+")
_BARE_DOMAIN = re.compile(
    r"(?<![\w@.-])(?i:(?:[^\W_](?:[\w-]*[^\W_])?\.)+"
    r"(?:[a-z]{2,}|xn--[a-z0-9-]+|рф|рус|срб|бел|укр|мкд|орг|ком|онлайн|сайт|москва|дети))(?![\w@-])"
    r"(?::\d+)?(?:[/?#](?:\S*[\w/=&%-])?)?"
)
_LONG_NUMBER = re.compile(r"\d{6,}")
_PLACEHOLDER = re.compile(r"\{\{[^{}]{0,200}\}\}")
_MASK_TOKEN = re.compile(r"(?i)\[(?:phone|email|username)\]")
_NUMBER = r"(?:\d{1,3}(?:[ ,.]\d{3})+(?!\d)|\d+(?:[.,]\d+)*)(?:[.,]\d{1,2}(?!\d))?"
_SUFFIX_CURRENCY = r"(?:₽|\$|€|руб(?:лей|ля|ль)?\.?(?!\w)|р\.?(?!\w))"
_AMOUNT = re.compile(
    rf"(?<![\d.,])(?:(?P<pre>[$€])\s?(?P<n1>{_NUMBER})|(?P<n2>{_NUMBER})\s?(?P<cur>{_SUFFIX_CURRENCY}))",
    re.IGNORECASE,
)
_GROUPED = re.compile(r"(?P<i>\d{1,3}(?:[ ,.]\d{3})+)(?:[.,](?P<d>\d{1,2}))?")
_PLAIN = re.compile(r"(?P<i>\d+)(?:[.,](?P<d>\d{1,2}))?")
_TRAILING = ".,;:!?)]}»\"'"


class Severity(StrEnum):
    BLOCK = "block"
    WARN = "warn"


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: Severity
    detail: str


def _blank(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub(lambda m: " " * len(m.group()), text)


def _link_allowed(raw: str) -> bool:
    try:
        parts = urlsplit(raw if "://" in raw else f"//{raw}")
        host = (parts.hostname or "").rstrip(".").casefold()
        if parts.scheme not in ("", "http", "https") or parts.username or parts.password:
            return False
        if host in ALLOWED_HOSTS:
            return True
        return (
            host == "t.me"
            and parts.path.lower() == f"/{BOT_NAME}"
            and (not parts.query or parts.query.startswith("start="))
        )
    except ValueError:
        return False


def _is_file_name(raw: str) -> bool:
    host = re.split(r"[/?#:]", raw, maxsplit=1)[0]
    return raw == host and host.rsplit(".", 1)[-1].lower() in _FILE_EXTENSIONS


def _known_amount(token: str, known: set[int]) -> bool:
    m = _GROUPED.fullmatch(token) or _PLAIN.fullmatch(token)
    if m is None or (m["d"] and int(m["d"]) != 0):
        return False
    return int(re.sub(r"[ ,.]", "", m["i"])) in known


def _check_message(text: str, ctx: CaseContext, kb_amounts: set[int]) -> list[tuple[int, Finding]]:
    found: list[tuple[int, Finding]] = []

    def add(pos: int, rule: str, severity: Severity, detail: str) -> None:
        found.append((pos, Finding(rule, severity, detail)))

    scan = text
    for m in _PLACEHOLDER.finditer(text):
        token = m.group()
        if token != SUBSCRIPTION_PLACEHOLDER:
            add(
                m.start(),
                "unfilled_placeholder",
                Severity.BLOCK,
                f"Незаполненный плейсхолдер {token}",
            )
        elif ctx.link_id is None or not ctx.is_own_subscription:
            add(
                m.start(),
                "unfilled_placeholder",
                Severity.BLOCK,
                f"{token} без подписки отправителя: ссылку подставить нельзя",
            )
    scan = _blank(scan, _PLACEHOLDER)
    for m in _MASK_TOKEN.finditer(scan):
        add(
            m.start(),
            "unfilled_placeholder",
            Severity.BLOCK,
            f"Маска {m.group()} попадёт клиенту буквально",
        )

    known = ctx.known_amounts | kb_amounts
    for m in _AMOUNT.finditer(scan):
        if not _known_amount(m["n1"] or m["n2"], known):
            add(
                m.start(),
                "amount",
                Severity.WARN,
                f"Сумма {m.group()} не подтверждена данными клиента и базой знаний",
            )

    for m in _SCHEME_URL.finditer(scan):
        url = m.group().rstrip(_TRAILING)
        if not _link_allowed(url):
            add(m.start(), "link", Severity.WARN, f"Ссылка вне списка разрешённых: {url}")
    scan = _blank(scan, _SCHEME_URL)

    owner_hits: list[str] = []
    for value in sorted(ctx.owner_only_values):
        if len(value) < 2:
            continue
        hit = re.search(re.escape(value), text, re.IGNORECASE)
        if hit:
            owner_hits.append(value.lower())
            add(
                hit.start(),
                "foreign_value",
                Severity.BLOCK,
                f"В тексте данные владельца подписки: {value}",
            )

    def covered(fragment: str) -> bool:
        low = fragment.lower()
        return any(low in v or v in low for v in owner_hits)

    for m in EMAIL.finditer(scan):
        if not covered(m.group()):
            add(m.start(), "foreign_value", Severity.BLOCK, f"В тексте email: {m.group()}")
    scan = _blank(scan, EMAIL)

    for m in _BARE_DOMAIN.finditer(scan):
        raw = m.group().rstrip(_TRAILING)
        if _is_file_name(raw):
            continue
        if not _link_allowed(raw):
            add(m.start(), "link", Severity.WARN, f"Ссылка вне списка разрешённых: {raw}")
    scan = _blank(scan, _BARE_DOMAIN)

    for m in HANDLE.finditer(scan):
        if m.group().lower() != f"@{BOT_NAME}":
            add(m.start(), "link", Severity.WARN, f"Упоминание вне списка разрешённых: {m.group()}")

    for m in _LONG_NUMBER.finditer(scan):
        if not covered(m.group()):
            add(m.start(), "foreign_value", Severity.BLOCK, f"В тексте длинное число: {m.group()}")
    return found


def check_draft(messages: list[str], ctx: CaseContext, kb_amounts: set[int]) -> list[Finding]:
    findings: list[Finding] = []
    if ctx.foreign_lookup:
        findings.append(
            Finding(
                "foreign_subscription",
                Severity.WARN,
                "В деле чужая подписка: проверьте, что черновик ничего о ней не раскрывает",
            )
        )
    for index, raw in enumerate(messages, start=1):
        prefix = f"Сообщение {index}: " if len(messages) > 1 else ""
        if len(raw) > MAX_MESSAGE_LEN:
            findings.append(
                Finding(
                    "too_long",
                    Severity.BLOCK,
                    f"{prefix}Текст длиннее {MAX_MESSAGE_LEN} символов, проверить нельзя",
                )
            )
            continue
        text = unicodedata.normalize("NFKC", raw).translate(_INVISIBLE)
        for _, f in sorted(_check_message(text, ctx, kb_amounts), key=lambda item: item[0]):
            findings.append(Finding(f.rule, f.severity, prefix + f.detail))
    return findings
