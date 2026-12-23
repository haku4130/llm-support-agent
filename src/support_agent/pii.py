import re

# Drafts link to the first host; links to any of them are recognised.
DEFAULT_SUBSCRIPTION_HOSTS = ("sub.acmevpn.example", "links.acmevpn.example")
BOT_HANDLE = "@acme_vpn_demo_bot"

_URL_TAIL = r"(?:[/?#](?:\S*[\w/=&%-])?)?"
_LINK_START = r"(?<![\w.@-])"


def _subscription_pattern(hosts: tuple[str, ...]) -> re.Pattern[str]:
    if not hosts:
        raise ValueError("at least one subscription host is needed")
    alts = "|".join(re.escape(h) for h in hosts)
    return re.compile(
        rf"{_LINK_START}(?i:(?:https?://)?(?:www\.)?(?:{alts})(?::\d+)?)/([A-Za-z0-9_-]+){_URL_TAIL}"
    )


_SUBSCRIPTION = _subscription_pattern(DEFAULT_SUBSCRIPTION_HOSTS)


def set_subscription_hosts(hosts: tuple[str, ...]) -> None:
    """Set once at startup from the settings."""
    global _SUBSCRIPTION
    _SUBSCRIPTION = _subscription_pattern(tuple(h.strip().lower() for h in hosts))


_TELEGRAM_LINK = re.compile(
    rf"{_LINK_START}(?i:(?:https?://)?(?:www\.)?(?:t\.me|telegram\.me))/(\w+){_URL_TAIL}"
)
# Shared with the post-check, which finds the same contacts in drafts. The lookbehind keeps a
# long run without a domain linear: a match starts only where a run of local-part chars does.
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
HANDLE = re.compile(r"(?<![\w@])@\w{3,}")
_INTL_PHONE = re.compile(r"(?<!\d)\+\d(?:[\s\-()]*\d){7,14}(?!\d)")
_RU_PHONE = re.compile(
    r"(?<![A-Za-z\d])[78][\s\-]*\(?\d{3}\)?[\s\-]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"
)
_MOBILE_PHONE = re.compile(
    r"(?<![A-Za-z\d])(?<!\d[.,])\(?9\d{2}\)?[\s\-]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"
)


def _mask_handle(m: re.Match[str]) -> str:
    return m.group() if m.group().lower() == BOT_HANDLE else "[username]"


def _mask_telegram_link(m: re.Match[str]) -> str:
    return m.group() if f"@{m.group(1)}".lower() == BOT_HANDLE else "[username]"


def mask_text(text: str) -> str:
    text = _SUBSCRIPTION.sub("{{subscription_link}}", text)
    text = _TELEGRAM_LINK.sub(_mask_telegram_link, text)
    text = EMAIL.sub("[email]", text)
    text = HANDLE.sub(_mask_handle, text)
    text = _INTL_PHONE.sub("[phone]", text)
    text = _RU_PHONE.sub("[phone]", text)
    return _MOBILE_PHONE.sub("[phone]", text)


def extract_subscription_ids(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_SUBSCRIPTION.findall(text)))
