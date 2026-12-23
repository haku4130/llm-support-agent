import unicodedata

NOISE = frozenset({"спасибо", "ок", "окей", "понял", "хорошо", "👍"})
STICKER = "[стикер]"
# Variation selector and skin tones, so 👍🏻 counts as 👍.
_MODIFIERS = dict.fromkeys([0xFE0F, *range(0x1F3FB, 0x1F400)])


def _normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е").translate(_MODIFIERS)
    return "".join(
        ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def is_noise(text: str, has_attachment: bool) -> bool:
    if has_attachment:
        return False
    stripped = text.strip()
    if not stripped or stripped.casefold() == STICKER:
        return True
    return _normalize(stripped) in NOISE
