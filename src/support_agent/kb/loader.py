"""Static knowledge for the cached system prompt: markdown files from one directory."""

import hashlib
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

_NUMBER = r"\d{1,3}(?:[ \u00a0]\d{3})+|\d+(?:[.,]\d+)?"
_AMOUNT = re.compile(
    rf"(?:(?P<pre>{_NUMBER})\s*(?:₽|руб|р(?![а-яё])|\$|€))|(?:[$€]\s*(?P<post>{_NUMBER}))",
    re.IGNORECASE,
)


def _whole(number: str) -> int:
    value = Decimal(re.sub(r"[ \u00a0]", "", number).replace(",", "."))
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_UP))


class KnowledgeBase:
    def __init__(self) -> None:
        self._dir: Path | None = None
        self._text = ""
        self.version = ""

    def load(self, dir: Path) -> None:
        self._dir = dir
        self._set(self._read(dir))

    def render(self) -> str:
        return self._text

    def amounts(self) -> set[int]:
        return {_whole(m["pre"] or m["post"]) for m in _AMOUNT.finditer(self._text)}

    def reload_if_changed(self) -> bool:
        if self._dir is None:
            raise RuntimeError("KnowledgeBase.load() was not called")
        old = self.version
        self._set(self._read(self._dir))
        return self.version != old

    def _set(self, text: str) -> None:
        self._text = text
        self.version = hashlib.sha256(text.encode()).hexdigest()

    @staticmethod
    def _read(dir: Path) -> str:
        if not dir.exists():
            raise FileNotFoundError(f"KB directory not found: {dir}")
        if not dir.is_dir():
            raise NotADirectoryError(f"KB path is not a directory: {dir}")
        # Sorted by name so the rendered prompt, and its cache, stay stable.
        files = sorted((p for p in dir.glob("*.md") if p.is_file()), key=lambda p: p.name)
        return "\n\n".join(
            f'<kb_file name="{p.name}">\n{p.read_text(encoding="utf-8").strip()}\n</kb_file>'
            for p in files
        )
