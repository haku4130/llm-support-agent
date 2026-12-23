import re
from pathlib import Path

import pytest

from support_agent.kb.loader import KnowledgeBase

REPO_KB = Path(__file__).resolve().parents[1] / "kb"
REPO_FILES = ["buying.md", "devices.md", "failure-patterns.md", "platforms.md", "policies.md"]


@pytest.fixture
def tmp_kb(tmp_path: Path) -> Path:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "devices.md").write_text("# Устройства\n\nслоты\n", encoding="utf-8")
    (kb / "buying.md").write_text("# Покупка\n\nбот\n", encoding="utf-8")
    return kb


def loaded(path: Path) -> KnowledgeBase:
    kb = KnowledgeBase()
    kb.load(path)
    return kb


def test_render_is_stable(tmp_kb: Path) -> None:
    kb = loaded(tmp_kb)
    first = kb.render()
    kb.load(tmp_kb)
    assert kb.render() == first
    assert loaded(tmp_kb).version == kb.version


def test_render_sorts_files_and_names_them(tmp_kb: Path) -> None:
    text = loaded(tmp_kb).render()
    assert text.index('name="buying.md"') < text.index('name="devices.md"')
    assert text.index("# Покупка") < text.index("# Устройства")


def test_render_takes_only_md_directly_in_dir(tmp_kb: Path) -> None:
    (tmp_kb / "notes.txt").write_text("not kb", encoding="utf-8")
    (tmp_kb / "sub").mkdir()
    (tmp_kb / "sub" / "nested.md").write_text("nested", encoding="utf-8")
    text = loaded(tmp_kb).render()
    assert "not kb" not in text
    assert "nested" not in text


def test_reload_detects_change(tmp_kb: Path) -> None:
    kb = loaded(tmp_kb)
    old = kb.version
    (tmp_kb / "devices.md").write_text("new", encoding="utf-8")
    assert kb.reload_if_changed() is True
    assert kb.version != old
    assert "new" in kb.render()


def test_reload_without_change_is_false(tmp_kb: Path) -> None:
    kb = loaded(tmp_kb)
    assert kb.reload_if_changed() is False


def test_reload_sees_added_and_removed_files(tmp_kb: Path) -> None:
    kb = loaded(tmp_kb)
    (tmp_kb / "policies.md").write_text("# Правила", encoding="utf-8")
    assert kb.reload_if_changed() is True
    assert 'name="policies.md"' in kb.render()
    (tmp_kb / "buying.md").unlink()
    assert kb.reload_if_changed() is True
    assert 'name="buying.md"' not in kb.render()


def test_load_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        KnowledgeBase().load(tmp_path / "absent")


def test_load_file_instead_of_dir_raises(tmp_kb: Path) -> None:
    with pytest.raises(NotADirectoryError):
        KnowledgeBase().load(tmp_kb / "devices.md")


def test_reload_after_dir_removed_raises(tmp_kb: Path) -> None:
    kb = loaded(tmp_kb)
    for p in tmp_kb.iterdir():
        p.unlink()
    tmp_kb.rmdir()
    with pytest.raises(FileNotFoundError):
        kb.reload_if_changed()


def test_reload_before_load_raises() -> None:
    with pytest.raises(RuntimeError):
        KnowledgeBase().reload_if_changed()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("стоит 900 ₽ в год", {900}),
        ("доплата 45₽ и 1000 руб.", {45, 1000}),
        ("1 500 рублей", {1500}),
        ("2 000 ₽", {2000}),
        ("всего 99р, потом 300 р.", {99, 300}),
        ("$5 или 7 $, или 9€", {5, 7, 9}),
        ("45,50 ₽", {46}),
        ("3 устройства, 30 дней, 5 раз", set()),
    ],
)
def test_amounts(tmp_kb: Path, text: str, expected: set[int]) -> None:
    (tmp_kb / "devices.md").write_text(text, encoding="utf-8")
    assert loaded(tmp_kb).amounts() == expected


def test_repo_kb_has_no_prices() -> None:
    kb = loaded(REPO_KB)
    assert not re.search(r"\d+\s*(₽|руб)", kb.render())
    assert kb.amounts() == set()


def test_repo_kb_files() -> None:
    assert sorted(p.name for p in REPO_KB.glob("*.md")) == REPO_FILES
    for name in REPO_FILES:
        lines = (REPO_KB / name).read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("# "), name
        assert len(lines) <= 150, name


def test_repo_kb_has_no_ips() -> None:
    assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", loaded(REPO_KB).render())
