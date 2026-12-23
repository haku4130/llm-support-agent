import pytest

from support_agent.pipeline.noise import is_noise


@pytest.mark.parametrize(
    "t",
    ["спасибо", "ок", "Спасибо!", "👍", "Ок.", "окей", "Понял!", "хорошо)", "СПАСИБО!!!", "👍🏻"],
)
def test_noise(t: str) -> None:
    assert is_noise(t, False)


@pytest.mark.parametrize("t", ["", "  \n", "[стикер]", "[Стикер]"])
def test_sticker_and_empty_are_noise(t: str) -> None:
    assert is_noise(t, False)


def test_screenshot_is_not_noise() -> None:
    assert not is_noise("", True)


def test_thanks_with_screenshot_is_not_noise() -> None:
    assert not is_noise("спасибо", True)


@pytest.mark.parametrize("t", ["спасибо, а как оплатить?", "понял, но не работает", "ок?? нет"])
def test_question_is_not_noise(t: str) -> None:
    assert not is_noise(t, False)


@pytest.mark.parametrize("t", ["окёй", "ОКЁЙ!", "окей"])
def test_yo_is_folded(t: str) -> None:
    assert is_noise(t, False)
