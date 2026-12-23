import time
from collections.abc import Iterator

import pytest

from support_agent.pii import (
    DEFAULT_SUBSCRIPTION_HOSTS,
    extract_subscription_ids,
    mask_text,
    set_subscription_hosts,
)

CASES = [
    ("мой номер +7 (916) 123-45-67", "мой номер [phone]"),
    ("пишите на some.user@example.com", "пишите на [email]"),
    ("это @example_user", "это [username]"),
    ("бот @acme_vpn_demo_bot", "бот @acme_vpn_demo_bot"),
    ("бот @Acme_VPN_Demo_Bot", "бот @Acme_VPN_Demo_Bot"),
    ("ссылка https://links.acmevpn.example/ExAmPlE1", "ссылка {{subscription_link}}"),
    ("ссылка http://links.acmevpn.example/ExAmPlE1.", "ссылка {{subscription_link}}."),
    ("(https://links.acmevpn.example/a-b_c)", "({{subscription_link}})"),
    ("ссылка https://sub.acmevpn.example/ExampleSubId0001", "ссылка {{subscription_link}}"),
    ("SUB.ACMEVPN.EXAMPLE/abc", "{{subscription_link}}"),
    ("оплатил 450 руб 12.10", "оплатил 450 руб 12.10"),
    ("оплатил 12.10.2026 в 14:30", "оплатил 12.10.2026 в 14:30"),
    ("за 1990 руб, 3 устройства, 30 дней", "за 1990 руб, 3 устройства, 30 дней"),
    ("8 (916) 123-45-67", "[phone]"),
    ("89161234567", "[phone]"),
    ("звоните 8-916-123-45-67!", "звоните [phone]!"),
    ("+79161234567", "[phone]"),
    ("+7 916 123 45 67, спасибо", "[phone], спасибо"),
    ("+44 20 7946 0958", "[phone]"),
    ("+49 30 123 4567", "[phone]"),
    ("89161234567 и 450 руб", "[phone] и 450 руб"),
    ("user@example.com", "[email]"),
    ("user@example.com и @example_user", "[email] и [username]"),
    ("@acme_vpn_demo_bot, пишу с some_user@example.org", "@acme_vpn_demo_bot, пишу с [email]"),
    ("позвоните+79161234567", "позвоните[phone]"),
    ("номер79161234567", "номер[phone]"),
    ("тел:89161234567", "тел:[phone]"),
    ("номер,89161234567", "номер,[phone]"),
    ("тел.89161234567", "тел.[phone]"),
    ("привет-89161234567", "привет-[phone]"),
    ("tel:+79161234567", "tel:[phone]"),
    ("9161234567", "[phone]"),
    ("тел 9161234567", "тел [phone]"),
    ("(916) 123-45-67", "[phone]"),
    ("HTTPS://LINKS.ACMEVPN.EXAMPLE/abc", "{{subscription_link}}"),
    ("https://www.links.acmevpn.example/abc", "{{subscription_link}}"),
    ("http://links.acmevpn.example:443/abc", "{{subscription_link}}"),
    ("links.acmevpn.example/abc", "{{subscription_link}}"),
    ("вот links.acmevpn.example/abc, ок", "вот {{subscription_link}}, ок"),
    ("https://links.acmevpn.example/abc?x=1&y=2.", "{{subscription_link}}."),
    ("(https://links.acmevpn.example/abc/extra/path?x=1)", "({{subscription_link}})"),
    (
        "https://evil.links.acmevpn.example.example.com/abc",
        "https://evil.links.acmevpn.example.example.com/abc",
    ),
    ("t.me/example_user", "[username]"),
    ("https://t.me/example_user", "[username]"),
    ("telegram.me/example_user", "[username]"),
    ("пишу в https://t.me/example_user?start=1.", "пишу в [username]."),
    ("t.me/acme_vpn_demo_bot", "t.me/acme_vpn_demo_bot"),
    ("https://T.me/Acme_VPN_Demo_Bot?start=x", "https://T.me/Acme_VPN_Demo_Bot?start=x"),
    # IPs and long order numbers are kept on purpose
    ("сервер 192.168.1.10 и 8.8.8.8", "сервер 192.168.1.10 и 8.8.8.8"),
    ("заказ 1234567890123456", "заказ 1234567890123456"),
    ("заказ 189161234567", "заказ 189161234567"),
]


@pytest.mark.parametrize("raw,masked", CASES)
def test_mask_text(raw: str, masked: str) -> None:
    assert mask_text(raw) == masked


@pytest.mark.parametrize("raw,masked", CASES)
def test_mask_text_idempotent_over_table(raw: str, masked: str) -> None:
    assert mask_text(masked) == masked


@pytest.mark.parametrize(
    "raw",
    [
        "мой номер +7 (916) 123-45-67 user@example.com @example_user https://links.acmevpn.example/abc",
        "бот @acme_vpn_demo_bot 450 руб 12.10",
    ],
)
def test_mask_is_idempotent(raw: str) -> None:
    once = mask_text(raw)
    assert mask_text(once) == once


def test_extract_subscription_ids() -> None:
    text = (
        "вот https://links.acmevpn.example/ExAmPlE1, и http://links.acmevpn.example/x-Y_9) "
        "ещё раз https://links.acmevpn.example/ExAmPlE1. чужая https://example.com/zzz"
    )
    assert extract_subscription_ids(text) == ("ExAmPlE1", "x-Y_9")


@pytest.mark.parametrize(
    "raw",
    [
        "HTTPS://LINKS.ACMEVPN.EXAMPLE/abc",
        "https://www.links.acmevpn.example/abc",
        "http://links.acmevpn.example:443/abc",
        "links.acmevpn.example/abc",
        "https://links.acmevpn.example/abc?x=1",
        "https://links.acmevpn.example/abc/extra/path",
    ],
)
def test_extract_subscription_id_variants(raw: str) -> None:
    assert extract_subscription_ids(raw) == ("abc",)


def test_extract_subscription_ids_none() -> None:
    assert (
        extract_subscription_ids("нет ссылок, evillinks.acmevpn.example/abc и example.com/abc")
        == ()
    )


def test_long_text_without_a_domain_is_fast() -> None:
    start = time.perf_counter()
    mask_text("a" * 19_999 + "@")
    assert time.perf_counter() - start < 0.5


def test_extract_ids_from_every_default_host() -> None:
    text = "https://sub.acmevpn.example/ExampleSubId0001 и https://links.acmevpn.example/x-Y_9"
    assert extract_subscription_ids(text) == ("ExampleSubId0001", "x-Y_9")


@pytest.fixture
def restore_hosts() -> Iterator[None]:
    yield
    set_subscription_hosts(DEFAULT_SUBSCRIPTION_HOSTS)


@pytest.mark.usefixtures("restore_hosts")
def test_configured_hosts_replace_the_defaults() -> None:
    set_subscription_hosts(("Sub.New-Domain.example",))
    assert mask_text("вот https://sub.new-domain.example/abc") == "вот {{subscription_link}}"
    assert extract_subscription_ids("sub.new-domain.example/abc") == ("abc",)
    assert extract_subscription_ids("https://sub.acmevpn.example/abc") == ()


@pytest.mark.usefixtures("restore_hosts")
def test_no_hosts_is_an_error() -> None:
    with pytest.raises(ValueError):
        set_subscription_hosts(())
