import time

import pytest

from support_agent.checks.post_check import Finding, Severity, check_draft
from support_agent.domain import SenderIdentity
from support_agent.tools.base import CaseContext


@pytest.fixture
def ctx() -> CaseContext:
    return CaseContext(
        sender=SenderIdentity(telegram_id=111, email=None, verified=True),
        link_id="own-short",
        is_own_subscription=True,
    )


@pytest.fixture
def ctx_unknown() -> CaseContext:
    return CaseContext(sender=SenderIdentity(telegram_id=None, email=None, verified=False))


def rules(texts: list[str], ctx: CaseContext, kb: set[int] | None = None) -> list[str]:
    return [f.rule for f in check_draft(texts, ctx, kb or set())]


@pytest.mark.parametrize(
    "text",
    [
        "зайдите на cabinet.acmevpn.example",
        "сайт acmevpn.example",
        "сайт www.acmevpn.example.",
        "https://acmevpn.example/faq?x=1",
        "бот @acme_vpn_demo_bot",
        "бот @Acme_VPN_Demo_Bot",
        "https://t.me/acme_vpn_demo_bot",
        "T.me/Acme_VPN_Demo_Bot?start=1",
        "ваша ссылка {{subscription_link}}",
        "скачайте setup.exe и app.apk, версия 1.2.3, Android 14.5",
        "ok. Спасибо.Пожалуйста",
    ],
)
def test_allowed(text: str, ctx: CaseContext) -> None:
    assert check_draft([text], ctx, set()) == []


@pytest.mark.parametrize(
    "text",
    [
        "https://cabinet.acmevpn.example.evil.com/x",
        "http://evil.com",
        "evil.ru/login",
        "example.com",
        "пишите @support_real",
        "https://acmevpn.example@evil.com",
        "https://cabinet.acmevpn.example@acmevpn.example",
        "evil-acmevpn.example",
        "t.me/other_bot",
        "https://t.me/acme_vpn_demo_bot_x",
        "ftp://acmevpn.example/x",
    ],
)
def test_bad_links_warn(text: str, ctx: CaseContext) -> None:
    findings = check_draft([text], ctx, set())
    assert [f.rule for f in findings] == ["link"]
    assert findings[0].severity is Severity.WARN


def test_owner_only_value_blocks(ctx: CaseContext) -> None:
    ctx.owner_only_values.add("2026-12-01")
    [f] = check_draft(["подписка до 2026-12-01"], ctx, set())
    assert (f.rule, f.severity) == ("foreign_value", Severity.BLOCK)
    assert "2026-12-01" in f.detail


def test_owner_only_case_insensitive_and_short_ignored(ctx: CaseContext) -> None:
    ctx.owner_only_values |= {"Premium", "x"}
    assert rules(["тариф PREMIUM, relax"], ctx) == ["foreign_value"]


def test_owner_only_inside_url_is_found(ctx: CaseContext) -> None:
    ctx.owner_only_values.add("abc-short")
    assert "foreign_value" in rules(["https://acmevpn.example/abc-short"], ctx)


def test_digit_run_inside_owner_value_reported_once(ctx: CaseContext) -> None:
    ctx.owner_only_values.add("1234567")
    assert rules(["id 1234567"], ctx) == ["foreign_value"]


@pytest.mark.parametrize("text", ["id 123456", "tg 1234567890", "mail me a.b@example.org"])
def test_email_and_long_numbers_block(text: str, ctx: CaseContext) -> None:
    [f] = check_draft([text], ctx, set())
    assert (f.rule, f.severity) == ("foreign_value", Severity.BLOCK)


def test_short_numbers_and_urls_do_not_trigger_foreign_value(ctx: CaseContext) -> None:
    assert check_draft(["12345 устройств", "https://acmevpn.example/p/1234567"], ctx, set()) == []


def test_unknown_amount_warns(ctx: CaseContext) -> None:
    ctx.known_amounts = {60}
    assert rules(["стоит 55 ₽"], ctx) == ["amount"]
    assert check_draft(["стоит 60 ₽"], ctx, set()) == []


@pytest.mark.parametrize(
    "text",
    [
        "55 ₽",
        "55₽",
        "55 руб",
        "55 рублей",
        "55 р.",
        "55 р",
        "стоит 55 р, ок",
        "$55",
        "55 $",
        "55€",
        "1 990 ₽",
        "1 990 ₽",
        "1 990 ₽",
        "55,00 ₽",
    ],
)
def test_amount_formats_unknown(text: str, ctx: CaseContext) -> None:
    ctx.known_amounts = set()
    assert rules([text], ctx) == ["amount"]


@pytest.mark.parametrize(
    ("text", "known"),
    [("1 990 ₽", {1990}), ("300,00 ₽", {300}), ("$5", {5}), ("5 €", {5})],
)
def test_amount_formats_known(text: str, known: set[int], ctx: CaseContext) -> None:
    ctx.known_amounts = known
    assert check_draft([text], ctx, set()) == []


def test_kb_amounts_count_as_known(ctx: CaseContext) -> None:
    assert check_draft(["тариф 300 ₽"], ctx, {300}) == []


def test_fractional_amount_never_known(ctx: CaseContext) -> None:
    ctx.known_amounts = {60}
    assert rules(["60,50 ₽"], ctx) == ["amount"]


@pytest.mark.parametrize(
    "text", ["5 раз", "30 дней", "2 устройства", "10 рабочих дней", "3 рубашки"]
)
def test_non_amounts(text: str, ctx: CaseContext) -> None:
    assert check_draft([text], ctx, set()) == []


def test_placeholder_without_own_subscription_blocks(ctx_unknown: CaseContext) -> None:
    [f] = check_draft(["{{subscription_link}}"], ctx_unknown, set())
    assert (f.rule, f.severity) == ("unfilled_placeholder", Severity.BLOCK)


def test_placeholder_foreign_subscription_blocks(ctx: CaseContext) -> None:
    ctx.is_own_subscription = False
    assert rules(["{{subscription_link}}"], ctx) == ["unfilled_placeholder"]


def test_placeholder_without_link_id_blocks(ctx: CaseContext) -> None:
    ctx.link_id = None
    assert rules(["{{subscription_link}}"], ctx) == ["unfilled_placeholder"]


@pytest.mark.parametrize("text", ["{{name}}", "{{ subscription_link }}", "{{}}"])
def test_other_placeholders_block(text: str, ctx: CaseContext) -> None:
    [f] = check_draft([text], ctx, set())
    assert (f.rule, f.severity) == ("unfilled_placeholder", Severity.BLOCK)


@pytest.mark.parametrize("token", ["[phone]", "[email]", "[username]", "[PHONE]"])
def test_masking_tokens_block(token: str, ctx: CaseContext) -> None:
    [f] = check_draft([f"пишите на {token}"], ctx, set())
    assert (f.rule, f.severity) == ("unfilled_placeholder", Severity.BLOCK)
    assert token in f.detail


def test_foreign_subscription_warns(ctx: CaseContext) -> None:
    ctx.foreign_lookup = True
    [f] = check_draft(["Здравствуйте"], ctx, set())
    assert (f.rule, f.severity) == ("foreign_subscription", Severity.WARN)


def test_messages_ordered_and_indexed(ctx: CaseContext) -> None:
    findings = check_draft(["ok", "evil.ru и @bad_user", "55 ₽"], ctx, set())
    assert [f.rule for f in findings] == ["link", "link", "amount"]
    assert all("Сообщение 2" in f.detail for f in findings[:2])
    assert "evil.ru" in findings[0].detail and "@bad_user" in findings[1].detail
    assert "Сообщение 3" in findings[2].detail


def test_single_message_has_no_index(ctx: CaseContext) -> None:
    [f] = check_draft(["evil.ru"], ctx, set())
    assert "Сообщение" not in f.detail


def test_pure(ctx: CaseContext) -> None:
    ctx.owner_only_values = {"Secret"}
    ctx.known_amounts = {1}
    before = (set(ctx.owner_only_values), set(ctx.known_amounts), ctx.foreign_lookup)
    first = check_draft(["Secret evil.ru 5 ₽"], ctx, {2})
    assert check_draft(["Secret evil.ru 5 ₽"], ctx, {2}) == first
    assert (ctx.owner_only_values, ctx.known_amounts, ctx.foreign_lookup) == before
    assert all(isinstance(f, Finding) for f in first)


@pytest.mark.parametrize(
    "text",
    [
        "мойсайт.рф",
        "мойсайт.com",
        "пример.рф/x",
        "аcmevpn.example",
        "aсmevpn.example",
        "xn--e1afmkfd.xn--p1ai",
        "HTTPS://EVIL.COM/x",
        "tg://resolve?domain=evil",
        "acmevpn.example\u200b.evil.com",
        "acmevpn.example\u200d.evil.com",
        "t.me/acme_vpn_demo_bot/../evil",
        "https://t.me/acme_vpn_demo_bot/x",
        "t.me/acme_vpn_demo_bot?x=1",
    ],
)
def test_more_bad_links(text: str, ctx: CaseContext) -> None:
    assert rules([text], ctx) == ["link"]


@pytest.mark.parametrize(
    "text",
    [
        "HTTPS://ACMEVPN.EXAMPLE/x",
        "t.me/acme_vpn_demo_bot?start=abc",
        "acme\u200bvpn.example",
        "ａｃｍｅｖｐｎ.ｅｘａｍｐｌｅ",
    ],
)
def test_more_allowed_links(text: str, ctx: CaseContext) -> None:
    assert check_draft([text], ctx, set()) == []


@pytest.mark.parametrize(
    "text",
    [
        "5,000 ₽",
        "1,500 руб",
        "1.500 руб",
        "1\u00a0500 ₽",
        "1\u202f500 ₽",
        "1,5000 ₽",
        "1 500,50 ₽",
    ],
)
def test_thousand_formats_unknown(text: str, ctx: CaseContext) -> None:
    assert rules([text], ctx) == ["amount"]


@pytest.mark.parametrize(
    ("text", "known"),
    [
        ("5,000 ₽", {5000}),
        ("1.500 руб", {1500}),
        ("1\u202f500 ₽", {1500}),
        ("1\u00a0500 ₽", {1500}),
    ],
)
def test_thousand_formats_known(text: str, known: set[int], ctx: CaseContext) -> None:
    ctx.known_amounts = known
    assert check_draft([text], ctx, set()) == []


def test_decimal_not_thousands(ctx: CaseContext) -> None:
    ctx.known_amounts = {55, 300}
    assert rules(["55,5 ₽"], ctx) == ["amount"]
    assert check_draft(["300,00 ₽"], ctx, set()) == []


def test_zero_width_in_amount_and_owner_value(ctx: CaseContext) -> None:
    ctx.owner_only_values.add("Premium")
    assert rules(["Pre\u200bmium"], ctx) == ["foreign_value"]


def test_long_input_is_fast(ctx: CaseContext) -> None:
    for text in ("a.b.c." * 3333, "{{" * 9999, "a" * 19_999 + "@", "1" * 19_999):
        start = time.perf_counter()
        check_draft([text], ctx, set())
        assert time.perf_counter() - start < 0.5


def test_too_long_blocks(ctx: CaseContext) -> None:
    [f] = check_draft(["ok", "a" * 20_001], ctx, set())
    assert (f.rule, f.severity) == ("too_long", Severity.BLOCK)
    assert "Сообщение 2" in f.detail
