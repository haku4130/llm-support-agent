from datetime import datetime

from support_agent.domain import CaseStatus, InboundMessage
from tests.db.conftest import MakeMsg
from tests.pipeline.conftest import THREAD, FakeCards, MakeOrch


async def link(thread_id: str) -> str:
    return f"https://t.me/u{thread_id}"


async def broken(thread_id: str) -> str:
    raise RuntimeError("telegram down")


async def test_cards_carry_the_chat_link(
    make_orch: MakeOrch, msg: InboundMessage, cards: FakeCards, after_silence: datetime
) -> None:
    orch = make_orch(chat_link=link)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published[-1][1].chat_url == f"https://t.me/u{THREAD}"
    ((case, _),) = cards.published
    await orch.dismiss_case(case.id)
    assert cards.last_view.status is CaseStatus.DISMISSED
    assert cards.last_view.chat_url == f"https://t.me/u{THREAD}"


async def test_a_failed_link_lookup_still_posts_the_card(
    make_orch: MakeOrch, msg: InboundMessage, cards: FakeCards, after_silence: datetime
) -> None:
    orch = make_orch(chat_link=broken)
    await orch.on_message(msg)
    await orch.tick(after_silence)
    assert cards.published_count == 1 and cards.published[0][1].chat_url is None


async def test_the_confirm_card_has_the_link_and_the_not_customer_card_has_none(
    make_orch: MakeOrch, make_msg: MakeMsg, cards: FakeCards, after_silence: datetime
) -> None:
    orch = make_orch(chat_link=link)
    await orch.on_message(make_msg("1", thread_id="1001"))
    await orch.tick(after_silence)
    ((case, _),) = cards.published
    assert await orch.confirm_not_customer(case.id) is None
    assert cards.last_view.confirm_not_customer and cards.last_view.chat_url
    assert await orch.mark_not_customer(case.id) is None
    assert cards.last_view.status is CaseStatus.NOT_CUSTOMER and cards.last_view.chat_url is None
