from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from support_agent.agent.loop import AgentRun, LlmClient, run_case
from support_agent.domain import Attachment, Direction, SenderIdentity, StoredMessage
from support_agent.kb.loader import KnowledgeBase
from support_agent.tools.base import CaseContext
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry
from tests.tools.conftest import OWN_TG, FakeGateway, FakeIncidents

NOW = datetime(2026, 11, 8, 12, 0, tzinfo=UTC)

Run = Callable[..., Awaitable[AgentRun]]


def inbound(text: str, attachments: Sequence[Attachment] = ()) -> StoredMessage:
    return StoredMessage(Direction.INBOUND, text, tuple(attachments), NOW)


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def registry(gateway: FakeGateway) -> ToolRegistry:
    return ToolRegistry(gateway, FakeIncidents(), tool_call_limit=8)


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    d = tmp_path / "kb"
    d.mkdir()
    (d / "devices.md").write_text("# Устройства\n\nслоты освобождаются в кабинете\n", "utf-8")
    kb = KnowledgeBase()
    kb.load(d)
    return kb


def own_ctx() -> CaseContext:
    return CaseContext(sender=SenderIdentity(telegram_id=OWN_TG, email=None, verified=True))


@pytest.fixture
def run(registry: ToolRegistry, kb: KnowledgeBase, gateway: FakeGateway) -> Run:
    async def _run(
        llm: LlmClient,
        text: str = "не работает впн",
        *,
        ctx: CaseContext | None = None,
        history: Sequence[StoredMessage] = (),
        attachments: Sequence[Attachment] = (),
        now: datetime = NOW,
        **kwargs: Any,
    ) -> AgentRun:
        ctx = ctx or own_ctx()
        await resolve_customer(ctx, gateway)
        batch = [inbound(text, attachments)]
        return await run_case(llm, registry, kb, ctx, batch, list(history), now=now, **kwargs)

    return _run
