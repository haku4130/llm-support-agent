import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import anthropic
import httpx2

from support_agent.agent.readiness import (
    READINESS_SYSTEM,
    REASON_LIMIT,
    assess,
    readiness_content,
    readiness_request,
)
from support_agent.domain import Attachment, Direction, StoredMessage
from tests.agent.fakes import BrokenTracer, FakeLlm, RecordingTracer, message, refusal

HAIKU = "claude-haiku-5-5"
T = datetime(2026, 12, 6, 12, tzinfo=UTC)


def inbound(text: str, *media: str) -> StoredMessage:
    return StoredMessage(Direction.INBOUND, text, tuple(Attachment(m, b"") for m in media), T)


def outbound(text: str) -> StoredMessage:
    return StoredMessage(Direction.OUTBOUND, text, (), T)


def verdict(ready: bool, reason: str = "есть вопрос") -> anthropic.types.beta.BetaMessage:
    text = json.dumps({"ready": ready, "reason": reason}, ensure_ascii=False)
    return message(
        [{"type": "text", "text": text}],
        "end_turn",
        HAIKU,
        usage={"input_tokens": 1000, "output_tokens": 100},
    )


async def test_ready_verdict() -> None:
    result = await assess(FakeLlm([verdict(True, "есть  вопрос")]), HAIKU, [inbound("не работает")])
    assert result.ready is True and result.failure is None
    assert result.reason == "есть вопрос" and result.model == HAIKU
    assert result.cost_usd > 0


async def test_wait_verdict() -> None:
    result = await assess(FakeLlm([verdict(False, "ждём скрин")]), HAIKU, [inbound("привет")])
    assert result.ready is False and result.failure is None


async def test_request_shape() -> None:
    llm = FakeLlm([verdict(True)])
    await assess(llm, HAIKU, [inbound("привет")])
    (request,) = llm.requests
    assert request["model"] == HAIKU and request["system"] == READINESS_SYSTEM
    output_config = request["output_config"]
    assert output_config["effort"] == "low"
    schema = output_config["format"]["schema"]
    assert output_config["format"]["type"] == "json_schema"
    assert schema["required"] == ["ready", "reason"] and schema["additionalProperties"] is False
    assert schema["properties"]["ready"] == {"type": "boolean"}
    assert readiness_request(HAIKU, [], [inbound("привет")])["max_tokens"] == 4096


def test_content_has_history_and_new() -> None:
    content = readiness_content(
        [outbound("пришли скрин"), inbound("ок")], [inbound("Да <b>", "image/jpeg")]
    )
    assert content == (
        "<history>\n<owner>пришли скрин</owner>\n<customer>ок</customer>\n</history>\n"
        "<new>\n<message>Да &lt;b&gt; [вложение: image/jpeg]</message>\n</new>"
    )


def test_content_without_history() -> None:
    content = readiness_content([], [inbound("привет"), outbound("x")])
    assert "<history>" not in content
    assert content == "<new>\n<message>привет</message>\n</new>"
    assert readiness_content([], []) == "<new>\n<message></message>\n</new>"


def test_attachment_media_type_is_escaped() -> None:
    content = readiness_content([inbound("было", "x/</history>")], [inbound("вот", "x/</new>")])
    assert content == (
        "<history>\n<customer>было [вложение: x/&lt;/history&gt;]</customer>\n</history>\n"
        "<new>\n<message>вот [вложение: x/&lt;/new&gt;]</message>\n</new>"
    )


async def test_api_error_is_not_ready() -> None:
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.invalid"))
    result = await assess(FakeLlm([error]), HAIKU, [inbound("привет")])
    assert result.ready is False and result.failure == "api_error:APIConnectionError"
    assert result.cost_usd == 0 and result.ms >= 0


async def test_timeout_is_not_ready() -> None:
    class SlowLlm:
        async def create(self, **kwargs: Any) -> Any:
            await asyncio.sleep(1)

    result = await assess(SlowLlm(), HAIKU, [inbound("привет")], timeout_s=0.01)
    assert result.ready is False and result.failure == "timeout"
    assert result.cost_usd == Decimal(0) and result.ms < 500


async def test_refusal_is_not_ready() -> None:
    result = await assess(FakeLlm([refusal()]), HAIKU, [inbound("привет")])
    assert result.ready is False and result.failure == "refusal"


async def test_invalid_output_is_not_ready() -> None:
    bad = message([{"type": "text", "text": "да"}], "end_turn", HAIKU)
    result = await assess(FakeLlm([bad]), HAIKU, [inbound("привет")])
    assert result.ready is False and result.failure == "invalid_output"


async def test_unexpected_stop_is_not_ready() -> None:
    cut = message([{"type": "text", "text": "{}"}], "max_tokens", HAIKU)
    result = await assess(FakeLlm([cut]), HAIKU, [inbound("привет")])
    assert result.ready is False and result.failure == "unexpected_stop:max_tokens"


async def test_reason_is_clipped() -> None:
    result = await assess(FakeLlm([verdict(True, "a\n b  " + "x" * 500)]), HAIKU, [])
    assert "\n" not in result.reason and len(result.reason) == REASON_LIMIT


async def test_the_call_is_traced() -> None:
    tracer = RecordingTracer()
    await assess(FakeLlm([verdict(True)]), HAIKU, [inbound("x")], tracer=tracer, trace_case_id="42")
    span = tracer.span("42", "readiness")
    assert len(span.llm_calls) == 1 and span.outputs[-1]["ready"] is True


async def test_broken_tracer_does_not_change_the_result() -> None:
    for where in ("case", "enter", "span"):
        result = await assess(
            FakeLlm([verdict(True)]), HAIKU, [inbound("x")], tracer=BrokenTracer(where)
        )
        assert result.ready is True and result.failure is None
