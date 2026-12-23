import json
import logging
from decimal import Decimal
from typing import Any

import pytest
from langfuse import Langfuse
from langfuse.api import NotFoundError
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from support_agent.agent.loop import AgentRun
from support_agent.config import Settings
from support_agent.domain import Attachment, Usage
from support_agent.observability.tracing import (
    LangfuseTracer,
    NullTracer,
    cost_usd,
    response_cost,
    trace_id,
)
from tests.agent import conftest as agent
from tests.agent.conftest import Run
from tests.agent.fakes import BrokenTracer, FakeLlm, RecordingTracer, final, message, tool_use

# The agent's fixtures, reused here by name.
gateway, registry, kb, run = agent.gateway, agent.registry, agent.kb, agent.run


def test_cost_of_cached_call() -> None:
    u = Usage(
        input_tokens=1000,
        output_tokens=1000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=0,
    )
    assert cost_usd("claude-opus-5-5", u) == Decimal("0.224")


def test_cache_write_price() -> None:
    assert cost_usd("claude-opus-5-5", Usage(0, 0, 0, 1_000_000)) == Decimal("5")


def test_sonnet_price() -> None:
    u = Usage(1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert cost_usd("claude-sonnet-5-5", u) == Decimal("14.70")


def test_unknown_model_is_priced_as_the_most_expensive(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        cost = cost_usd("claude-mystery-9", Usage(1_000_000, 1_000_000))
    assert cost == cost_usd("claude-opus-5", Usage(1_000_000, 1_000_000)) == Decimal("30")
    assert "claude-mystery-9" in caplog.text


def iterations(*entries: tuple[str, str, int, int]) -> list[dict[str, Any]]:
    return [
        {
            "type": kind,
            "model": model,
            "input_tokens": i,
            "output_tokens": o,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        for kind, model, i, o in entries
    ]


def fallback_served(**fields: Any) -> Any:
    """Opus 5.5 declined, Opus 5 served; top-level usage covers only the serving attempt."""
    response = final(model="claude-opus-5", **fields)
    usage = {
        "input_tokens": 1000,
        "output_tokens": 1000,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "iterations": iterations(
            ("message", "claude-opus-5-5", 1000, 0),
            ("fallback_message", "claude-opus-5", 1000, 1000),
        ),
    }
    return message(
        [b.model_dump() for b in response.content], "end_turn", "claude-opus-5", usage=usage
    )


def test_response_cost_sums_iterations_with_their_models() -> None:
    # 1000 in at 4/M, then 1000 in at 5/M and 1000 out at 25/M.
    assert response_cost(fallback_served()) == Decimal("0.034")


def test_response_cost_without_iterations_uses_response_model() -> None:
    r = message([{"type": "text", "text": "x"}], "end_turn", "claude-sonnet-5-5")
    assert response_cost(r) == cost_usd("claude-sonnet-5-5", Usage(100, 20, 50, 10))


async def test_run_cost_and_usage_include_declined_attempts(run: Run) -> None:
    out = await run(FakeLlm([fallback_served()]))
    assert out.cost_usd == Decimal("0.034")
    assert out.usage == Usage(2000, 1000)


async def test_run_cost_sums_all_responses(run: Run) -> None:
    out = await run(FakeLlm([tool_use("get_my_devices"), final()]))
    one = cost_usd("claude-opus-5-5", Usage(100, 20, 50, 10))
    assert out.cost_usd == 2 * one


@pytest.fixture(params=["case", "enter", "span"])
def broken_tracer(request: pytest.FixtureRequest) -> BrokenTracer:
    return BrokenTracer(request.param)


async def test_tracer_failure_does_not_break_run(run: Run, broken_tracer: BrokenTracer) -> None:
    assert (await run(FakeLlm([final()]), tracer=broken_tracer)).result is not None


def comparable(out: AgentRun) -> tuple[Any, ...]:
    return (
        out.result,
        out.usage,
        [(t.name, t.args, t.content, t.is_error) for t in out.tool_trace],
        out.failure,
        out.model,
        out.cost_usd,
    )


async def test_broken_tracer_never_changes_the_run(run: Run, broken_tracer: BrokenTracer) -> None:
    script = [tool_use("get_my_devices"), final(messages=["готово"])]
    plain = await run(FakeLlm(list(script)))
    traced = await run(FakeLlm(list(script)), tracer=broken_tracer)
    assert comparable(traced) == comparable(plain)


async def test_run_records_calls_tools_and_outcome(run: Run) -> None:
    tracer = RecordingTracer()
    llm = FakeLlm([tool_use("get_my_devices"), final(messages=["готово"])])
    out = await run(llm, tracer=tracer, trace_case_id="case-42", trace_kind="reply")
    span = tracer.span("case-42", "reply")
    assert [r.id for _, r, _, _ in span.llm_calls] == [r.id for r in llm.responses]  # type: ignore[union-attr]
    assert sum(c for _, _, c, _ in span.llm_calls) == out.cost_usd
    assert all(ms >= 0 for *_, ms in span.llm_calls)
    first_request = span.llm_calls[0][0]
    assert first_request["model"] == "claude-opus-5-5" and first_request["system"]
    assert len(span.llm_calls[1][0]["messages"]) == 3
    [(name, args, outcome, ms)] = span.tools
    assert name == "get_my_devices" and args == {} and not outcome.is_error and ms >= 0
    [result] = span.outputs
    assert result["draft"]["messages"] == ["готово"] and result["failure"] is None
    assert Decimal(str(result["cost_usd"])) == out.cost_usd


async def test_failure_is_recorded(run: Run) -> None:
    tracer = RecordingTracer()
    await run(FakeLlm([message([], "pause_turn")]), tracer=tracer)
    [(case_id, kind, span)] = tracer.cases
    assert (case_id, kind) == ("adhoc", "reply")
    assert span.outputs[0]["failure"] == "unexpected_stop:pause_turn"


async def test_image_bytes_are_stripped_from_traced_request(run: Run) -> None:
    tracer = RecordingTracer()
    llm = FakeLlm([tool_use("get_my_devices"), final()])
    shot = Attachment("image/png", b"\x89PNG" + bytes(range(256)) * 4)
    await run(llm, attachments=[shot], tracer=tracer)

    def image(request: dict[str, Any]) -> dict[str, Any]:
        return next(b for b in request["messages"][0]["content"] if b["type"] == "image")

    data = image(llm.requests[0])["source"]["data"]
    for request, *_ in tracer.cases[0][2].llm_calls:
        traced = json.dumps(request, ensure_ascii=False, default=str)
        assert data not in traced
        source = image(request)["source"]
        assert f"{len(shot.data)} bytes" in source["data"] and source["type"] == "omitted"
    # Stripping works on copies: the next turn still sends the image.
    assert image(llm.requests[1])["source"]["data"] == data


def test_trace_id_is_deterministic() -> None:
    assert trace_id("case-1") == trace_id("case-1") == Langfuse.create_trace_id(seed="case-1")
    assert trace_id("case-1") != trace_id("case-2")
    assert len(trace_id("case-1")) == 32 and int(trace_id("case-1"), 16) >= 0


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def langfuse_tracer(
    exporter: InMemorySpanExporter, request: pytest.FixtureRequest, required_env: None
) -> LangfuseTracer:
    # A key per test: the SDK keeps one set of resources per public key.
    client = Langfuse(
        public_key=f"pk-{request.node.name}",
        secret_key="sk",
        base_url="http://127.0.0.1:9",
        span_exporter=exporter,
    )
    return LangfuseTracer(Settings(), client=client)


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


async def test_langfuse_tracer_sends_case_with_generation_cost(
    run: Run, langfuse_tracer: LangfuseTracer, exporter: InMemorySpanExporter
) -> None:
    out = await run(
        FakeLlm([tool_use("get_my_devices"), final()]),
        tracer=langfuse_tracer,
        trace_case_id="case-7",
    )
    langfuse_tracer.client.flush()
    spans = exporter.get_finished_spans()
    assert {s.context.trace_id for s in spans} == {int(trace_id("case-7"), 16)}
    by_type: dict[str, list[ReadableSpan]] = {}
    for s in spans:
        by_type.setdefault(str(attrs(s)["langfuse.observation.type"]), []).append(s)
    [root] = by_type["agent"]
    assert root.name == "reply"
    assert len(by_type["generation"]) == 2 and len(by_type["tool"]) == 1
    gen = attrs(by_type["generation"][0])
    assert gen["langfuse.observation.model.name"] == "claude-opus-5-5"
    usage = json.loads(str(gen["langfuse.observation.usage_details"]))
    assert usage == {
        "input": 100,
        "output": 20,
        "cache_read_input_tokens": 50,
        "cache_creation_input_tokens": 10,
    }
    cost = json.loads(str(gen["langfuse.observation.cost_details"]))
    total = sum(
        json.loads(str(attrs(g)["langfuse.observation.cost_details"]))["total"]
        for g in by_type["generation"]
    )
    assert cost["total"] == pytest.approx(float(out.cost_usd) / 2)
    assert total == pytest.approx(float(out.cost_usd))


async def test_langfuse_delete_case_deletes_the_seeded_trace(
    langfuse_tracer: LangfuseTracer,
) -> None:
    deleted: list[str] = []

    class TraceApi:
        async def delete(self, trace_id: str) -> None:
            deleted.append(trace_id)

    class AsyncApi:
        trace = TraceApi()

    langfuse_tracer.client.async_api = AsyncApi()  # type: ignore[assignment]
    await langfuse_tracer.delete_case("case-7")
    assert deleted == [trace_id("case-7")]


async def test_langfuse_delete_failure_is_raised(langfuse_tracer: LangfuseTracer) -> None:
    class TraceApi:
        async def delete(self, trace_id: str) -> None:
            raise RuntimeError("server says no")

    class AsyncApi:
        trace = TraceApi()

    langfuse_tracer.client.async_api = AsyncApi()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="server says no"):
        await langfuse_tracer.delete_case("case-7")


async def test_null_tracer() -> None:
    with NullTracer().case("c", "reply") as span:
        span.score("x", 1)
    await NullTracer().delete_case("c")


async def test_langfuse_missing_trace_counts_as_deleted(langfuse_tracer: LangfuseTracer) -> None:
    class TraceApi:
        async def delete(self, trace_id: str) -> None:
            raise NotFoundError(body={"message": "Trace not found"})

    class AsyncApi:
        trace = TraceApi()

    langfuse_tracer.client.async_api = AsyncApi()  # type: ignore[assignment]
    await langfuse_tracer.delete_case("case-7")
