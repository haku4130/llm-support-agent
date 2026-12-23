"""Per-case traces in Langfuse and the cost of each Claude call.

Tracing is best effort: `guarded_case` wraps any tracer so that its failures are logged and
never reach the case.
"""

import asyncio
import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from decimal import Decimal
from types import TracebackType
from typing import Any, Literal, Protocol

from anthropic.types.beta import BetaCompactionIterationUsage, BetaMessage
from langfuse import Langfuse, LangfuseAgent
from langfuse.api.core.api_error import ApiError
from pydantic import BaseModel

from support_agent.config import Settings
from support_agent.domain import Usage

log = logging.getLogger(__name__)

_PER = Decimal(1_000_000)


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens; cache write is the 5-minute TTL."""

    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(Decimal("4"), Decimal("20"), Decimal("0.20"), Decimal("5.00")),
    "claude-sonnet-5-5": Price(Decimal("2"), Decimal("10"), Decimal("0.20"), Decimal("2.50")),
    "claude-opus-5": Price(Decimal("5"), Decimal("25"), Decimal("0.50"), Decimal("6.25")),
    # Prompts up to 100K tokens; the filter's are far below.
    "claude-haiku-5-5": Price(Decimal("0.10"), Decimal("0.50"), Decimal("0.01"), Decimal("0.125")),
}
_MOST_EXPENSIVE = max(PRICES.values(), key=lambda p: (p.output, p.input))
_warned: set[str] = set()


def _price(model: str) -> Price:
    price = PRICES.get(model)
    if price is not None:
        return price
    if model not in _warned:
        _warned.add(model)
        log.warning("no price for model %s, using the most expensive one", model)
    return _MOST_EXPENSIVE


def cost_parts(model: str, usage: Usage) -> dict[str, Decimal]:
    p = _price(model)
    return {
        "input": usage.input_tokens * p.input / _PER,
        "output": usage.output_tokens * p.output / _PER,
        "cache_read_input_tokens": usage.cache_read_input_tokens * p.cache_read / _PER,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens * p.cache_write / _PER,
    }


def cost_usd(model: str, usage: Usage) -> Decimal:
    return sum(cost_parts(model, usage).values(), Decimal(0))


def response_usages(response: BetaMessage) -> list[tuple[str, Usage]]:
    """Usage per attempt and model. With fallbacks the top-level usage covers only the
    attempt that served; `usage.iterations` lists the declined ones too."""
    u = response.usage
    if not u.iterations:
        return [
            (
                response.model,
                Usage(
                    u.input_tokens,
                    u.output_tokens,
                    u.cache_read_input_tokens or 0,
                    u.cache_creation_input_tokens or 0,
                ),
            )
        ]
    out = []
    for it in u.iterations:
        model = None if isinstance(it, BetaCompactionIterationUsage) else it.model
        usage = Usage(
            it.input_tokens,
            it.output_tokens,
            it.cache_read_input_tokens,
            it.cache_creation_input_tokens,
        )
        out.append((model or response.model, usage))
    return out


def response_usage(response: BetaMessage) -> Usage:
    return sum((u for _, u in response_usages(response)), Usage(0, 0))


def response_cost(response: BetaMessage) -> Decimal:
    return sum((cost_usd(m, u) for m, u in response_usages(response)), Decimal(0))


def trace_id(case_id: str) -> str:
    """Seeded by the case id, so a case's trace can be found (and deleted) later."""
    return Langfuse.create_trace_id(seed=case_id)


class ToolResult(Protocol):
    @property
    def content(self) -> str: ...
    @property
    def is_error(self) -> bool: ...


class CaseSpan(Protocol):
    def llm(
        self, request: Mapping[str, Any], response: BetaMessage, cost_usd: Decimal, ms: int
    ) -> None: ...

    def tool(self, name: str, args: Mapping[str, Any], outcome: ToolResult, ms: int) -> None: ...

    def score(self, name: str, value: float | bool | str) -> None: ...

    def output(self, value: Mapping[str, Any]) -> None: ...


class Tracer(Protocol):
    def case(self, case_id: str, kind: str) -> AbstractContextManager[CaseSpan]: ...

    async def delete_case(self, case_id: str) -> None: ...


class _NullSpan:
    def llm(
        self, request: Mapping[str, Any], response: BetaMessage, cost_usd: Decimal, ms: int
    ) -> None:
        pass

    def tool(self, name: str, args: Mapping[str, Any], outcome: ToolResult, ms: int) -> None:
        pass

    def score(self, name: str, value: float | bool | str) -> None:
        pass

    def output(self, value: Mapping[str, Any]) -> None:
        pass


class NullTracer:
    def case(self, case_id: str, kind: str) -> AbstractContextManager[CaseSpan]:
        return nullcontext(_NullSpan())

    async def delete_case(self, case_id: str) -> None:
        pass


NULL_TRACER = NullTracer()


def _plain(value: Any) -> Any:
    """A JSON-ready copy with base64 payloads (images, PDFs) replaced by their size."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, Mapping):
        source = value.get("source")
        if isinstance(source, Mapping) and source.get("type") == "base64":
            data = str(source.get("data", ""))
            size = len(data) * 3 // 4 - data[-2:].count("=")
            # Not "base64" any more, or the SDK would try to upload the marker as media.
            marker = {"type": "omitted", "data": f"[base64 omitted: {size} bytes]"}
            value = {**value, "source": {**source, **marker}}
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def redact_request(request: Mapping[str, Any]) -> dict[str, Any]:
    plain: dict[str, Any] = _plain(request)
    return plain


class _GuardedSpan:
    def __init__(self, inner: CaseSpan) -> None:
        self._inner = inner

    def llm(
        self, request: Mapping[str, Any], response: BetaMessage, cost_usd: Decimal, ms: int
    ) -> None:
        try:
            self._inner.llm(redact_request(request), response, cost_usd, ms)
        except Exception:
            log.warning("tracer failed on llm", exc_info=True)

    def tool(self, name: str, args: Mapping[str, Any], outcome: ToolResult, ms: int) -> None:
        try:
            self._inner.tool(name, args, outcome, ms)
        except Exception:
            log.warning("tracer failed on tool", exc_info=True)

    def score(self, name: str, value: float | bool | str) -> None:
        try:
            self._inner.score(name, value)
        except Exception:
            log.warning("tracer failed on score", exc_info=True)

    def output(self, value: Mapping[str, Any]) -> None:
        try:
            self._inner.output(value)
        except Exception:
            log.warning("tracer failed on output", exc_info=True)


class _GuardedCase:
    def __init__(self, tracer: Tracer, case_id: str, kind: str) -> None:
        self._tracer, self._case_id, self._kind = tracer, case_id, kind
        self._cm: AbstractContextManager[CaseSpan] | None = None

    def __enter__(self) -> CaseSpan:
        try:
            cm = self._tracer.case(self._case_id, self._kind)
            span = cm.__enter__()
        except Exception:
            log.warning("tracer failed to open case %s", self._case_id, exc_info=True)
            return _NullSpan()
        self._cm = cm
        # Nothing to guard, and no request copies to make.
        return span if isinstance(span, _NullSpan) else _GuardedSpan(span)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        if self._cm is not None:
            try:
                self._cm.__exit__(exc_type, exc, tb)
            except Exception:
                log.warning("tracer failed to close case %s", self._case_id, exc_info=True)
        return False


def guarded_case(tracer: Tracer, case_id: str, kind: str) -> AbstractContextManager[CaseSpan]:
    """`tracer.case(...)` that can't fail the case: errors anywhere in the tracer, enter and
    exit included, are logged and swallowed, and the case's own exceptions pass through."""
    return _GuardedCase(tracer, case_id, kind)


def _usage_details(usage: Usage) -> dict[str, int]:
    return {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens,
    }


def _cost_details(response: BetaMessage, total: Decimal) -> dict[str, float]:
    parts: dict[str, Decimal] = {}
    for model, usage in response_usages(response):
        for key, value in cost_parts(model, usage).items():
            parts[key] = parts.get(key, Decimal(0)) + value
    return {**{k: float(v) for k, v in parts.items()}, "total": float(total)}


def _score_args(value: float | bool | str) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"value": float(value), "data_type": "BOOLEAN"}
    if isinstance(value, str):
        return {"value": value, "data_type": "CATEGORICAL"}
    return {"value": float(value), "data_type": "NUMERIC"}


class _LangfuseSpan:
    def __init__(self, root: LangfuseAgent) -> None:
        self._root = root
        self._has_input = False

    def llm(
        self, request: Mapping[str, Any], response: BetaMessage, cost_usd: Decimal, ms: int
    ) -> None:
        messages = request.get("messages") or []
        if not self._has_input and messages:
            self._root.update(input=messages[0])
            self._has_input = True
        effort = (request.get("output_config") or {}).get("effort")
        params = {"max_tokens": request.get("max_tokens"), "effort": effort}
        gen = self._root.start_observation(
            name="claude",
            as_type="generation",
            model=response.model,
            model_parameters={k: v for k, v in params.items() if v is not None},
            input=request,
            output=_plain(response.content),
            usage_details=_usage_details(response_usage(response)),
            cost_details=_cost_details(response, cost_usd),
            metadata={
                "latency_ms": ms,
                "stop_reason": response.stop_reason,
                "requested_model": request.get("model"),
                "message_id": response.id,
                "iterations": _plain(response.usage.iterations),
            },
        )
        gen.end()

    def tool(self, name: str, args: Mapping[str, Any], outcome: ToolResult, ms: int) -> None:
        span = self._root.start_observation(
            name=name,
            as_type="tool",
            input=dict(args),
            output=outcome.content,
            level="WARNING" if outcome.is_error else None,
            metadata={"latency_ms": ms, "is_error": outcome.is_error},
        )
        span.end()

    def score(self, name: str, value: float | bool | str) -> None:
        self._root.score_trace(name=name, **_score_args(value))

    def output(self, value: Mapping[str, Any]) -> None:
        self._root.update(output=_plain(value))


class LangfuseTracer:
    def __init__(
        self,
        settings: Settings,
        *,
        environment: str | None = None,
        client: Langfuse | None = None,
    ) -> None:
        self.client = client or Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_host,
            environment=environment,
        )

    @contextmanager
    def case(self, case_id: str, kind: str) -> Iterator[CaseSpan]:
        root = self.client.start_observation(
            trace_context={"trace_id": trace_id(case_id)},
            name=kind,
            as_type="agent",
            metadata={"case_id": case_id, "kind": kind},
        )
        try:
            yield _LangfuseSpan(root)
        finally:
            root.end()
            self._flush_soon()

    def _flush_soon(self) -> None:
        threading.Thread(target=self._flush_quietly, name="langfuse-flush", daemon=True).start()

    def _flush_quietly(self) -> None:
        try:
            self.client.flush()
        except Exception:
            log.warning("langfuse flush failed", exc_info=True)

    def shutdown(self) -> None:
        self.client.shutdown()

    async def delete_case(self, case_id: str) -> None:
        """Deletes the case's trace, its observations and scores. Raises if the server
        refuses: a failed deletion must not look like a done one. A missing trace is deleted."""
        # Spans still in the export queue would land after the delete.
        await asyncio.to_thread(self.client.flush)
        try:
            await self.client.async_api.trace.delete(trace_id(case_id))
        except ApiError as e:
            if e.status_code != 404:
                raise
