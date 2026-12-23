"""The tool-use loop: one case in, one structured draft (or a failure) out."""

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaToolUseBlock
from pydantic import ValidationError

from support_agent.agent.prompts import build_system, build_user_content
from support_agent.agent.schema import DRAFT_SCHEMA, DraftResult
from support_agent.checks.post_check import Finding
from support_agent.config import Settings
from support_agent.domain import StoredMessage, Usage
from support_agent.kb.loader import KnowledgeBase
from support_agent.observability.tracing import (
    NULL_TRACER,
    CaseSpan,
    Tracer,
    guarded_case,
    response_cost,
    response_usage,
)
from support_agent.tools.base import CaseContext
from support_agent.tools.registry import ToolRegistry

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LlmClient(Protocol):
    async def create(self, **kwargs: Any) -> BetaMessage: ...


class AnthropicLlm:
    def __init__(self, client: AsyncAnthropic) -> None:
        self._client = client

    async def create(self, **kwargs: Any) -> BetaMessage:
        response: BetaMessage = await self._client.beta.messages.create(**kwargs)
        return response


@dataclass(frozen=True)
class AgentConfig:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    tool_call_limit: int = 8


DEFAULT_CONFIG = AgentConfig()


def agent_config(settings: Settings) -> AgentConfig:
    return AgentConfig(
        model=settings.model, effort=settings.effort, tool_call_limit=settings.tool_call_limit
    )


@dataclass(frozen=True)
class ToolTrace:
    name: str
    args: dict[str, Any]
    content: str
    is_error: bool
    ms: int


@dataclass
class AgentRun:
    result: DraftResult | None
    usage: Usage
    tool_trace: list[ToolTrace] = field(default_factory=list)
    failure: str | None = None
    # The model that served the last response; a fallback may differ from the requested one.
    model: str | None = None
    # Over all responses, declined fallback attempts included (as in `usage`).
    cost_usd: Decimal = Decimal(0)


def _parse(response: BetaMessage) -> DraftResult | str:
    """The draft, or why the answer isn't one. Only text blocks count: thinking and
    fallback blocks are skipped."""
    if response.stop_reason == "max_tokens":
        return (
            "the output hit max_tokens and was cut off; keep the investigation and messages short"
        )
    text = "".join(b.text for b in response.content if isinstance(b, BetaTextBlock))
    if not text.strip():
        return "there was no text answer"
    try:
        return DraftResult.model_validate_json(text)
    except ValidationError as e:
        reasons = "; ".join(
            f"{'.'.join(map(str, err['loc'])) or 'answer'}: {err['msg']}" for err in e.errors()
        )
        return reasons[:1000]


def _retry_message(response: BetaMessage, why: str) -> dict[str, Any]:
    # Every tool_use needs a result, even in a cut-off turn that we don't execute.
    content: list[dict[str, Any]] = [
        {
            "type": "tool_result",
            "tool_use_id": b.id,
            "content": "Not executed: the answer was invalid.",
            "is_error": True,
        }
        for b in response.content
        if isinstance(b, BetaToolUseBlock)
    ]
    content.append(
        {
            "type": "text",
            "text": f"Your last answer was invalid: {why}. "
            "Answer again with only the JSON draft that matches the schema.",
        }
    )
    return {"role": "user", "content": content}


async def _run_tools(
    response: BetaMessage,
    registry: ToolRegistry,
    ctx: CaseContext,
    trace: list[ToolTrace],
    span: CaseSpan,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    # In order: the registry serialises per case anyway.
    for block in response.content:
        if not isinstance(block, BetaToolUseBlock):
            continue
        args = dict(block.input)
        started = time.monotonic()
        outcome = await registry.call(block.name, args, ctx)
        ms = int((time.monotonic() - started) * 1000)
        trace.append(ToolTrace(block.name, args, outcome.content, outcome.is_error, ms))
        span.tool(block.name, args, outcome, ms)
        results.append(
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": outcome.content,
                "is_error": outcome.is_error,
            }
        )
    return {"role": "user", "content": results}


async def run_case(
    llm: LlmClient,
    registry: ToolRegistry,
    kb: KnowledgeBase,
    ctx: CaseContext,
    batch: Sequence[StoredMessage],
    history: Sequence[StoredMessage],
    remarks: Sequence[str] = (),
    findings: Sequence[Finding] = (),
    config: AgentConfig = DEFAULT_CONFIG,
    now: datetime | None = None,
    tracer: Tracer = NULL_TRACER,
    trace_case_id: str = "adhoc",
    trace_kind: str = "reply",
    followup: Sequence[str] | None = None,
) -> AgentRun:
    """Expects `resolve_customer` to have run on `ctx`. Never raises on API errors, and a
    failing tracer never changes the run."""
    with guarded_case(tracer, trace_case_id, trace_kind) as span:
        run = await _loop(
            llm, registry, kb, ctx, batch, history, remarks, findings, config, now, span, followup
        )
        span.output(
            {
                "draft": run.result.model_dump() if run.result else None,
                "failure": run.failure,
                "model": run.model,
                "usage": asdict(run.usage),
                "cost_usd": float(run.cost_usd),
                "tools": [t.name for t in run.tool_trace],
            }
        )
        return run


async def _loop(
    llm: LlmClient,
    registry: ToolRegistry,
    kb: KnowledgeBase,
    ctx: CaseContext,
    batch: Sequence[StoredMessage],
    history: Sequence[StoredMessage],
    remarks: Sequence[str],
    findings: Sequence[Finding],
    config: AgentConfig,
    now: datetime | None,
    span: CaseSpan,
    followup: Sequence[str] | None,
) -> AgentRun:
    content = build_user_content(
        batch, history, now or datetime.now(UTC), remarks, findings, ctx, followup
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    request: dict[str, Any] = {
        "model": config.model,
        "max_tokens": config.max_tokens,
        "system": build_system(kb),
        "tools": registry.schemas(),
        "output_config": {
            "effort": config.effort,
            "format": {"type": "json_schema", "schema": DRAFT_SCHEMA},
        },
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        # Automatic breakpoint for the growing conversation; the system one stays fixed.
        "cache_control": {"type": "ephemeral"},
    }
    run = AgentRun(result=None, usage=Usage(0, 0))
    retried = False
    calls = config.tool_call_limit + 2
    for turn in range(calls):
        last = turn == calls - 1
        started = time.monotonic()
        try:
            response = await llm.create(**request, messages=messages)
        except anthropic.AnthropicError as e:
            run.failure = f"api_error:{type(e).__name__}"
            return run
        ms = int((time.monotonic() - started) * 1000)
        cost = response_cost(response)
        run.usage += response_usage(response)
        run.cost_usd += cost
        run.model = response.model
        span.llm({**request, "messages": messages}, response, cost, ms)
        stop = response.stop_reason
        if stop == "refusal":
            run.failure = "refusal"
            return run
        # Replayed unchanged: thinking blocks are bound to this exact history.
        messages.append({"role": "assistant", "content": response.content})
        if stop == "tool_use":
            if last:
                break
            messages.append(await _run_tools(response, registry, ctx, run.tool_trace, span))
            continue
        if stop not in ("end_turn", "max_tokens"):
            run.failure = f"unexpected_stop:{stop}"
            return run
        parsed = _parse(response)
        if isinstance(parsed, DraftResult):
            run.result = parsed
            return run
        if retried or last:
            run.failure = "invalid_output"
            return run
        retried = True
        messages.append(_retry_message(response, parsed))
    run.failure = "tool_limit"
    return run
