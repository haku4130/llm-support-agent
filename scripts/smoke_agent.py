"""Paid smoke run: one case with FakeGateway data against the real API, twice.

Prints the request shape and the usage of every call, so the second run shows whether the
tools + system prefix was read from the cache. Costs real money (roughly $0.2-0.5 for both
runs) and needs ANTHROPIC_API_KEY.
The second run is refused if the first reached --max-usd (default 1).

    uv run python -m scripts.smoke_agent --yes
"""

import argparse
import asyncio
import copy
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessage
from tests.tools.conftest import OWN_TG, FakeGateway, FakeIncidents

from support_agent.agent.loop import AgentRun, AnthropicLlm, LlmClient, run_case
from support_agent.domain import Direction, SenderIdentity, StoredMessage
from support_agent.evals.run import positive_usd
from support_agent.kb.loader import KnowledgeBase
from support_agent.observability.tracing import response_cost
from support_agent.tools.base import CaseContext
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry

KB_DIR = Path(__file__).resolve().parents[1] / "kb"
TEXT = "здравствуйте, на айфоне перестал подключаться впн, вчера всё работало"


class BudgetExceeded(Exception):
    pass


class Spend:
    def __init__(self, cap: Decimal) -> None:
        self.cap = cap
        self.total = Decimal(0)


class RecordingLlm:
    """Records every call, prints its cost as it returns and refuses the next call once the
    running total has reached the cap."""

    def __init__(self, inner: LlmClient, spend: Spend) -> None:
        self.inner = inner
        self.spend = spend
        self.calls: list[tuple[dict[str, Any], BetaMessage]] = []

    async def create(self, **kwargs: Any) -> BetaMessage:
        if self.spend.total >= self.spend.cap:
            raise BudgetExceeded(f"spent ${self.spend.total:.4f} reached the cap ${self.spend.cap}")
        # A snapshot: the loop keeps appending to the same messages list.
        request = copy.deepcopy(kwargs)
        response = await self.inner.create(**kwargs)
        self.calls.append((request, response))
        cost = response_cost(response)
        self.spend.total += cost
        print(
            f"call {len(self.calls)} cost ${cost:.4f}, total ${self.spend.total:.4f} "
            f"of cap ${self.spend.cap}"
        )
        return response


def shape(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "keys": sorted(request),
        "model": request["model"],
        "max_tokens": request["max_tokens"],
        "betas": request["betas"],
        "fallbacks": request["fallbacks"],
        "cache_control": request.get("cache_control"),
        "effort": request["output_config"]["effort"],
        "format": request["output_config"]["format"]["type"],
        "tools": [t["name"] for t in request["tools"]],
        "system": [
            {"chars": len(b["text"]), "cache_control": b.get("cache_control")}
            for b in request["system"]
        ],
        "roles": [m["role"] for m in request["messages"]],
    }


def usage(response: BetaMessage) -> dict[str, Any]:
    u = response.usage
    return {
        "stop_reason": response.stop_reason,
        "model": response.model,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": u.cache_read_input_tokens,
        "cache_creation_input_tokens": u.cache_creation_input_tokens,
    }


async def one_run(llm: LlmClient, kb: KnowledgeBase) -> AgentRun:
    gateway = FakeGateway()
    registry = ToolRegistry(gateway, FakeIncidents(), tool_call_limit=8)
    ctx = CaseContext(sender=SenderIdentity(telegram_id=OWN_TG, email=None, verified=True))
    await resolve_customer(ctx, gateway)
    batch = [StoredMessage(Direction.INBOUND, TEXT, (), datetime.now(UTC))]
    return await run_case(llm, registry, kb, ctx, batch, [])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yes", action="store_true", help="confirm the paid API calls")
    p.add_argument(
        "--max-usd", type=positive_usd, default=Decimal(1), help="spend cap in USD (default 1)"
    )
    return p


async def main(argv: Sequence[str] | None = None, llm: LlmClient | None = None) -> int:
    args = parser().parse_args(argv)
    if not args.yes:
        print("This calls the paid API. Re-run with --yes.", file=sys.stderr)
        return 2
    kb = KnowledgeBase()
    kb.load(KB_DIR)
    client = None
    if llm is None:
        client = AsyncAnthropic()
        llm = AnthropicLlm(client)
    spend = Spend(args.max_usd)
    try:
        for n in (1, 2):
            rec = RecordingLlm(llm, spend)
            print(f"=== run {n}")
            try:
                run = await one_run(rec, kb)
            except BudgetExceeded as e:
                print(f"{e}: run {n} stopped", file=sys.stderr)
                return 2
            for i, (request, response) in enumerate(rec.calls, start=1):
                out = {"call": i, **usage(response), "cost_usd": f"${response_cost(response):.4f}"}
                if i == 1:
                    out["request"] = shape(request)
                print(json.dumps(out, ensure_ascii=False, indent=2))
            print("tools:", [t.name for t in run.tool_trace])
            print("failure:", run.failure, "| model:", run.model, "| total:", run.usage)
            if run.result is not None:
                print(run.result.model_dump_json(indent=2))
            if n == 1 and spend.total >= spend.cap:
                print(
                    f"spent ${spend.total:.4f} reached the cap ${spend.cap}, run 2 refused",
                    file=sys.stderr,
                )
                return 2
    finally:
        if client is not None:
            await client.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
