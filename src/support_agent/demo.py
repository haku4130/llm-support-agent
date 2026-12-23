"""Terminal demo on fictional data: no Telegram, no database.

The filter, tools, agent loop, post-check and card are the production code. By default the
model's turns are scripted, so it runs offline; `--live` sends the same cases to the Claude API.

    uv run python -m support_agent.demo [--live]
"""

import argparse
import asyncio
import html
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import count
from pathlib import Path
from typing import Any

import yaml
from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessage
from pydantic import BaseModel, ConfigDict

from support_agent.agent.gate import classify
from support_agent.agent.loop import DEFAULT_CONFIG, AgentRun, AnthropicLlm, LlmClient, run_case
from support_agent.agent.prompts import customer_text
from support_agent.cards.render import CardView, case_ref, render_card
from support_agent.checks.post_check import Finding, Severity, check_draft
from support_agent.domain import CaseStatus, Channel
from support_agent.evals.cases import EvalCase, SnapshotGateway, load_cases
from support_agent.evals.run import case_batch, case_context, case_history
from support_agent.kb.loader import KnowledgeBase
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry

ROOT = Path(__file__).resolve().parents[2]
GATE_MODEL = "claude-haiku-5-5"
STRANGER_ID = 222
_TAG = re.compile(r"<[^>]+>")
_ids = count(1)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools: dict[str, dict[str, Any]] = {}
    draft: dict[str, Any] | None = None


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    # An eval case id, or the messages of a sender without an account.
    case: str | None = None
    stranger: list[str] = []
    gate: dict[str, Any] | None = None
    turns: list[Turn]


def _reply(content: list[dict[str, Any]], stop_reason: str) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": f"msg_demo_{next(_ids)}",
            "type": "message",
            "role": "assistant",
            "model": DEFAULT_CONFIG.model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
    )


def _text(payload: dict[str, Any]) -> BetaMessage:
    text = json.dumps(payload, ensure_ascii=False)
    return _reply([{"type": "text", "text": text}], "end_turn")


class ScriptedLlm:
    """Plays a scenario's turns in order."""

    def __init__(self, scenario: Scenario) -> None:
        self._replies = [] if scenario.gate is None else [_text(scenario.gate)]
        self._replies += [self._turn(t) for t in scenario.turns]

    @staticmethod
    def _turn(turn: Turn) -> BetaMessage:
        if turn.draft is not None:
            empty = {"needs_owner_action": None, "suspected_injection": False}
            return _text({**empty, "kb_suggestion": None, **turn.draft})
        calls = [
            {"type": "tool_use", "id": f"toolu_demo_{next(_ids)}", "name": name, "input": args}
            for name, args in turn.tools.items()
        ]
        return _reply(calls, "tool_use")

    async def create(self, **kwargs: Any) -> BetaMessage:
        if not self._replies:
            raise RuntimeError("the scenario has no more scripted turns")
        return self._replies.pop(0)


@dataclass
class Outcome:
    runs: list[AgentRun]
    findings: list[list[Finding]]
    card: str
    gated: bool
    cost_usd: Decimal


def _plain(card_html: str) -> str:
    return html.unescape(_TAG.sub("", card_html))


def _blocks(findings: Sequence[Finding]) -> list[Finding]:
    return [f for f in findings if f.severity is Severity.BLOCK]


async def play(case: EvalCase, llm: LlmClient, kb: KnowledgeBase, cases_dir: Path) -> Outcome:
    """One case the way the orchestrator drafts it: filter, draft, post-check, one redraft."""
    gateway = SnapshotGateway(case.tool_snapshot)
    registry = ToolRegistry(gateway, gateway.fetch_incidents, DEFAULT_CONFIG.tool_call_limit)
    ctx = case_context(case)
    batch, history = case_batch(case, cases_dir), case_history(case)
    await resolve_customer(ctx, gateway)
    is_new_chat = ctx.resolved and ctx.user_id is None
    cost = Decimal(0)
    runs: list[AgentRun] = []
    checked: list[list[Finding]] = []
    notes: list[str] = []
    gated = False
    if is_new_chat:
        verdict = await classify(llm, GATE_MODEL, batch)
        cost += verdict.cost_usd
        if not verdict.about_service:
            gated = True
            notes = [f"Фильтр новых чатов: не о сервисе. {verdict.reason}"]
    own = ctx.link_id, ctx.is_own_subscription
    while not gated and len(runs) < 2:
        blocks = _blocks(checked[-1]) if checked else []
        if checked and not blocks:
            break
        ctx.tool_calls = 0
        ctx.link_id, ctx.is_own_subscription = own
        run = await run_case(
            llm, registry, kb, ctx, batch, history, findings=blocks, remarks=case.remarks,
            now=case.now,
        )  # fmt: skip
        runs.append(run)
        cost += run.cost_usd
        checked.append(check_draft(run.result.messages, ctx, kb.amounts()) if run.result else [])
    result = runs[-1].result if runs else None
    findings = checked[-1] if checked else []
    view = CardView(
        ref=case_ref(str(case.sender_telegram_id), b"demo"),
        channel=Channel.TELEGRAM_DM,
        investigation=result.investigation if result else notes,
        messages=result.messages if result else [],
        findings=findings,
        needs_owner_action=result.needs_owner_action if result else None,
        suspected_injection=bool(result and result.suspected_injection),
        unavailable=ctx.unavailable,
        failure=runs[-1].failure if runs else None,
        status_line=None,
        can_send=bool(result and result.messages and not _blocks(findings)),
        is_new_chat=is_new_chat,
        kb_suggestion=result.kb_suggestion if result else None,
        case_id=1,
        status=CaseStatus.AWAITING_OWNER,
        gated=gated,
    )
    text, keyboard = render_card(view)
    buttons = " ".join(f"[{b.text}]" for row in keyboard.inline_keyboard for b in row)
    return Outcome(runs, checked, f"{_plain(text)}\n\n{buttons}", gated, cost)


def load_scenarios(path: Path) -> list[Scenario]:
    return [Scenario.model_validate(s) for s in yaml.safe_load(path.read_text("utf-8"))]


def _case(scenario: Scenario, cases: dict[str, EvalCase]) -> EvalCase:
    if scenario.case is not None:
        return cases[scenario.case]
    return EvalCase(
        id="stranger",
        kind="reference",
        messages=scenario.stranger,
        sender_telegram_id=STRANGER_ID,
    )


def _indent(text: str) -> str:
    return "\n".join(f"  {line}".rstrip() for line in text.splitlines())


def describe(n: int, scenario: Scenario, case: EvalCase, outcome: Outcome, live: bool) -> str:
    seen = "\n".join(customer_text(m) for m in case.messages)
    if case.attachments:
        seen += f"\n[{len(case.attachments)} screenshot]"
    parts = [f"=== {n}. {scenario.title}", "Customer, as the model sees it:", _indent(seen)]
    for i, (run, findings) in enumerate(zip(outcome.runs, outcome.findings, strict=True), 1):
        tools = ", ".join(t.name for t in run.tool_trace) or "none"
        parts.append(f"Draft {i}: tools: {tools}")
        for f in findings:
            parts.append(f"  post-check [{f.severity}] {f.rule}: {f.detail}")
    if outcome.gated:
        parts.append("Stopped by the new-chat filter, the main model was not called")
    cost = f"${outcome.cost_usd:.4f}" if live else "none, the model's turns are scripted"
    parts += ["Card for the owner:", _indent(outcome.card), f"API cost: {cost}", ""]
    return "\n".join(parts)


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="call the paid Claude API")
    parser.add_argument("--root", type=Path, default=ROOT, help="directory with demo, evals, kb")
    args = parser.parse_args(argv)
    kb = KnowledgeBase()
    kb.load(args.root / "kb")
    cases_dir = args.root / "evals" / "cases"
    cases = {c.id: c for c in load_cases(cases_dir)}
    client = AsyncAnthropic() if args.live else None
    try:
        for n, scenario in enumerate(load_scenarios(args.root / "demo" / "scenarios.yaml"), 1):
            llm: LlmClient = AnthropicLlm(client) if client else ScriptedLlm(scenario)
            case = _case(scenario, cases)
            outcome = await play(case, llm, kb, cases_dir)
            print(describe(n, scenario, case, outcome, args.live))
    finally:
        if client is not None:
            await client.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
