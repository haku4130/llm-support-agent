"""Eval of the new-chat filter: `python -m support_agent.evals.gate`.

Exits 1 when the filter hides a customer (a wrong "no"), fails on a case (it would fail open
in production, so the answer says nothing), or the spend cap stops the run.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from anthropic import AsyncAnthropic

from support_agent.agent.gate import GateResult, classify
from support_agent.agent.loop import AnthropicLlm, LlmClient
from support_agent.domain import Attachment, Direction, StoredMessage

DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True)
class GateCase:
    id: str
    messages: tuple[str, ...]
    attachments: tuple[str, ...]
    about_service: bool


@dataclass(frozen=True)
class Outcome:
    case: GateCase
    result: GateResult

    @property
    def correct(self) -> bool:
        return self.result.about_service == self.case.about_service

    @property
    def hides_customer(self) -> bool:
        return self.case.about_service and not self.result.about_service


def load_gate_cases(path: Path) -> list[GateCase]:
    raw: Any = yaml.safe_load(path.read_text("utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a list of cases")
    cases = []
    for item in raw:
        cases.append(
            GateCase(
                id=str(item["id"]),
                messages=tuple(str(m) for m in item["messages"]),
                attachments=tuple(str(a) for a in item.get("attachments") or ()),
                about_service=bool(item["about_service"]),
            )
        )
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case ids")
    return cases


def batch_of(case: GateCase) -> list[StoredMessage]:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    batch = [StoredMessage(Direction.INBOUND, m, (), at) for m in case.messages]
    if case.attachments and batch:
        last = batch[-1]
        files = tuple(Attachment(a, b"") for a in case.attachments)
        batch[-1] = StoredMessage(last.direction, last.text, files, last.created_at)
    return batch


async def run_gate_eval(
    llm: LlmClient, model: str, cases: Sequence[GateCase], max_usd: Decimal
) -> tuple[list[Outcome], Decimal, bool]:
    """Sequential, so the cap stops the run before it is passed. Returns the outcomes, the
    spend and whether the cap cut the run short."""
    outcomes: list[Outcome] = []
    spent = Decimal(0)
    for case in cases:
        if spent >= max_usd:
            return outcomes, spent, True
        result = await classify(llm, model, batch_of(case))
        spent += result.cost_usd
        outcomes.append(Outcome(case, result))
    return outcomes, spent, False


def report(outcomes: Sequence[Outcome], spent: Decimal, capped: bool) -> tuple[str, int]:
    lines = []
    for o in outcomes:
        mark = "ok " if o.correct else "BAD"
        answer = "yes" if o.result.about_service else "no "
        failure = f" [{o.result.failure}]" if o.result.failure else ""
        lines.append(f"{mark} {answer} {o.case.id}: {o.result.reason}{failure}")
    hidden = sum(o.hides_customer for o in outcomes)
    extra = sum(not o.correct and not o.hides_customer for o in outcomes)
    failed = sum(o.result.failure is not None for o in outcomes)
    correct = sum(o.correct and o.result.failure is None for o in outcomes)
    lines.append(
        f"correct {correct}/{len(outcomes)}, hidden customers {hidden}, "
        f"extra drafts {extra}, failed {failed}, spend ${spent:.4f}"
        + (", STOPPED by --max-usd" if capped else "")
    )
    return "\n".join(lines), 1 if hidden or failed or capped else 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path("evals/gate_cases.yaml"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-usd", type=Decimal, default=Decimal("0.2"))
    return p


async def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cases = load_gate_cases(args.cases)
    async with AsyncAnthropic() as client:
        outcomes, spent, capped = await run_gate_eval(
            AnthropicLlm(client), args.model, cases, args.max_usd
        )
    text, code = report(outcomes, spent, capped)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
