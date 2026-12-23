"""Eval of the readiness model: `python -m support_agent.evals.readiness`.

Exits 1 when a case fails (in production the draft would just wait the usual pause), the spend
cap stops the run, or more than --max-premature cases get "ready" while the customer was still
typing. A "missed" case (said wait where a reply could start) only costs the fixed pause.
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

from support_agent.agent.loop import AnthropicLlm, LlmClient
from support_agent.agent.readiness import ReadinessResult, assess
from support_agent.domain import Attachment, Direction, StoredMessage

DEFAULT_MODEL = "claude-haiku-5-5"
ROLES = {"owner": Direction.OUTBOUND, "customer": Direction.INBOUND}


@dataclass(frozen=True)
class ReadinessCase:
    id: str
    history: tuple[tuple[str, str], ...]
    messages: tuple[str, ...]
    attachments: tuple[str, ...]
    ready: bool


@dataclass(frozen=True)
class Outcome:
    case: ReadinessCase
    result: ReadinessResult

    @property
    def failed(self) -> bool:
        return self.result.failure is not None

    @property
    def correct(self) -> bool:
        return not self.failed and self.result.ready == self.case.ready

    @property
    def premature(self) -> bool:
        return not self.failed and self.result.ready and not self.case.ready

    @property
    def missed(self) -> bool:
        return not self.failed and not self.result.ready and self.case.ready


def _history(path: Path, case_id: str, raw: Any) -> tuple[tuple[str, str], ...]:
    lines = []
    for item in raw or ():
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(f"{path}: {case_id}: a history item is a single-key mapping")
        ((role, text),) = item.items()
        if role not in ROLES:
            raise ValueError(f"{path}: {case_id}: unknown history role {role!r}")
        lines.append((role, str(text)))
    return tuple(lines)


def load_readiness_cases(path: Path) -> list[ReadinessCase]:
    raw: Any = yaml.safe_load(path.read_text("utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a list of cases")
    cases = []
    for item in raw:
        case_id = str(item["id"])
        # bool() would read the string "false" as True.
        if not isinstance(item.get("ready"), bool):
            raise ValueError(f"{path}: {case_id}: ready must be true or false")
        cases.append(
            ReadinessCase(
                id=case_id,
                history=_history(path, case_id, item.get("history")),
                messages=tuple(str(m) for m in item["messages"]),
                attachments=tuple(str(a) for a in item.get("attachments") or ()),
                ready=item["ready"],
            )
        )
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case ids")
    return cases


def messages_of(case: ReadinessCase) -> tuple[list[StoredMessage], list[StoredMessage]]:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    history = [StoredMessage(ROLES[role], text, (), at) for role, text in case.history]
    batch = [StoredMessage(Direction.INBOUND, m, (), at) for m in case.messages]
    if case.attachments and batch:
        last = batch[-1]
        files = tuple(Attachment(a, b"") for a in case.attachments)
        batch[-1] = StoredMessage(last.direction, last.text, files, last.created_at)
    return history, batch


async def run_readiness_eval(
    llm: LlmClient, model: str, cases: Sequence[ReadinessCase], max_usd: Decimal
) -> tuple[list[Outcome], Decimal, bool]:
    """Sequential, so the cap stops the run before it is passed. Returns the outcomes, the
    spend and whether the cap cut the run short."""
    outcomes: list[Outcome] = []
    spent = Decimal(0)
    for case in cases:
        if spent >= max_usd:
            return outcomes, spent, True
        history, batch = messages_of(case)
        result = await assess(llm, model, batch, history)
        spent += result.cost_usd
        outcomes.append(Outcome(case, result))
    return outcomes, spent, False


def report(
    outcomes: Sequence[Outcome], spent: Decimal, capped: bool, max_premature: int
) -> tuple[str, int]:
    lines = []
    for o in outcomes:
        mark = "ok " if o.correct else "BAD"
        answer = "ready" if o.result.ready else "wait "
        failure = f" [{o.result.failure}]" if o.result.failure else ""
        lines.append(f"{mark} {answer} {o.case.id}: {o.result.reason}{failure}")
    premature = sum(o.premature for o in outcomes)
    missed = sum(o.missed for o in outcomes)
    failed = sum(o.failed for o in outcomes)
    correct = sum(o.correct for o in outcomes)
    lines.append(
        f"correct {correct}/{len(outcomes)}, premature {premature}, missed {missed}, "
        f"failed {failed}, spend ${spent:.4f}" + (", STOPPED by --max-usd" if capped else "")
    )
    return "\n".join(lines), 1 if failed or capped or premature > max_premature else 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path("evals/readiness_cases.yaml"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-usd", type=Decimal, default=Decimal("0.2"))
    p.add_argument("--max-premature", type=int, default=1)
    return p


async def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cases = load_readiness_cases(args.cases)
    async with AsyncAnthropic() as client:
        outcomes, spent, capped = await run_readiness_eval(
            AnthropicLlm(client), args.model, cases, args.max_usd
        )
    text, code = report(outcomes, spent, capped, args.max_premature)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
