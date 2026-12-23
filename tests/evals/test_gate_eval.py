import json
from decimal import Decimal
from pathlib import Path

import pytest
from anthropic.types.beta import BetaMessage

from support_agent.domain import Direction
from support_agent.evals.gate import batch_of, load_gate_cases, report, run_gate_eval
from tests.agent.fakes import FakeLlm, message

CASES = Path(__file__).parents[2] / "evals" / "gate_cases.yaml"


def verdict(about: bool) -> BetaMessage:
    text = json.dumps({"about_service": about, "reason": "r"})
    return message(
        [{"type": "text", "text": text}],
        "end_turn",
        "claude-haiku-5-5",
        usage={"input_tokens": 1000, "output_tokens": 100},
    )


def test_shipped_cases_load_and_cover_both_answers() -> None:
    cases = load_gate_cases(CASES)
    assert len(cases) >= 20
    assert {c.about_service for c in cases} == {True, False}
    shot = next(c for c in cases if c.id == "screenshot-only")
    (msg,) = batch_of(shot)
    assert msg.direction is Direction.INBOUND and [a.media_type for a in msg.attachments] == [
        "image/jpeg"
    ]


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "- {id: a, messages: [x], about_service: true}\n"
        "- {id: a, messages: [y], about_service: false}\n",
        "utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_gate_cases(path)


async def test_a_hidden_customer_fails_the_run(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "- {id: cust, messages: [впн], about_service: true}\n"
        "- {id: friend, messages: [кино], about_service: false}\n",
        "utf-8",
    )
    cases = load_gate_cases(path)
    outcomes, spent, capped = await run_gate_eval(
        FakeLlm([verdict(False), verdict(False)]), "claude-haiku-5-5", cases, Decimal(1)
    )
    text, code = report(outcomes, spent, capped)
    assert code == 1 and not capped and spent == Decimal("0.00030")
    assert "BAD no  cust" in text and "ok  no  friend" in text
    assert "correct 1/2, hidden customers 1, extra drafts 0" in text


async def test_the_cap_stops_the_run() -> None:
    cases = load_gate_cases(CASES)
    llm = FakeLlm([verdict(True) for _ in cases])
    outcomes, spent, capped = await run_gate_eval(llm, "claude-haiku-5-5", cases, Decimal("0.0003"))
    assert capped and len(outcomes) == 2 and spent == Decimal("0.00030")
    assert report(outcomes, spent, capped)[1] == 1


async def test_a_failing_filter_fails_the_run() -> None:
    cases = load_gate_cases(CASES)[:2]
    broken = message([{"type": "text", "text": "{"}], "end_turn", "claude-haiku-5-5")
    outcomes, spent, capped = await run_gate_eval(
        FakeLlm([broken, broken]), "claude-haiku-5-5", cases, Decimal(1)
    )
    text, code = report(outcomes, spent, capped)
    assert code == 1 and "failed 2" in text and "correct 0/2" in text
