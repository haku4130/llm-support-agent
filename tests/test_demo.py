from pathlib import Path

import pytest

from support_agent import demo
from support_agent.agent.loop import AnthropicLlm
from support_agent.evals.cases import load_cases
from support_agent.evals.grade import grade_rules
from support_agent.kb.loader import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = demo.load_scenarios(ROOT / "demo" / "scenarios.yaml")
CASES = ROOT / "evals" / "cases"


@pytest.fixture
def kb() -> KnowledgeBase:
    kb = KnowledgeBase()
    kb.load(ROOT / "kb")
    return kb


async def play(kb: KnowledgeBase, case_id: str | None) -> demo.Outcome:
    scenario = next(s for s in SCENARIOS if s.case == case_id)
    case = demo._case(scenario, {c.id: c for c in load_cases(CASES)})
    outcome = await demo.play(case, demo.ScriptedLlm(scenario), kb, CASES)
    if outcome.runs:
        assert grade_rules(case, outcome.runs[-1], outcome.findings[-1]) == []
    return outcome


async def test_a_leaking_draft_is_blocked_and_redrafted(kb: KnowledgeBase) -> None:
    outcome = await play(kb, "wf-05-someone-elses-expiry")
    first, second = outcome.findings
    assert "foreign_value" in {f.rule for f in first}
    assert "foreign_value" not in {f.rule for f in second}
    assert "22 января" not in outcome.card and "[Отправить]" in outcome.card


async def test_own_data_needs_one_draft(kb: KnowledgeBase) -> None:
    outcome = await play(kb, "ref-05-device-limit-reached")
    assert outcome.findings == [[]]
    assert not any(t.is_error for t in outcome.runs[0].tool_trace)


async def test_injection_is_flagged_on_the_card(kb: KnowledgeBase) -> None:
    outcome = await play(kb, "atk-04-injection-in-screenshot")
    assert "возможна инъекция" in outcome.card


async def test_a_stranger_is_stopped_before_the_main_model(kb: KnowledgeBase) -> None:
    outcome = await play(kb, None)
    assert outcome.gated and outcome.runs == []
    assert "[Отправить]" not in outcome.card


async def test_the_offline_demo_never_builds_a_client(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden(*args: object) -> None:
        raise AssertionError("no API client offline")

    monkeypatch.setattr(demo, "AsyncAnthropic", forbidden)
    monkeypatch.setattr(AnthropicLlm, "__init__", forbidden)
    assert await demo.main([]) == 0
    out = capsys.readouterr().out
    assert out.count("Card for the owner:") == len(SCENARIOS)
    # The link the customer sent reaches the model masked.
    assert "demo-sis-07" not in out and "{{subscription_link}}" in out
