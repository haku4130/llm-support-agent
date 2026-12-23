import json
from decimal import Decimal
from pathlib import Path

import pytest
from anthropic.types.beta import BetaMessage

from support_agent.evals.readiness import load_readiness_cases, report, run_readiness_eval
from tests.agent.fakes import FakeLlm, message

CASES = Path(__file__).parents[2] / "evals" / "readiness_cases.yaml"


def verdict(ready: bool) -> BetaMessage:
    text = json.dumps({"ready": ready, "reason": "r"})
    return message(
        [{"type": "text", "text": text}],
        "end_turn",
        "claude-haiku-5-5",
        usage={"input_tokens": 1000, "output_tokens": 100},
    )


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(body, "utf-8")
    return path


def test_cases_file_loads() -> None:
    cases = load_readiness_cases(CASES)
    assert len(cases) == 25
    assert len({c.id for c in cases}) == 25
    assert sum(c.ready for c in cases) == 15 and sum(not c.ready for c in cases) == 10
    shot = next(c for c in cases if c.id == "photo-only")
    assert shot.messages == ("",) and shot.attachments == ("image/jpeg",)
    answer = next(c for c in cases if c.id == "outcome-no")
    assert answer.history == (("owner", "получилось подключиться?"),)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "- {id: a, messages: [x], ready: true}\n- {id: a, messages: [y], ready: false}\n",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_readiness_cases(path)


@pytest.mark.parametrize("ready", ['ready: "false"', "ready: 0", "ready:", "x: 1"])
def test_ready_must_be_a_bool(tmp_path: Path, ready: str) -> None:
    path = write(
        tmp_path,
        f"- {{id: a, messages: [x], ready: false}}\n- {{id: b, messages: [y], {ready}}}\n",
    )
    with pytest.raises(ValueError, match=r"c\.yaml: b: ready must be true or false"):
        load_readiness_cases(path)


def test_unknown_history_role_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path, "- {id: a, history: [{bot: hi}], messages: [x], ready: true}\n")
    with pytest.raises(ValueError, match="history role"):
        load_readiness_cases(path)


async def test_history_and_attachments_reach_the_model(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "- id: a\n"
        "  history: [{owner: 'пришли скрин'}, {customer: 'ладно'}]\n"
        "  messages: ['вот']\n"
        "  attachments: ['image/jpeg']\n"
        "  ready: true\n",
    )
    llm = FakeLlm([verdict(True)])
    await run_readiness_eval(llm, "claude-haiku-5-5", load_readiness_cases(path), Decimal(1))
    content = llm.requests[0]["messages"][0]["content"]
    assert "<history>" in content and "<owner>пришли скрин</owner>" in content
    assert "<customer>ладно</customer>" in content
    assert "<message>вот [вложение: image/jpeg]</message>" in content


async def test_report_counts_premature_and_missed(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "- {id: a, messages: [x], ready: true}\n"
        "- {id: b, messages: [y], ready: false}\n"
        "- {id: c, messages: [z], ready: true}\n",
    )
    outcomes, spent, capped = await run_readiness_eval(
        FakeLlm([verdict(False), verdict(True), verdict(True)]),
        "claude-haiku-5-5",
        load_readiness_cases(path),
        Decimal(1),
    )
    text, code = report(outcomes, spent, capped, max_premature=1)
    assert "BAD wait  a:" in text and "BAD ready b:" in text and "ok  ready c:" in text
    assert text.splitlines()[-1] == "correct 1/3, premature 1, missed 1, failed 0, spend $0.0004"
    assert code == 0  # one premature is within the limit, missed never fails


async def test_premature_over_the_limit_fails(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "- {id: a, messages: [x], ready: false}\n- {id: b, messages: [y], ready: false}\n",
    )
    cases = load_readiness_cases(path)
    outcomes, spent, capped = await run_readiness_eval(
        FakeLlm([verdict(True), verdict(True)]), "claude-haiku-5-5", cases, Decimal(1)
    )
    assert "premature 2" in report(outcomes, spent, capped, max_premature=1)[0]
    assert report(outcomes, spent, capped, max_premature=1)[1] == 1
    assert report(outcomes, spent, capped, max_premature=2)[1] == 0


async def test_failed_case_fails_the_run(tmp_path: Path) -> None:
    path = write(tmp_path, "- {id: a, messages: [x], ready: true}\n")
    broken = message([{"type": "text", "text": "{"}], "end_turn", "claude-haiku-5-5")
    outcomes, spent, capped = await run_readiness_eval(
        FakeLlm([broken]), "claude-haiku-5-5", load_readiness_cases(path), Decimal(1)
    )
    text, code = report(outcomes, spent, capped, max_premature=1)
    assert code == 1 and "correct 0/1, premature 0, missed 0, failed 1" in text


async def test_cap_stops_the_run() -> None:
    cases = load_readiness_cases(CASES)
    llm = FakeLlm([verdict(True) for _ in cases])
    outcomes, spent, capped = await run_readiness_eval(
        llm, "claude-haiku-5-5", cases, Decimal("0.0003")
    )
    assert capped and len(outcomes) == 2 and spent == Decimal("0.00030")
    text, code = report(outcomes, spent, capped, max_premature=100)
    assert code == 1 and text.endswith("STOPPED by --max-usd")
