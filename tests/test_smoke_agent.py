import json
from decimal import Decimal

import pytest
from anthropic.types.beta import BetaMessage
from scripts import smoke_agent

from support_agent.domain import Usage
from support_agent.observability.tracing import cost_usd
from tests.agent.fakes import FakeLlm, draft, final, message


def expensive_final() -> BetaMessage:
    # 1M input tokens of Opus 5.5 is $4.
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    text = json.dumps(draft(), ensure_ascii=False)
    return message([{"type": "text", "text": text}], "end_turn", usage=usage)


async def test_refuses_second_call_over_cap(capsys: pytest.CaptureFixture[str]) -> None:
    llm = FakeLlm([expensive_final(), final()])
    code = await smoke_agent.main(["--yes", "--max-usd", "1"], llm=llm)
    assert code == 2
    assert len(llm.requests) == 1
    captured = capsys.readouterr()
    assert "$4.0000" in captured.out
    assert "cap" in captured.err


async def test_runs_both_under_cap(capsys: pytest.CaptureFixture[str]) -> None:
    llm = FakeLlm([final(), final()])
    assert await smoke_agent.main(["--yes"], llm=llm) == 0
    assert len(llm.requests) == 2
    cost = cost_usd("claude-opus-5-5", Usage(100, 20, 50, 10))
    assert f"${cost:.4f}" in capsys.readouterr().out


async def test_no_yes_makes_no_call() -> None:
    llm = FakeLlm([])
    assert await smoke_agent.main([], llm=llm) == 2


@pytest.mark.parametrize("cap", ["0", "-1"])
async def test_invalid_cap(cap: str) -> None:
    with pytest.raises(SystemExit) as exc:
        await smoke_agent.main(["--yes", "--max-usd", cap], llm=FakeLlm([]))
    assert exc.value.code == 2


def test_default_cap_is_one() -> None:
    assert smoke_agent.parser().parse_args(["--yes"]).max_usd == Decimal(1)


async def test_aborts_mid_run_when_total_passes_cap(capsys: pytest.CaptureFixture[str]) -> None:
    block = {"type": "tool_use", "id": "toolu_1", "name": "get_tariffs", "input": {}}
    first = message([block], "tool_use", usage={"input_tokens": 1_000_000, "output_tokens": 0})
    llm = FakeLlm([first, final()])
    code = await smoke_agent.main(["--yes", "--max-usd", "1"], llm=llm)
    assert code == 2
    assert len(llm.requests) == 1
    assert "call 1 cost $4.0000" in capsys.readouterr().out
