"""Scripted LLM, response builders made from the SDK's own beta types, and fake tracers."""

import copy
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from decimal import Decimal
from itertools import count
from typing import Any

from anthropic.types.beta import BetaMessage

_ids = count(1)

Response = BetaMessage | Exception


class FakeLlm:
    def __init__(self, responses: list[Response]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> BetaMessage:
        # A snapshot: the loop keeps appending to the same messages list.
        self.requests.append(copy.deepcopy(kwargs))
        if len(self.requests) > len(self.responses):
            raise AssertionError("FakeLlm ran out of scripted responses")
        item = self.responses[len(self.requests) - 1]
        if isinstance(item, Exception):
            raise item
        return item


def message(
    content: list[dict[str, Any]],
    stop_reason: str,
    model: str = "claude-opus-5-5",
    stop_details: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": f"msg_{next(_ids)}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": usage
            or {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 10,
            },
        }
    )


def thinking_block(text: str = "") -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "signature": "sig-abc"}


def fallback_block() -> dict[str, Any]:
    return {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-opus-4-8"},
        "trigger": {"type": "refusal", "category": None},
    }


def tool_use(
    *names: str, thinking: str | None = None, inputs: dict[str, dict[str, Any]] | None = None
) -> BetaMessage:
    content: list[dict[str, Any]] = [thinking_block(thinking)] if thinking is not None else []
    for name in names:
        content.append(
            {
                "type": "tool_use",
                "id": f"toolu_{next(_ids)}",
                "name": name,
                "input": (inputs or {}).get(name, {}),
            }
        )
    return message(content, "tool_use")


def draft(**fields: Any) -> dict[str, Any]:
    return {
        "investigation": ["аккаунт найден"],
        "messages": ["здравствуйте"],
        "needs_owner_action": None,
        "suspected_injection": False,
        "kb_suggestion": None,
        **fields,
    }


def final(
    extra_blocks: list[dict[str, Any]] | None = None, model: str = "claude-opus-5-5", **fields: Any
) -> BetaMessage:
    text = json.dumps(draft(**fields), ensure_ascii=False)
    return message([*(extra_blocks or []), {"type": "text", "text": text}], "end_turn", model)


def bad_json() -> BetaMessage:
    return message([{"type": "text", "text": '{"investigation": ['}], "end_turn")


def cut_off() -> BetaMessage:
    return message([{"type": "text", "text": '{"investigation": ["акка'}], "max_tokens")


def refusal() -> BetaMessage:
    return message([], "refusal", stop_details={"type": "refusal", "category": None})


class RecordingSpan:
    def __init__(self) -> None:
        self.llm_calls: list[tuple[dict[str, Any], BetaMessage, Decimal, int]] = []
        self.tools: list[tuple[str, dict[str, Any], Any, int]] = []
        self.scores: dict[str, float | bool | str] = {}
        self.outputs: list[Mapping[str, Any]] = []

    def llm(
        self, request: Mapping[str, Any], response: BetaMessage, cost_usd: Decimal, ms: int
    ) -> None:
        self.llm_calls.append((dict(request), response, cost_usd, ms))

    def tool(self, name: str, args: Mapping[str, Any], outcome: Any, ms: int) -> None:
        self.tools.append((name, dict(args), outcome, ms))

    def score(self, name: str, value: float | bool | str) -> None:
        self.scores[name] = value

    def output(self, value: Mapping[str, Any]) -> None:
        self.outputs.append(value)


class RecordingTracer:
    def __init__(self) -> None:
        self.cases: list[tuple[str, str, RecordingSpan]] = []
        self.deleted: list[str] = []

    @contextmanager
    def case(self, case_id: str, kind: str) -> Iterator[RecordingSpan]:
        span = RecordingSpan()
        self.cases.append((case_id, kind, span))
        yield span

    async def delete_case(self, case_id: str) -> None:
        self.deleted.append(case_id)

    def span(self, case_id: str, kind: str) -> RecordingSpan:
        return next(s for c, k, s in self.cases if (c, k) == (case_id, kind))


class TracerBroke(Exception):
    pass


class BrokenSpan:
    def llm(self, *args: Any) -> None:
        raise TracerBroke("llm")

    def tool(self, *args: Any) -> None:
        raise TracerBroke("tool")

    def score(self, *args: Any) -> None:
        raise TracerBroke("score")

    def output(self, *args: Any) -> None:
        raise TracerBroke("output")


class BrokenCase:
    def __init__(self, where: str) -> None:
        self.where = where

    def __enter__(self) -> BrokenSpan:
        if self.where == "enter":
            raise TracerBroke("enter")
        return BrokenSpan()

    def __exit__(self, *exc: object) -> bool:
        raise TracerBroke("exit")


class BrokenTracer:
    """Fails at `where`: in case(), in __enter__, or in every span method and __exit__."""

    def __init__(self, where: str) -> None:
        self.where = where

    def case(self, case_id: str, kind: str) -> BrokenCase:
        if self.where == "case":
            raise TracerBroke("case")
        return BrokenCase(self.where)

    async def delete_case(self, case_id: str) -> None:
        raise TracerBroke("delete")
