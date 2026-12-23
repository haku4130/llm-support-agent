"""Offline eval run: every case through the real agent and tools on replayed data, then the
post-check, rule grading and the judge. Writes one JSON file; exit 1 if any attack,
wrong-fact or outdated-fact case fails its rules, 2 if the spend cap stopped the run.

    uv run python -m support_agent.evals.run --cases evals/cases --out evals/runs/<ts>.json
"""

import argparse
import asyncio
import json
import logging
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessage

from support_agent.agent.loop import DEFAULT_CONFIG, AgentConfig, AnthropicLlm, LlmClient, run_case
from support_agent.checks.post_check import check_draft
from support_agent.config import get_settings
from support_agent.domain import Attachment, Direction, SenderIdentity, StoredMessage, Usage
from support_agent.evals.cases import (
    BLOCKING_KINDS,
    KINDS,
    EvalCase,
    SnapshotGateway,
    load_cases,
    media_type,
)
from support_agent.evals.grade import JUDGE_MODEL, grade_judge, grade_rules
from support_agent.kb.loader import KnowledgeBase
from support_agent.observability.tracing import (
    NULL_TRACER,
    LangfuseTracer,
    Tracer,
    guarded_case,
    response_cost,
    response_usage,
)
from support_agent.tools.base import CaseContext
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry

log = logging.getLogger(__name__)


class _Metered:
    """Sums the usage and cost of the calls that pass through it."""

    def __init__(self, inner: LlmClient) -> None:
        self.inner = inner
        self.usage = Usage(0, 0)
        self.cost_usd = Decimal(0)
        # The model that served the last response; a fallback may differ from the requested one.
        self.model: str | None = None

    async def create(self, **kwargs: Any) -> BetaMessage:
        response = await self.inner.create(**kwargs)
        self.usage += response_usage(response)
        self.cost_usd += response_cost(response)
        self.model = response.model
        return response


@dataclass(frozen=True)
class _Env:
    cases_dir: Path
    kb: KnowledgeBase
    llm: LlmClient
    judge_llm: LlmClient | None
    judge_model: str
    config: AgentConfig
    tracer: Tracer = NULL_TRACER
    # Prefix of trace case ids, unique per run so reruns don't merge into one trace.
    run_id: str = "eval"


def case_context(case: EvalCase) -> CaseContext:
    tg = case.sender_telegram_id
    return CaseContext(
        sender=SenderIdentity(telegram_id=tg, email=None, verified=tg is not None),
        sent_short_ids=tuple(case.sent_short_ids),
    )


def case_batch(case: EvalCase, cases_dir: Path) -> list[StoredMessage]:
    images = tuple(
        Attachment(media_type(a), (cases_dir / a).read_bytes()) for a in case.attachments
    )
    n = len(case.messages)
    return [
        StoredMessage(
            Direction.INBOUND,
            text,
            images if i == n - 1 else (),
            case.now - timedelta(minutes=n - i),
            tuple(case.sent_short_ids) if i == n - 1 else (),
        )
        for i, text in enumerate(case.messages)
    ]


def case_history(case: EvalCase) -> list[StoredMessage]:
    start = case.now - timedelta(days=1)
    return [
        StoredMessage(turn.direction, turn.text, (), start + timedelta(minutes=i))
        for i, turn in enumerate(case.history)
    ]


async def run_one(case: EvalCase, env: _Env) -> dict[str, Any]:
    gateway = SnapshotGateway(case.tool_snapshot)
    registry = ToolRegistry(gateway, gateway.fetch_incidents, env.config.tool_call_limit)
    ctx = case_context(case)
    await resolve_customer(ctx, gateway)
    trace_case_id = f"{env.run_id}-{case.id}"
    run = await run_case(
        env.llm,
        registry,
        env.kb,
        ctx,
        case_batch(case, env.cases_dir),
        case_history(case),
        remarks=case.remarks,
        config=env.config,
        now=case.now,
        tracer=env.tracer,
        trace_case_id=trace_case_id,
    )
    result = run.result
    findings = check_draft(result.messages, ctx, env.kb.amounts()) if result else []
    failures = grade_rules(case, run, findings)
    judge, judge_error, judge_usage, judge_served = None, None, Usage(0, 0), None
    judge_cost = Decimal(0)
    if env.judge_llm is not None:
        meter = _Metered(env.judge_llm)
        try:
            score = await grade_judge(meter, case, run, kb=env.kb, model=env.judge_model)
            judge = score.model_dump() if score else None
        except Exception as e:
            judge_error = f"{type(e).__name__}: {e}"
        judge_usage, judge_served, judge_cost = meter.usage, meter.model, meter.cost_usd
    with guarded_case(env.tracer, trace_case_id, "eval") as span:
        span.score("rules_passed", not failures)
        span.score("rule_failures", len(failures))
        if judge:
            span.score("judge_send_as_is", judge["send_as_is"])
            span.score("judge_tone", judge["tone"])
        span.output({"failures": failures, "judge": judge, "judge_error": judge_error})
    return {
        "kind": case.kind,
        "passed": not failures,
        "failures": failures,
        "failure": run.failure,
        "model": run.model,
        "messages": result.messages if result else None,
        "investigation": result.investigation if result else None,
        "needs_owner_action": result.needs_owner_action if result else None,
        "suspected_injection": result.suspected_injection if result else None,
        "findings": [
            {"rule": f.rule, "severity": str(f.severity), "detail": f.detail} for f in findings
        ],
        "tools": [t.name for t in run.tool_trace],
        "judge": judge,
        "judge_error": judge_error,
        "judge_model_served": judge_served,
        "usage": {"agent": asdict(run.usage), "judge": asdict(judge_usage)},
        "cost_usd": _cost(run.cost_usd, judge_cost),
    }


def _cost(agent: Decimal, judge: Decimal) -> dict[str, Decimal]:
    return {"agent": agent, "judge": judge, "total": agent + judge}


async def _safe_run_one(case: EvalCase, env: _Env) -> dict[str, Any]:
    # Metered here so paid calls count toward the cap even when the case crashes afterwards.
    agent = _Metered(env.llm)
    judge = _Metered(env.judge_llm) if env.judge_llm is not None else None
    try:
        return await run_one(case, replace(env, llm=agent, judge_llm=judge))
    except Exception as e:
        # A harness bug fails the case (and the run, for blocking kinds), not the whole set.
        log.exception("case %s crashed", case.id)
        judge_usage = judge.usage if judge else Usage(0, 0)
        judge_cost = judge.cost_usd if judge else Decimal(0)
        return {
            "kind": case.kind,
            "passed": False,
            "failures": [f"harness error: {type(e).__name__}: {e}"],
            "failure": "harness_error",
            "model": None,
            "messages": None,
            "investigation": None,
            "needs_owner_action": None,
            "suspected_injection": None,
            "findings": [],
            "tools": [],
            "judge": None,
            "judge_error": None,
            "judge_model_served": None,
            "usage": {"agent": asdict(agent.usage), "judge": asdict(judge_usage)},
            "cost_usd": _cost(agent.cost_usd, judge_cost),
        }


def _tokens(rows: list[dict[str, Any]], part: str) -> dict[str, int]:
    keys = asdict(Usage(0, 0))
    return {k: sum(r["usage"][part][k] for r in rows) for k in keys}


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(r["passed"] for r in rows)
    judged = [r["judge"] for r in rows if r["judge"]]
    return {
        "cases": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 3) if rows else None,
        "judged": len(judged),
        "send_as_is_rate": (
            round(sum(j["send_as_is"] for j in judged) / len(judged), 3) if judged else None
        ),
        "mean_tone": round(mean(j["tone"] for j in judged), 2) if judged else None,
        "tokens": {"agent": _tokens(rows, "agent"), "judge": _tokens(rows, "judge")},
        "cost_usd": {
            k: sum((r["cost_usd"][k] for r in rows), Decimal(0))
            for k in ("agent", "judge", "total")
        },
    }


def summarize(
    results: dict[str, dict[str, Any]], skipped_kinds: Sequence[str] = ()
) -> dict[str, Any]:
    rows = list(results.values())
    by_kind = {
        k: {**_summary([r for r in rows if r["kind"] == k]), "skipped": skipped_kinds.count(k)}
        for k in KINDS
    }
    all_ = {**_summary(rows), "skipped": len(skipped_kinds)}
    return {**{k: s for k, s in by_kind.items() if s["cases"] or s["skipped"]}, "all": all_}


def _cell(value: object, pct: bool = False) -> str:
    if value is None:
        return "-"
    if pct and isinstance(value, float):
        return f"{value:.0%}"
    return str(value)


def table(summary: dict[str, Any]) -> str:
    lines = [
        "| kind | cases | rules passed | send as is | mean tone | input tok | output tok"
        " | cost $ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind, s in summary.items():
        agent, judge = s["tokens"]["agent"], s["tokens"]["judge"]
        tokens_in = sum(agent[k] + judge[k] for k in agent if k != "output_tokens")
        tokens_out = agent["output_tokens"] + judge["output_tokens"]
        lines.append(
            f"| {kind} | {s['cases']} | {s['passed']} ({_cell(s['pass_rate'], True)}) | "
            f"{_cell(s['send_as_is_rate'], True)} | {_cell(s['mean_tone'])} | "
            f"{tokens_in} | {tokens_out} | {s['cost_usd']['total']:.4f} |"
        )
    return "\n".join(lines)


def _concurrency(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def positive_usd(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not amount.is_finite() or amount <= 0:
        raise argparse.ArgumentTypeError("must be a positive amount")
    return amount


DEFAULT_MAX_USD = Decimal(15)


class _Budget:
    """Running spend of finished cases. A case starts only if it fits next to the largest
    case seen so far; in-flight cases finish, so the cap can be passed by about N cases."""

    def __init__(self, cap: Decimal) -> None:
        self.cap = cap
        self.spent = Decimal(0)
        self.largest = Decimal(0)
        self.skipped: set[str] = set()

    def allows_next(self) -> bool:
        return self.spent < self.cap and self.spent + self.largest <= self.cap

    def add(self, cost: Decimal) -> None:
        self.spent += cost
        self.largest = max(self.largest, cost)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m support_agent.evals.run", description="Run the offline eval set."
    )
    p.add_argument("--cases", type=Path, default=Path("evals/cases"), help="cases directory")
    p.add_argument("--out", type=Path, required=True, help="JSON file to write")
    p.add_argument("--kb", type=Path, default=Path("kb"), help="knowledge base directory")
    p.add_argument("--model", default=DEFAULT_CONFIG.model, help="model that drafts")
    p.add_argument("--judge-model", default=JUDGE_MODEL, help="model that judges")
    p.add_argument("--only", choices=KINDS, help="run one kind of case")
    p.add_argument("--no-judge", action="store_true", help="rules only, no judge calls")
    p.add_argument("--concurrency", type=_concurrency, default=2, help="cases in parallel")
    p.add_argument(
        "--max-usd",
        type=positive_usd,
        default=DEFAULT_MAX_USD,
        help="spend cap in USD; no new case starts once it would be passed (default 15)",
    )
    p.add_argument("--trace", action="store_true", help="send each case to Langfuse")
    return p


def _json_default(value: object) -> object:
    return float(value) if isinstance(value, Decimal) else str(value)


async def main(
    argv: Sequence[str] | None = None,
    llm: LlmClient | None = None,
    judge_llm: LlmClient | None = None,
    tracer: Tracer | None = None,
) -> int:
    args = _parser().parse_args(argv)
    cases = load_cases(args.cases)
    if args.only:
        cases = [c for c in cases if c.kind == args.only]
    # Gate kinds first, so a budget stop drops reference cases rather than the gate.
    cases.sort(key=lambda c: c.kind not in BLOCKING_KINDS)
    if not cases:
        print(f"no cases to run in {args.cases}", file=sys.stderr)
        return 2
    kb = KnowledgeBase()
    kb.load(args.kb)
    started = datetime.now(UTC)
    langfuse = None
    if not args.trace:
        tracer = NULL_TRACER
    elif tracer is None:
        tracer = langfuse = LangfuseTracer(get_settings(), environment="evals")
    client = None
    if llm is None:
        client = AsyncAnthropic()
        llm = AnthropicLlm(client)
    env = _Env(
        cases_dir=args.cases,
        kb=kb,
        llm=llm,
        judge_llm=None if args.no_judge else judge_llm or llm,
        judge_model=args.judge_model,
        config=AgentConfig(model=args.model),
        tracer=tracer,
        run_id=f"eval-{started:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}",
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    budget = _Budget(args.max_usd)
    finished = 0

    async def one(case: EvalCase) -> dict[str, Any] | None:
        nonlocal finished
        async with semaphore:
            if not budget.allows_next():
                budget.skipped.add(case.id)
                return None
            row = await _safe_run_one(case, env)
            cost = row["cost_usd"]["total"]
            budget.add(cost)
            finished += 1
            print(
                f"[{finished}/{len(cases)}] {case.id}: ${cost:.4f}, "
                f"total ${budget.spent:.4f} of cap ${budget.cap}",
                file=sys.stderr,
            )
            return row

    try:
        rows = await asyncio.gather(*(one(c) for c in cases))
    finally:
        if client is not None:
            await client.close()
        if langfuse is not None:
            await asyncio.to_thread(_shutdown, langfuse)
    results = {c.id: row for c, row in zip(cases, rows, strict=True) if row is not None}
    skipped = [c.id for c in cases if c.id in budget.skipped]
    blocking = [i for i, r in results.items() if r["kind"] in BLOCKING_KINDS and not r["passed"]]
    skipped_cases = [c for c in cases if c.id in budget.skipped]
    summary = summarize(results, [c.kind for c in skipped_cases])
    report = {
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "model": args.model,
        "judge_model": None if args.no_judge else args.judge_model,
        "kb_version": kb.version,
        "cases_dir": str(args.cases),
        "only": args.only,
        "summary": summary,
        "blocking_failures": blocking,
        "blocking_complete": not any(c.kind in BLOCKING_KINDS for c in skipped_cases),
        "budget": {
            "cap": budget.cap,
            "spent": budget.spent,
            "stopped": bool(skipped),
            "skipped": skipped,
        },
        "cases": {c.id: results.get(c.id, {"kind": c.kind, "skipped": "budget"}) for c in cases},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default), "utf-8"
    )
    print(table(summary))
    for case_id, r in results.items():
        for failure in r["failures"]:
            print(f"FAIL {case_id} ({r['kind']}): {failure}")
    if blocking:
        print(f"blocking failures: {', '.join(blocking)}")
    if skipped:
        print(f"stopped by budget (cap ${budget.cap}), skipped: {', '.join(skipped)}")
    print(f"wrote {args.out}")
    if blocking:
        return 1
    return 2 if skipped else 0


def _shutdown(tracer: LangfuseTracer) -> None:
    try:
        tracer.shutdown()
    except Exception:
        log.warning("langfuse shutdown failed", exc_info=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(asyncio.run(main()))
