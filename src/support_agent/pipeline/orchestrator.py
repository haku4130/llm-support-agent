"""Case lifecycle: batching, drafting with post-check, cards, sending, owner replies and
recovery."""

import asyncio
import logging
import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from support_agent.agent.gate import GateResult, classify
from support_agent.agent.loop import DEFAULT_CONFIG, AgentConfig, AgentRun, LlmClient, run_case
from support_agent.agent.readiness import READINESS_HISTORY, assess
from support_agent.agent.schema import DraftResult, KbSuggestion
from support_agent.cards.render import STALE_CARD, STATUS_LABELS, CardView, case_ref, draft_rev
from support_agent.channels.base import ChannelAdapter, ChannelSink, SendResult
from support_agent.checks.post_check import SUBSCRIPTION_PLACEHOLDER, Finding, Severity, check_draft
from support_agent.data.gateway import Gateway
from support_agent.db.models import OPEN_STATUSES
from support_agent.db.repo import REOPENABLE_STATUSES, Case, Repo
from support_agent.domain import (
    CaseKind,
    CaseStatus,
    Channel,
    InboundMessage,
    OwnerReply,
    StoredMessage,
    Usage,
)
from support_agent.evals.recorder import RecordingGateway
from support_agent.kb.editor import KbEditError, KbPushFailed, kb_line
from support_agent.kb.loader import KnowledgeBase
from support_agent.observability.tracing import NULL_TRACER, Tracer
from support_agent.observability.weekly import maybe_send_weekly
from support_agent.pii import mask_text
from support_agent.pipeline.followups import activity_since, process_followups
from support_agent.pipeline.noise import is_noise
from support_agent.tools.base import CaseContext, IncidentSource
from support_agent.tools.customer import resolve_customer
from support_agent.tools.registry import ToolRegistry
from support_agent.weeks import day_key, local_midnight, week_key

log = logging.getLogger(__name__)

MAX_ROUNDS = 5
# Due cases drafted at once by a tick.
PARALLEL_DRAFTS = 2
# The owner writes in bursts: a reply this soon after the previous one continues it.
REPLY_SERIES = timedelta(seconds=60)
TOOL_CONTENT_BYTES = 2048
PENDING_LINE = "клиент дописал, обновляю черновик"
CAPPED_LINE = "клиент продолжает писать, черновик обновлю"
# Drafts in a row that ended with the process (out of memory, say) before one was stored.
MAX_DRAFT_ATTEMPTS = 3
CRASHED_LINE = f"черновик не удался {MAX_DRAFT_ATTEMPTS} раза подряд, ответьте вручную"
RESTARTED_LINE = "сервис перезапускался во время отправки, проверьте чат"
REWORK_LINE = "перерабатываю черновик по замечанию"
REFUSED_LINE = "отправка невозможна: "
FOREIGN_LINK = "черновик подставляет ссылку подписки клиента, а в деле чужая подписка"
DRAFT_CHANGED = "черновик изменился, проверьте карточку"
NOT_CUSTOMER_MID_DRAFT = "черновик ещё пишется, нажмите после обновления карточки"
NOT_CUSTOMER_SENDING = "идёт отправка, нажмите после неё"
NOT_CUSTOMER_GONE = "кейса уже нет: чат исключён"
NOT_CUSTOMER_RETRY = "не получилось, нажмите ещё раз"
REMARK_REJECTED = "замечание не принято: идёт отправка или карточка закрыта"
REMARK_QUEUED = "замечание учту в следующем черновике"
KB_NOT_WIRED = "правки базы не подключены"
KB_UNAVAILABLE = "правка базы недоступна для этой карточки"
KB_NO_REMARK = "правка базы предлагается только по замечанию владельца"
KB_INJECTION = "правка базы недоступна: в деле возможна инъекция"
KB_ALREADY = "правка базы уже принята"
NEW_CHAT_CAPPED = "лимит черновиков для нового собеседника на сегодня"
GATED_LINE = "похоже, не вопрос по VPN: черновик не писался"
GATE_INVESTIGATION = "фильтр нового чата: "
ANSWER_LINE = "пишу черновик без фильтра"
ANSWER_QUEUED = "черновик без фильтра будет в следующем раунде"
ANSWER_REJECTED = "черновик не начат: карточка закрыта"
ANSWER_RUNNING = "черновик уже пишется"
REOPEN_LINE = "пишу черновик после вашего ответа"
REOPEN_STALE = "клиент написал снова: черновик будет в новой карточке"
REOPEN_BUSY = "прошлый черновик ещё дописывается, нажмите через минуту"
# Case ids whose owner asked for a draft past the new-chat filter.
GATE_OVERRIDE = "gate_override"
# The trace["gate"] of a case the filter stopped; any other value means a draft was written.
GATE_STOPPED = "stopped"
SPEND_PAUSED = (
    "дневной лимит расходов ${limit} исчерпан, черновики приостановлены до завтра; "
    "поднять лимит: DAILY_SPEND_LIMIT_USD"
)
# service_state keys: trace deletions still to do after Не клиент, and cards published but
# not yet attached to their case (case id -> card message id).
PENDING_TRACE_DELETE = "pending_trace_delete"
PENDING_PUBLISH = "pending_publish"
# Не клиент cards whose one-line edit failed (card message id -> what the line needs).
PENDING_REDUCTIONS = "pending_reductions"
FOLLOWUP_FAILED = "активность после ответа не проверена: внутренняя ошибка"
CLOSED_LINES = {
    s: STATUS_LABELS[s]
    for s in (
        CaseStatus.SENT,
        CaseStatus.OWNER_REPLIED,
        CaseStatus.DISMISSED,
        CaseStatus.NOT_CUSTOMER,
        CaseStatus.SUPERSEDED,
    )
}


class CardSink(Protocol):
    async def publish(self, case: Case, view: CardView) -> int: ...

    async def update(self, message_id: int, view: CardView) -> None: ...

    async def notify(self, text: str) -> None: ...

    async def notify_strict(self, text: str) -> None: ...


class KbAcceptor(Protocol):
    async def accept(self, suggestion: KbSuggestion) -> str: ...


Ack = Callable[[], Awaitable[None]]


Draft = tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _clip(text: str, limit: int = TOOL_CONTENT_BYTES) -> str:
    data = text.encode()
    return text if len(data) <= limit else data[:limit].decode(errors="ignore")


def _blocks(findings: Sequence[Finding]) -> list[Finding]:
    return [f for f in findings if f.severity is Severity.BLOCK]


def _stored_findings(case: Case) -> list[Finding]:
    return [Finding(f["rule"], Severity(f["severity"]), f["detail"]) for f in case.findings or []]


def _spaced(text: str) -> str:
    return " ".join(text.split())


def _needs_link(messages: Sequence[str]) -> bool:
    return any(SUBSCRIPTION_PLACEHOLDER in m for m in messages)


def _undelivered(case: Case, templates: Sequence[str]) -> list[str]:
    return [t for i, t in enumerate(templates) if i not in case.delivered_parts]


class _Refused(Exception):
    """A send that must not start; the message is the reason shown on the card."""


class _NewChatCapped(Exception):
    """A sender without an account has had today's drafts."""


def _draft_json(result: DraftResult | None, failure: str | None) -> dict[str, Any]:
    if result is None:
        result = DraftResult(
            investigation=[],
            messages=[],
            needs_owner_action=None,
            suspected_injection=False,
            kb_suggestion=None,
        )
    return {**result.model_dump(), "failure": failure}


def _findings_json(findings: Sequence[Finding]) -> list[dict[str, Any]]:
    return [{"rule": f.rule, "severity": str(f.severity), "detail": f.detail} for f in findings]


def _message_json(msg: StoredMessage) -> dict[str, Any]:
    return {
        "direction": str(msg.direction),
        "text": msg.text,
        "created_at": msg.created_at.isoformat(),
        "attachments": [a.media_type for a in msg.attachments],
    }


def _kb_offer(case: Case) -> KbSuggestion | None:
    """The draft's KB suggestion as it would be committed. Offered only after an owner remark
    and never on a suspected injection; ValueError when its text can't be committed."""
    draft = case.draft or {}
    raw = draft.get("kb_suggestion")
    if raw is None or not case.remarks or draft.get("suspected_injection"):
        return None
    suggestion = KbSuggestion.model_validate(raw)
    return KbSuggestion(file=suggestion.file, text=kb_line(suggestion.text))


class Orchestrator(ChannelSink):
    """Assumes a single running instance (one compose service): `recover` requeues every
    DRAFTING case at startup and card writes are serialised by in-process locks."""

    def __init__(
        self,
        *,
        repo: Repo,
        llm: LlmClient,
        gateway: Gateway,
        incidents: IncidentSource,
        kb: KnowledgeBase,
        cards: CardSink,
        ref_key: bytes,
        subscription_base_url: str,
        config: AgentConfig = DEFAULT_CONFIG,
        tracer: Tracer = NULL_TRACER,
        now: Callable[[], datetime] = _utcnow,
        adapter: ChannelAdapter | None = None,
        kb_editor: KbAcceptor | None = None,
        weekly: bool = True,
        daily_spend_limit: Decimal | None = None,
        new_chat_daily_drafts: int | None = None,
        gate_model: str | None = None,
        readiness_model: str | None = None,
        chat_link: Callable[[str], Awaitable[str]] | None = None,
    ) -> None:
        """`chat_link` gives a Telegram DM thread the link that opens its chat."""
        self._repo = repo
        self._chat_link = chat_link
        self._llm = llm
        self._gateway = gateway
        self._kb = kb
        self._cards = cards
        self._ref_key = ref_key
        self._subscription_base_url = subscription_base_url
        self._config = config
        self._tracer = tracer
        self._now = now
        self.adapter = adapter
        self._incidents = incidents
        self._kb_editor = kb_editor
        self._weekly = weekly
        self._daily_spend_limit = daily_spend_limit
        self._new_chat_daily_drafts = new_chat_daily_drafts
        self._gate_model = gate_model or None
        self._readiness_model = readiness_model or None
        self._kb_lock = asyncio.Lock()
        self._drafting = asyncio.Semaphore(PARALLEL_DRAFTS)
        self._card_locks: weakref.WeakValueDictionary[int, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        # Cards published whose id didn't reach the case row; the retry reuses them. Also
        # kept in service_state, so a restart reuses them too.
        self._unattached: dict[int, int] = {}
        # Не клиент cards whose one-line edit failed; their case rows are gone.
        self._reductions: dict[int, CardView] = {}
        # Cases with a draft round running here; a reopen waits until it is done.
        self._running_drafts: set[int] = set()
        # Readiness verdicts in flight; settle waits for them.
        self._readiness_tasks: set[asyncio.Task[None]] = set()

    def now(self) -> datetime:
        return self._now()

    # channel events

    async def on_message(self, msg: InboundMessage) -> None:
        noise = is_noise(msg.text, bool(msg.attachments))
        case = await self._repo.add_inbound(msg, is_noise=noise)
        # A drafted case has a card, or one pending: it loses the send button at once.
        if case and case.draft is not None and case.status is not CaseStatus.AWAITING_OWNER:
            capped = case.status_line == NEW_CHAT_CAPPED
            await self._write_card(case.id, status_line=None if capped else PENDING_LINE)
        if (
            self._readiness_model is not None
            and case is not None
            and not noise
            and case.kind is CaseKind.REPLY
            and case.status is CaseStatus.COLLECTING
        ):
            # In the background: the next message must not wait for the model.
            task = asyncio.create_task(self._assess_readiness(case.id, msg.received_at))
            self._readiness_tasks.add(task)
            task.add_done_callback(self._readiness_tasks.discard)

    async def _assess_readiness(self, case_id: int, received_at: datetime) -> None:
        """Never raises: on any error the case keeps its silence pause."""
        try:
            if await self._spend_reached(self._now()):
                return
            batch = await self._repo.load_batch(case_id, data=False)
            if not batch:
                # Не клиент deleted the chat meanwhile.
                return
            history = await self._repo.load_history(case_id, limit=READINESS_HISTORY)
            result = await assess(
                self._llm, self._readiness_model or "", batch, history, self._tracer, str(case_id)
            )
            await self._count_spend(result.cost_usd)
            await self._repo.bump_counter(
                f"readiness_spend:{week_key(self._now())}", result.cost_usd
            )
            case = await self._repo.get(case_id)
            if case is None or case.status is CaseStatus.NOT_CUSTOMER:
                # Не клиент during the call: its span was written after the traces were deleted.
                await self._keep_trace_delete(case_id)
                return
            entry = {
                "at": received_at.isoformat(),
                "ready": result.ready,
                "reason": result.reason,
                "ms": result.ms,
                "cost_usd": str(result.cost_usd),
                "model": result.model,
                "failure": result.failure,
            }
            started = await self._repo.record_readiness(
                case_id,
                inbound_seen=len(batch),
                received_at=received_at,
                entry=entry,
                start=result.ready,
            )
            log.info(
                "readiness case %s: ready=%s started=%s failure=%s ms=%s",
                case_id,
                result.ready,
                started,
                result.failure,
                result.ms,
            )
        except Exception:
            log.exception("readiness of case %s failed", case_id)

    async def settle(self, timeout: float | None = None) -> None:  # noqa: ASYNC109
        """Waits for the readiness verdicts in flight. With a timeout, the ones still running
        after it are cancelled: at shutdown a verdict is worth nothing."""
        if timeout is not None and self._readiness_tasks:
            await asyncio.wait(self._readiness_tasks, timeout=timeout)
        while self._readiness_tasks:
            if timeout is not None:
                for task in tuple(self._readiness_tasks):
                    task.cancel()
            await asyncio.gather(*self._readiness_tasks, return_exceptions=True)

    async def on_owner_reply(self, reply: OwnerReply) -> None:
        if await self._caught_up_part(reply):
            return
        text = mask_text(reply.text)
        stored = await self._repo.add_outbound(
            reply.thread_id,
            reply.channel,
            text,
            case_id=None,
            external_id=reply.external_id,
            sent_at=reply.sent_at,
        )
        if not stored:
            return
        latest = await self._repo.latest_case(reply.thread_id)
        closed = None
        if latest and latest.status in OPEN_STATUSES and not latest.sending:
            closed = await self._repo.close(
                latest.id, CaseStatus.OWNER_REPLIED, only_from=OPEN_STATUSES
            )
        source = "owner_reply"
        if closed is None:
            closed = await self._repo.mark_replied_after_dismiss(
                reply.thread_id, reply.channel, reply.sent_at
            )
            source = "dismissed_then_replied"
        if closed is None:
            try:
                await self._repo.extend_reply_series(
                    reply.thread_id, reply.channel, reply.sent_at, REPLY_SERIES
                )
            except Exception:
                log.exception("extending the owner's reply series failed")
            return
        await self._write_card(closed.id)
        if (closed.draft or {}).get("gated"):
            # No draft to compare the reply with, and likely a private chat.
            return
        try:
            await self._repo.add_eval_candidate(
                closed.id, await self._eval_input(closed, before=reply.sent_at), text, source
            )
        except Exception:
            log.exception("eval candidate for case %s failed", closed.id)

    async def _caught_up_part(self, reply: OwnerReply) -> bool:
        """A part of our own send that a crash, or a send that raised after delivery, left
        unrecorded comes back from Telegram as if the owner wrote it. Matched against the
        parts not yet recorded, link filled in, it is recorded as that part. Only a case the
        owner could send, or one whose send a restart cut off and the customer reopened: in
        any other the draft is old, and the same text is the owner's own reply."""
        case = await self._repo.latest_case(reply.thread_id)
        if case is None or case.status not in OPEN_STATUSES or case.channel != reply.channel:
            return False
        if case.status is not CaseStatus.AWAITING_OWNER and case.status_line != RESTARTED_LINE:
            return False
        templates = list((case.draft or {}).get("messages") or [])
        said = _spaced(reply.text)
        link: str | None = None
        for index, template in enumerate(templates):
            if index in case.delivered_parts:
                continue
            if SUBSCRIPTION_PLACEHOLDER in template:
                if link is None:
                    link = await self._caught_up_link(case)
                if not link:
                    continue
            if _spaced(template.replace(SUBSCRIPTION_PLACEHOLDER, link or "")) != said:
                continue
            recorded = await self._repo.record_sent_part(
                case.id, index, template, reply.external_id, reply.sent_at
            )
            if recorded.sent_count == len(templates) and await self._repo.begin_send(case.id):
                result = SendResult(len(templates), len(templates))
                await self._repo.finish_send(case.id, result, self._now())
            await self._write_card(case.id)
            return True
        return False

    async def _caught_up_link(self, case: Case) -> str:
        try:
            return await self._own_link(case) or ""
        except Exception:
            log.exception("resolving the link of case %s failed", case.id)
            return ""

    async def _eval_input(
        self, case: Case, *, own_parts: bool = True, before: datetime | None = None
    ) -> dict[str, Any]:
        """The case as the model saw it, without the reference answer."""
        batch = await self._repo.load_batch(case.id, data=False)
        history = await self._repo.load_history(case.id, own_parts=own_parts, before=before)
        trace = case.trace or {}
        return {
            "batch": [_message_json(m) for m in batch],
            "history": [_message_json(m) for m in history],
            "tools": trace.get("tools", []),
            "snapshot": trace.get("snapshot", {}),
            "sent_short_ids": list(dict.fromkeys(i for m in batch for i in m.subscription_ids)),
            # Stays in the DB; the harvest replaces it with a fake id.
            "sender_telegram_id": case.sender.telegram_id,
        }

    # ticks

    async def tick(self, now: datetime) -> None:
        for card in list(self._reductions):
            await self._retry_reduction(card)
        await self._retry_trace_deletes()
        for case_id in await self._repo.pending_cards():
            await self._write_card(case_id)
        # One batch a tick: a backlog drafted in one tick would outlast the hung-tick limit,
        # and past the spend limit the overshoot stays within a batch.
        if not await self._spend_paused(now):
            claimed = await self._repo.claim_due(now, PARALLEL_DRAFTS)
            await asyncio.gather(*(self._draft_limited(case.id) for case in claimed))
            if room := PARALLEL_DRAFTS - len(claimed):
                await process_followups(self, self._repo, now, limit=room)
        if self._weekly:
            await maybe_send_weekly(self._repo, self._cards, now)

    async def _draft_limited(self, case_id: int) -> None:
        async with self._drafting:
            await self.draft_case(case_id)

    async def _spend_paused(self, now: datetime) -> bool:
        """Past today's spend limit nothing new is drafted: due cases keep collecting. The
        cards topic hears of it once a day."""
        if not await self._spend_reached(now):
            return False
        marker = f"spend_notice:{day_key(now)}"
        try:
            if await self._repo.get_state(marker) is None:
                limit = self._daily_spend_limit
                await self._cards.notify_strict(SPEND_PAUSED.format(limit=limit))
                await self._repo.set_state(marker, True)
        except Exception:
            log.exception("the spend limit notice failed, retrying on tick")
        return True

    async def _spend_reached(self, now: datetime) -> bool:
        limit = self._daily_spend_limit
        return limit is not None and await self._repo.get_counter(f"spend:{day_key(now)}") >= limit

    async def recover(self, stale_after: timedelta = timedelta(0)) -> None:
        """Startup only: a draft has no fencing token, so nothing requeues while running.
        With a single instance every DRAFTING case at startup is an interrupted one."""
        await self._load_unattached()
        await self._load_reductions()
        failed = _draft_json(None, "repeated_crash")
        for case_id in await self._repo.give_up_drafting(MAX_DRAFT_ATTEMPTS, failed):
            await self._write_card(case_id, status_line=CRASHED_LINE)
        await self._repo.requeue_stale_drafting(
            stale_after, self._now(), max_attempts=MAX_DRAFT_ATTEMPTS
        )
        for case in await self._repo.clear_stuck_sending():
            await self._write_card(case.id, status_line=RESTARTED_LINE)

    # owner actions

    async def case_by_card_message(self, message_id: int) -> Case | None:
        return await self._repo.case_by_card_message(message_id)

    async def refresh_card(self, case_id: int) -> None:
        await self._write_card(case_id)

    async def send_case(self, case_id: int, rev: str, ack: Ack | None = None) -> str | None:
        """At most one send per case runs: begin_send is a compare-and-set. `rev` names the
        draft the owner saw; another draft is not sent. Delivered parts are recorded one by
        one, so a retry, after a failure or a restart, sends only the others. A send that can't
        start refreshes the card and returns the refusal; `ack` runs once the send is taken."""
        case = await self._repo.begin_send(case_id)
        if case is None:
            await self._write_card(case_id)
            return STALE_CARD
        if ack is not None:
            try:
                await ack()
            except Exception:
                log.exception("acking the send of case %s failed", case_id)
        templates = list((case.draft or {}).get("messages") or [])
        delivered: set[int] = set()

        async def on_part(index: int, external_id: str | None) -> None:
            delivered.add(index)
            # The template, not the filled link: stored text must not hold the link.
            await self._repo.record_sent_part(
                case_id, index, templates[index], external_id, self._now()
            )

        try:
            adapter, texts = await self._prepare_send(case, templates, rev)
        except Exception as e:
            if not isinstance(e, _Refused):
                log.exception("preparing the send of case %s failed", case_id)
            reason = str(e) or type(e).__name__
            await self._repo.finish_send(
                case_id,
                SendResult(len(case.delivered_parts), len(templates), reason),
                self._now(),
                delivered=(),
            )
            await self._write_card(case_id, status_line=REFUSED_LINE + reason)
            return None
        try:
            result = await adapter.send(
                case.thread_id, texts, skip=frozenset(case.delivered_parts), on_part=on_part
            )
        except Exception as e:
            log.exception("sending case %s failed", case_id)
            sent = len(delivered | set(case.delivered_parts))
            result = SendResult(sent, len(templates), str(e) or type(e).__name__)
        stored = await self._repo.finish_send(case_id, result, self._now(), delivered=delivered)
        if stored.status is not CaseStatus.SENT:
            error = result.error or "не все сообщения доставлены"
            line = f"отправлено {len(stored.delivered_parts)} из {len(templates)}: {error}"
            await self._write_card(case_id, status_line=line)
            return None
        await self._write_card(case_id)
        if stored.remarks:
            try:
                eval_input = await self._eval_input(stored, own_parts=False)
                await self._repo.add_eval_candidate(
                    case_id,
                    {**eval_input, "remarks": list(stored.remarks)},
                    "\n\n".join(templates),
                    "remark",
                )
            except Exception:
                log.exception("eval candidate for case %s failed", case_id)
        return None

    async def _prepare_send(
        self, case: Case, templates: list[str], rev: str
    ) -> tuple[ChannelAdapter, list[str]]:
        """Checks again what the card showed: the button may be stale."""
        if rev != draft_rev(templates):
            raise _Refused(DRAFT_CHANGED)
        adapter = self.adapter
        if adapter is None or adapter.channel != case.channel:
            raise _Refused("канал не подключён")
        if not templates:
            raise _Refused("в черновике нет сообщений")
        if (case.draft or {}).get("failure"):
            raise _Refused("черновик не готов")
        if _blocks(_stored_findings(case)):
            raise _Refused("в черновике есть блокирующие замечания")
        if not _needs_link(_undelivered(case, templates)):
            return adapter, templates
        if (case.trace or {}).get("foreign_lookup"):
            raise _Refused("в деле чужая подписка, ссылку клиента не подставляю")
        link = await self._own_link(case)
        if link is None:
            raise _Refused("не удалось получить ссылку подписки клиента")
        return adapter, [t.replace(SUBSCRIPTION_PLACEHOLDER, link) for t in templates]

    async def _own_link(self, case: Case) -> str | None:
        """The sender's own subscription, resolved afresh; never a link from the messages."""
        ctx = CaseContext(sender=case.sender)
        await resolve_customer(ctx, self._gateway)
        if ctx.link_id is None or not ctx.is_own_subscription:
            return None
        return self._subscription_base_url.rstrip("/") + "/" + ctx.link_id

    async def accept_kb(self, case_id: int, ack: Ack | None = None) -> str | None:
        """Принять правку базы: commits the draft's KB suggestion once and shows the outcome in
        the card's status line. Returns a refusal for the owner; `ack` runs before the slow
        commit and push. Serialised, so a double tap commits once."""
        async with self._kb_lock:
            case = await self._repo.get(case_id)
            if case is None or case.status is not CaseStatus.AWAITING_OWNER:
                return KB_UNAVAILABLE
            draft = case.draft or {}
            raw = draft.get("kb_suggestion")
            if raw is None:
                return KB_UNAVAILABLE
            if draft.get("kb_accepted"):
                return KB_ALREADY
            try:
                suggestion = _kb_offer(case)
            except ValueError as e:
                return str(e)
            if suggestion is None:
                return KB_INJECTION if draft.get("suspected_injection") else KB_NO_REMARK
            if self._kb_editor is None:
                return KB_NOT_WIRED
            if ack is not None:
                await ack()
            sha: str | None = None
            try:
                sha = await self._kb_editor.accept(suggestion)
                line = f"правка базы принята: {sha[:7]}"
            except KbPushFailed as e:
                sha = e.sha
                line = f"правка закоммичена локально, push не прошёл: {e.stderr_tail}"
            except (ValueError, KbEditError) as e:
                line = str(e) or "правка базы отклонена"
            except Exception as e:
                log.exception("KB edit of case %s failed", case_id)
                line = f"правка базы не принята: {type(e).__name__}"
            if sha is not None:
                await self._repo.set_kb_accepted(case_id, raw, sha)
            await self._write_card(case_id, status_line=line)
            return None

    async def answer_anyway(self, case_id: int, ack: Ack | None = None) -> str | None:
        """Всё же ответить: drafts a case the new-chat filter stopped, or one the owner's own
        reply or Отвечу сам closed. Never raises; returns a note for the owner when the draft
        can't start now, and runs `ack` once it starts."""
        try:
            case = await self._repo.get(case_id)
            if case is not None and case.status in REOPENABLE_STATUSES:
                return await self._reopen(case_id, ack)
            if case is None or case.status not in OPEN_STATUSES:
                return ANSWER_REJECTED
            if case.status is CaseStatus.DRAFTING:
                return ANSWER_RUNNING
            if not (case.draft or {}).get("gated"):
                # An old card: the case has a real draft by now.
                await self._write_card(case_id)
                return STALE_CARD
            if case.status is CaseStatus.COLLECTING:
                await self._repo.set_field(GATE_OVERRIDE, str(case_id), 1)
                return ANSWER_QUEUED
            if await self._repo.begin_gated_redraft(case_id) is None:
                await self._write_card(case_id)
                return STALE_CARD
            await self._repo.set_field(GATE_OVERRIDE, str(case_id), 1)
            if ack is not None:
                try:
                    await ack()
                except Exception:
                    log.exception("acking Всё же ответить failed")
            await self._write_card(case_id, status_line=ANSWER_LINE)
            await self._draft_rounds(case_id)
        except Exception as e:
            log.exception("drafting case %s past the filter failed", case_id)
            await self._show_failure(case_id, f"internal_error:{type(e).__name__}")
        return None

    async def _reopen(self, case_id: int, ack: Ack | None) -> str | None:
        if case_id in self._running_drafts:
            # The draft the owner's reply cut off is still running: its late result would
            # land on the reopened case.
            return REOPEN_BUSY
        # The owner has answered this chat: no new-chat filter. Set first, so a
        # crash right after the reopen still drafts past the filter.
        await self._repo.set_field(GATE_OVERRIDE, str(case_id), 1)
        if await self._repo.reopen_closed(case_id) is None:
            await self._repo.remove_field(GATE_OVERRIDE, str(case_id))
            # A newer case of the chat, or the card changed meanwhile.
            await self._write_card(case_id)
            case = await self._repo.get(case_id)
            if case is not None and case.status is CaseStatus.DRAFTING:
                return ANSWER_RUNNING
            if case is None or case.status not in REOPENABLE_STATUSES:
                return ANSWER_REJECTED
            return REOPEN_STALE
        if ack is not None:
            try:
                await ack()
            except Exception:
                log.exception("acking Всё же ответить failed")
        await self._write_card(case_id, status_line=REOPEN_LINE)
        await self._draft_rounds(case_id)
        return None

    async def dismiss_case(self, case_id: int) -> None:
        """Отвечу сам: the owner answers in the chat directly. Not while a send runs."""
        if await self._repo.close(case_id, CaseStatus.DISMISSED, only_from=OPEN_STATUSES):
            await self._write_card(case_id)

    async def confirm_not_customer(self, case_id: int) -> str | None:
        """The first Не клиент tap: the card's button asks to confirm and nothing is deleted.
        Refused when mark_not_customer would be. Returns a refusal for the owner."""
        async with self._card_lock(case_id):
            case = await self._repo.get(case_id)
            if case is None or case.status is CaseStatus.NOT_CUSTOMER:
                return NOT_CUSTOMER_GONE
            if refusal := await self._busy_thread(case.thread_id):
                return refusal
            if case.card_message_id is None:
                return NOT_CUSTOMER_RETRY
            view = replace(await self._view(case), confirm_not_customer=True)
            try:
                await self._cards.update(case.card_message_id, view)
            except Exception:
                log.exception("the Не клиент confirmation of case %s failed", case_id)
                return NOT_CUSTOMER_RETRY
        return None

    async def mark_not_customer(self, case_id: int) -> str | None:
        """Не клиент, confirmed, from an open or a closed card: the chat is excluded, everything
        logged about it is deleted and its cards shrink to one line. Not while a case of the
        chat is drafting: the running draft would write its trace again after the deletion. Not
        while a send runs. Returns a refusal for the owner."""
        case = await self._repo.close_not_customer(case_id)
        if case is None:
            return await self._not_customer_refusal(case_id)
        await self._repo.bump_counter(f"not_customer:{week_key(self._now())}")
        thread_cases = await self._repo.cases_of_thread(case.thread_id)
        await self._repo.exclude_chat(case.thread_id)
        failed: list[int] = []
        for c in thread_cases:
            try:
                await self._tracer.delete_case(str(c.id))
            except Exception:
                log.exception("deleting the trace of case %s failed", c.id)
                failed.append(c.id)
                await self._keep_trace_delete(c.id)
        for c in thread_cases:
            await self._reduce_card(c)
        for c in thread_cases:
            try:
                await self._repo.remove_field(GATE_OVERRIDE, str(c.id))
            except Exception:
                log.exception("dropping the filter override of case %s failed", c.id)
        if failed:
            ids = ", ".join(map(str, failed))
            await self._notify(f"не клиент: не удалось удалить трейсы кейсов {ids}, повторяю")
        return None

    async def _keep_trace_delete(self, case_id: int) -> None:
        try:
            await self._repo.add_to_list(PENDING_TRACE_DELETE, str(case_id))
        except Exception:
            log.exception("keeping the trace deletion of case %s failed", case_id)

    async def _retry_trace_deletes(self) -> None:
        for case_id in await self._repo.get_state(PENDING_TRACE_DELETE) or []:
            try:
                await self._tracer.delete_case(case_id)
            except Exception as e:
                log.warning("deleting the trace of case %s failed again: %s", case_id, e)
                continue
            await self._repo.remove_from_list(PENDING_TRACE_DELETE, case_id)

    async def _not_customer_refusal(self, case_id: int) -> str:
        current = await self._repo.get(case_id)
        if current is None or current.status is CaseStatus.NOT_CUSTOMER:
            return NOT_CUSTOMER_GONE
        return await self._busy_thread(current.thread_id) or NOT_CUSTOMER_RETRY

    async def _busy_thread(self, thread_id: str) -> str | None:
        thread = await self._repo.cases_of_thread(thread_id)
        if any(c.status is CaseStatus.DRAFTING for c in thread):
            return NOT_CUSTOMER_MID_DRAFT
        if any(c.sending for c in thread):
            return NOT_CUSTOMER_SENDING
        return None

    async def _reduce_card(self, case: Case) -> None:
        """The case row is gone, so this writes straight to the card, under its lock. A failed
        write is kept for the next tick, and in service_state for a restart: a closed card
        holds the folded draft, which must not outlive Не клиент."""
        async with self._card_lock(case.id):
            unattached = self._unattached.pop(case.id, None)
            if unattached is not None:
                await self._forget_published(case.id)
            card = case.card_message_id or unattached
            if card is None:
                return
            view = self.view(replace(case, status=CaseStatus.NOT_CUSTOMER))
            self._reductions[card] = view
            await self._retry_reduction(card)

    async def _retry_reduction(self, card: int) -> None:
        view = self._reductions.get(card)
        if view is None:
            return
        try:
            await self._cards.update(card, view)
        except Exception:
            log.exception("reducing card %s failed, retrying on tick", card)
            await self._keep_reduction(card, view)
            return
        self._reductions.pop(card, None)
        try:
            await self._repo.remove_field(PENDING_REDUCTIONS, str(card))
        except Exception:
            log.exception("forgetting the reduction of card %s failed", card)

    async def _keep_reduction(self, card: int, view: CardView) -> None:
        try:
            pending = await self._repo.get_state(PENDING_REDUCTIONS) or {}
            pending[str(card)] = {"ref": view.ref, "channel": view.channel, "case": view.case_id}
            await self._repo.set_state(PENDING_REDUCTIONS, pending)
        except Exception:
            log.exception("keeping the reduction of card %s failed", card)

    async def _load_reductions(self) -> None:
        pending = await self._repo.get_state(PENDING_REDUCTIONS) or {}
        for raw_card, line in pending.items():
            self._reductions[int(raw_card)] = CardView(
                ref=line["ref"],
                channel=Channel(line["channel"]),
                investigation=[],
                messages=[],
                findings=[],
                needs_owner_action=None,
                suspected_injection=False,
                unavailable=set(),
                failure=None,
                status_line=None,
                can_send=False,
                is_new_chat=False,
                kb_suggestion=None,
                case_id=int(line["case"]),
                status=CaseStatus.NOT_CUSTOMER,
            )

    async def _load_unattached(self) -> None:
        """Cards a previous run published but never attached: reused by the case's next card
        write, so no second card is posted beside one with a live send button."""
        pending = await self._repo.get_state(PENDING_PUBLISH) or {}
        for raw_id, card in pending.items():
            case = await self._repo.get(int(raw_id))
            if case is not None and case.card_message_id is None:
                self._unattached[case.id] = int(card)
                continue
            if case is None or case.card_message_id != card:
                log.warning("card %s of case %s was never attached", card, raw_id)
            await self._repo.remove_field(PENDING_PUBLISH, raw_id)

    async def _forget_published(self, case_id: int) -> None:
        try:
            await self._repo.remove_field(PENDING_PUBLISH, str(case_id))
        except Exception:
            log.exception("forgetting the published card of case %s failed", case_id)

    async def _notify(self, text: str) -> None:
        try:
            await self._cards.notify(text)
        except Exception:
            log.exception("notify failed")

    # drafting

    async def draft_case(self, case_id: int, remark: str | None = None) -> None:
        """Never raises: an error leaves a failure card."""
        try:
            if remark is not None and not await self._take_remark(case_id, remark):
                return
            await self._draft_rounds(case_id)
        except Exception as e:
            log.exception("drafting case %s failed", case_id)
            await self._show_failure(case_id, f"internal_error:{type(e).__name__}")

    async def _take_remark(self, case_id: int, remark: str) -> bool:
        """True when the remark starts a redraft now. On a case still collecting or drafting
        it waits for the next draft; on a closed or sending one it is refused."""
        # Twice: a draft may finish between the two attempts.
        for _ in range(2):
            if await self._repo.begin_redraft(case_id) is not None:
                await self._repo.add_remark(case_id, remark)
                await self._write_card(case_id, status_line=REWORK_LINE)
                return True
            if await self._repo.queue_remark(case_id, remark) is not None:
                await self._notify(REMARK_QUEUED)
                return False
        await self._notify(REMARK_REJECTED)
        return False

    async def _draft_rounds(self, case_id: int) -> None:
        self._running_drafts.add(case_id)
        try:
            await self._draft_rounds_unguarded(case_id)
        finally:
            self._running_drafts.discard(case_id)

    async def _draft_rounds_unguarded(self, case_id: int) -> None:
        await self._repo.start_draft_attempt(case_id)
        for round_no in range(1, MAX_ROUNDS + 1):
            case = await self._repo.get(case_id)
            if case is None or case.status is not CaseStatus.DRAFTING:
                return
            try:
                draft, findings, trace = await self._compose(case)
            except _NewChatCapped:
                await self._defer_new_chat(case)
                return
            await self._count_spend(Decimal(trace["cost_usd"]))
            previous = case.trace or {}
            if previous.get("reopened"):
                # Kept out of the weekly latency: it counts from before the owner's reply.
                trace["reopened"] = True
            if "readiness" in previous:
                trace["readiness"] = previous["readiness"]
            stored = await self._repo.set_draft(case_id, draft, findings, trace, None)
            if trace.get("gate") == "override" or trace.get("reopened"):
                # Only once the draft is stored: a crash before it keeps the owner's choice.
                await self._repo.remove_field(GATE_OVERRIDE, str(case_id))
            await self._write_card(case_id)
            if stored.status is not CaseStatus.DRAFTING or not stored.dirty:
                return
            if round_no < MAX_ROUNDS:
                await self._repo.clear_dirty(case_id)
        if await self._repo.requeue(case_id) is not None:
            await self._write_card(case_id, status_line=CAPPED_LINE)

    async def _count_spend(self, cost: Decimal) -> None:
        try:
            await self._repo.bump_counter(f"spend:{day_key(self._now())}", cost)
        except Exception:
            log.exception("counting the spend failed")

    async def _new_chat_round(self, case: Case) -> None:
        """Counts a draft round of a sender without an account; raises once today's are used."""
        limit = self._new_chat_daily_drafts
        if limit is None:
            return
        key = f"new_chat_drafts:{day_key(self._now())}:{case.conversation_id}"
        if await self._repo.get_counter(key) >= limit:
            raise _NewChatCapped
        await self._repo.bump_counter(key)

    async def _defer_new_chat(self, case: Case) -> None:
        """Back to collecting until tomorrow; nothing is lost."""
        deferred = await self._repo.defer(case.id, local_midnight(self._now(), days=1))
        if deferred is None:
            return
        if deferred.draft is None and deferred.card_message_id is None:
            await self._notify(f"{NEW_CHAT_CAPPED}: {case_ref(case.thread_id, self._ref_key)}")
        await self._write_card(case.id, status_line=NEW_CHAT_CAPPED)

    def _reload_kb(self) -> None:
        try:
            self._kb.reload_if_changed()
        except Exception:
            log.exception("KB reload failed, keeping the loaded KB")

    async def _compose(self, case: Case) -> Draft:
        self._reload_kb()
        batch = await self._repo.load_batch(case.id)
        history = await self._repo.load_history(case.id)
        sent_ids = tuple(dict.fromkeys(i for m in batch for i in m.subscription_ids))
        ctx = CaseContext(sender=case.sender, sent_short_ids=sent_ids)
        # Records every row the case reads, so its eval candidate replays.
        gateway = RecordingGateway(self._gateway, self._incidents)
        registry = ToolRegistry(gateway, gateway.fetch_incidents, self._config.tool_call_limit)
        await resolve_customer(ctx, gateway)
        own = ctx.link_id, ctx.is_own_subscription
        # Unresolved means the bot data was down: unknown, not a stranger.
        no_account = ctx.resolved and ctx.user_id is None
        if no_account:
            await self._new_chat_round(case)
        is_new_chat = no_account and await self._repo.is_first_case(case.id)
        gate_state = await self._gate_state(case, is_new_chat)
        gate_cost = Decimal(0)
        if gate_state == "run":
            batch_gate = await classify(
                self._llm, self._gate_model or "", batch, self._tracer, str(case.id)
            )
            gate_cost = batch_gate.cost_usd
            if not batch_gate.about_service:
                return self._gated(case, batch, ctx, gateway, batch_gate)
            gate_state = "passed" if batch_gate.failure is None else f"error:{batch_gate.failure}"
        followup = None
        if case.kind is CaseKind.FOLLOWUP:
            followup = await self._followup_activity(case, gateway, ctx)
        runs = [await self._run(case, ctx, registry, batch, history, (), followup)]
        findings = self._check(runs[-1], ctx)
        if blocks := _blocks(findings):
            # Findings and foreign lookups carry over; the budget and target start again.
            ctx.tool_calls = 0
            ctx.link_id, ctx.is_own_subscription = own
            runs.append(await self._run(case, ctx, registry, batch, history, blocks, followup))
            findings = self._check(runs[-1], ctx)
        run = runs[-1]
        failure = run.failure
        if failure is None and run.result is not None:
            if not run.result.messages and not run.result.needs_owner_action:
                failure = "empty_draft"
        latest = max((m.created_at for m in batch), default=None)
        trace = {
            "tools": [
                {
                    "name": t.name,
                    "args": t.args,
                    "is_error": t.is_error,
                    "ms": t.ms,
                    "content": _clip(t.content),
                }
                for r in runs
                for t in r.tool_trace
            ],
            "model": run.model,
            "usage": asdict(sum((r.usage for r in runs), Usage(0, 0))),
            "cost_usd": str(sum((r.cost_usd for r in runs), gate_cost)),
            "latency_s": None if latest is None else (self._now() - latest).total_seconds(),
            "unavailable": sorted(ctx.unavailable),
            "foreign_lookup": ctx.foreign_lookup,
            "is_new_chat": is_new_chat,
            "redrafted": len(runs) > 1,
            "snapshot": gateway.snapshot(),
        }
        if gate_state is not None:
            trace["gate"] = gate_state
        draft = _draft_json(run.result, failure)
        if followup is not None:
            trace["followup_activity"] = followup
            # The model may repeat a line it saw in the prompt.
            draft["investigation"] = list(dict.fromkeys([*followup, *draft["investigation"]]))
        return draft, _findings_json(findings), trace

    async def _gate_state(self, case: Case, is_new_chat: bool) -> str | None:
        """ "run" when the new-chat filter must run, None when it doesn't apply, otherwise why
        it is skipped, for the trace."""
        if not is_new_chat or self._gate_model is None or case.kind is not CaseKind.REPLY:
            return None
        overrides = await self._repo.get_state(GATE_OVERRIDE) or {}
        if str(case.id) in overrides:
            return "override"
        if case.remarks:
            return "remark"
        previous = (case.trace or {}).get("gate")
        if previous is not None and previous != GATE_STOPPED:
            return str(previous)
        return "run"

    def _gated(
        self,
        case: Case,
        batch: Sequence[StoredMessage],
        ctx: CaseContext,
        gateway: RecordingGateway,
        gate: GateResult,
    ) -> Draft:
        """The filter's no: a card without a draft, and no Opus call."""
        latest = max((m.created_at for m in batch), default=None)
        draft = _draft_json(None, None)
        draft["gated"] = True
        draft["investigation"] = [GATE_INVESTIGATION + (gate.reason or "без пояснения")]
        trace = {
            "tools": [],
            "model": gate.model,
            "usage": asdict(gate.usage),
            "cost_usd": str(gate.cost_usd),
            "latency_s": None if latest is None else (self._now() - latest).total_seconds(),
            "unavailable": sorted(ctx.unavailable),
            "foreign_lookup": ctx.foreign_lookup,
            "is_new_chat": True,
            "redrafted": False,
            "snapshot": gateway.snapshot(),
            "gate": GATE_STOPPED,
            "gate_reason": gate.reason,
        }
        return draft, [], trace

    async def _followup_activity(
        self, case: Case, gateway: RecordingGateway, ctx: CaseContext
    ) -> list[str]:
        """Fresh log lines since the parent reply was sent; refetched on every draft."""
        parent = None if case.parent_case_id is None else await self._repo.get(case.parent_case_id)
        since = parent.sent_at if parent is not None and parent.sent_at else case.created_at
        try:
            activity = await activity_since(gateway, case.sender, since)
        except Exception:
            log.exception("follow-up activity of case %s failed", case.id)
            return [FOLLOWUP_FAILED]
        ctx.unavailable |= activity.unavailable
        return activity.lines

    async def _run(
        self,
        case: Case,
        ctx: CaseContext,
        registry: ToolRegistry,
        batch: Sequence[StoredMessage],
        history: Sequence[StoredMessage],
        findings: Sequence[Finding],
        followup: Sequence[str] | None,
    ) -> AgentRun:
        return await run_case(
            self._llm,
            registry,
            self._kb,
            ctx,
            batch,
            history,
            remarks=case.remarks,
            findings=findings,
            config=self._config,
            now=self._now(),
            tracer=self._tracer,
            trace_case_id=str(case.id),
            trace_kind=case.kind.value,
            followup=followup,
        )

    def _check(self, run: AgentRun, ctx: CaseContext) -> list[Finding]:
        if run.result is None:
            return []
        return check_draft(run.result.messages, ctx, self._kb.amounts())

    async def _show_failure(self, case_id: int, failure: str) -> None:
        try:
            case = await self._repo.get(case_id)
            if case is not None and case.status is CaseStatus.DRAFTING:
                # The filters' verdicts and the new-chat mark outlive a failed draft.
                kept = {
                    k: v
                    for k, v in (case.trace or {}).items()
                    if k in ("gate", "is_new_chat", "reopened", "readiness")
                }
                stored = await self._repo.set_draft(
                    case_id, _draft_json(None, failure), [], kept, None
                )
                if stored.dirty:
                    await self._repo.requeue(case_id)
            await self._write_card(case_id)
        except Exception:
            log.exception("failure card for case %s failed", case_id)

    # cards

    async def _view(self, case: Case) -> CardView:
        """view, with Всё же ответить on a closed card while it is the chat's latest case."""
        latest = False
        new_chat = None
        if case.status in REOPENABLE_STATUSES and case.kind is CaseKind.REPLY:
            newest = await self._repo.latest_case(case.thread_id)
            latest = newest is not None and newest.id == case.id
            if "is_new_chat" not in (case.trace or {}):
                # Closed before any draft looked the sender up: the chat's first case keeps
                # Не клиент, so a stranger the owner answered at once can still be excluded.
                new_chat = await self._repo.is_first_case(case.id)
        view = self.view(case, can_answer=latest, new_chat=new_chat)
        return replace(view, chat_url=await self._chat_url(case))

    async def _chat_url(self, case: Case) -> str | None:
        if self._chat_link is None or case.channel is not Channel.TELEGRAM_DM:
            return None
        if case.status is CaseStatus.NOT_CUSTOMER:
            return None
        try:
            return await self._chat_link(case.thread_id)
        except Exception:
            log.exception("the chat link of case %s failed", case.id)
            return None

    def view(
        self,
        case: Case,
        status_line: str | None = None,
        *,
        can_answer: bool = False,
        new_chat: bool | None = None,
    ) -> CardView:
        draft = case.draft or {}
        trace = case.trace or {}
        findings = _stored_findings(case)
        messages = list(draft.get("messages") or [])
        if trace.get("foreign_lookup") and _needs_link(_undelivered(case, messages)):
            findings.append(Finding("foreign_link", Severity.BLOCK, FOREIGN_LINK))
        failure = draft.get("failure")
        if status_line is None:
            status_line = CLOSED_LINES.get(case.status) or case.status_line
        if status_line is None and (
            case.status is CaseStatus.COLLECTING
            or (case.status is CaseStatus.DRAFTING and case.dirty)
        ):
            status_line = PENDING_LINE
        gated = bool(draft.get("gated"))
        if status_line is None and gated and case.status is CaseStatus.AWAITING_OWNER:
            status_line = GATED_LINE
        try:
            suggestion = _kb_offer(case)
        except ValueError:
            suggestion = None
        return CardView(
            ref=case_ref(case.thread_id, self._ref_key),
            channel=case.channel,
            investigation=list(draft.get("investigation") or []),
            messages=messages,
            findings=findings,
            needs_owner_action=draft.get("needs_owner_action"),
            suspected_injection=bool(draft.get("suspected_injection")),
            unavailable=set(trace.get("unavailable") or []),
            failure=failure,
            status_line=status_line,
            can_send=(
                case.draft is not None
                and failure is None
                and bool(messages)
                and not _blocks(findings)
                and case.status is CaseStatus.AWAITING_OWNER
                and not case.sending
            ),
            is_new_chat=bool(trace.get("is_new_chat")) if new_chat is None else new_chat,
            kb_suggestion=suggestion,
            case_id=case.id,
            status=case.status,
            kb_accepted=bool(draft.get("kb_accepted")),
            gated=gated,
            can_answer=can_answer,
        )

    def _card_lock(self, case_id: int) -> asyncio.Lock:
        lock = self._card_locks.get(case_id)
        if lock is None:
            lock = self._card_locks[case_id] = asyncio.Lock()
        return lock

    async def _write_card(self, case_id: int, status_line: str | None = None) -> None:
        """Renders the stored case into its card; an explicit status line is stored first, so
        a retry shows it too. Never raises: a failed write stays pending for the next tick."""
        first_card = False
        async with self._card_lock(case_id):
            published: int | None = None
            try:
                if status_line is not None:
                    await self._repo.set_status_line(case_id, status_line)
                case = await self._repo.get(case_id)
                if case is None:
                    if self._unattached.pop(case_id, None) is not None:
                        await self._forget_published(case_id)
                    return
                view = await self._view(case)
                if case.card_message_id is not None:
                    await self._cards.update(case.card_message_id, view)
                    await self._repo.clear_card_pending(case_id, case.updated_at)
                    return
                published = self._unattached.pop(case_id, None)
                nothing_to_act_on = case.draft is None or case.status not in OPEN_STATUSES
                if published is None and nothing_to_act_on and not view.can_answer:
                    # Never shown and nothing to act on: no card.
                    await self._repo.clear_card_pending(case_id, case.updated_at)
                    return
                if published is None:
                    published = await self._cards.publish(case, view)
                    await self._repo.set_field(PENDING_PUBLISH, str(case_id), published)
                else:
                    await self._cards.update(published, view)
                if not await self._repo.attach_card(case_id, published, case.updated_at):
                    log.error("case %s already had a card; card %s is extra", case_id, published)
                await self._forget_published(case_id)
                first_card = True
            except Exception:
                log.exception("card write for case %s failed", case_id)
                if published is not None:
                    self._unattached[case_id] = published
                try:
                    await self._repo.set_card_pending(case_id)
                except Exception:
                    log.exception("marking card of case %s pending failed", case_id)
        if first_card:
            await self._drop_previous_answer(case_id)

    async def _drop_previous_answer(self, case_id: int) -> None:
        """A new card of the chat: the previous card's Всё же ответить goes."""
        try:
            previous = await self._repo.previous_case(case_id)
        except Exception:
            log.exception("loading the case before %s failed", case_id)
            return
        if previous and previous.card_message_id and previous.status in REOPENABLE_STATUSES:
            await self._write_card(previous.id)
