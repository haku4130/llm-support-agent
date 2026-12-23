"""The service: one process with the Telegram DM adapter, the card bot and the tick loop
around the orchestrator. Any of the three stopping ends the process with an error; compose
restarts it. Run a single instance only: startup requeues every case left drafting."""

import asyncio
import logging
import signal
import sys
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import httpx
from aiogram import Bot
from anthropic import AsyncAnthropic
from anthropic.types.beta import BetaMessage
from sqlalchemy.ext.asyncio import AsyncEngine
from telethon import TelegramClient

from support_agent.agent.loop import AnthropicLlm, LlmClient, agent_config
from support_agent.cards.bot import CardActions, CardBot
from support_agent.cards.render import CardView, case_ref
from support_agent.channels.base import ChannelAdapter, ChannelSink, OnPart, SendResult
from support_agent.channels.telegram_dm import TelegramDmAdapter, session_file
from support_agent.config import Settings, get_settings
from support_agent.data.gateway import DataGateway
from support_agent.data.incidents import Incident, fetch_incidents
from support_agent.db.repo import Case, Repo
from support_agent.db.session import make_engine, make_sessionmaker, upgrade_head
from support_agent.domain import Channel
from support_agent.kb.editor import KbEditor, settings_eval_runner
from support_agent.kb.loader import KnowledgeBase
from support_agent.observability.tracing import NULL_TRACER, LangfuseTracer, Tracer
from support_agent.pii import set_subscription_hosts
from support_agent.pipeline.orchestrator import CardSink, Orchestrator
from support_agent.pipeline.ticks import TickState, run_ticks, write_heartbeat
from support_agent.weeks import day_key, week_key

# Not __name__: run with -m, this module is __main__.
log = logging.getLogger("support_agent.main")

DRY_RUN_BANNER = (
    "DRY RUN: no Telegram connection, cards are only logged, no LLM calls. "
    "Never run this against production data."
)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Never below INFO, whatever LOG_LEVEL says: at DEBUG they log whole Telegram updates (excluded
# chats too) and request bodies with customer text.
PINNED_LOGGERS = ("telethon", "anthropic", "httpx", "httpcore", "aiogram")
# Shutdown waits this long for the readiness verdicts in flight, then cancels them.
SETTLE_TIMEOUT_S = 3.0


class ServiceAdapter(ChannelAdapter, Protocol):
    # Set once connected and authorised.
    ready: asyncio.Event


class CardService(CardSink, Protocol):
    orchestrator: CardActions | None

    async def check(self) -> None: ...

    async def run(self) -> None: ...

    async def close(self) -> None: ...


def configure_logging(level: str) -> None:
    """Plain lines to stdout, UTC timestamps."""
    numeric = logging.getLevelNamesMapping().get(level.upper())
    if numeric is None:
        raise ValueError(f"unknown LOG_LEVEL {level!r}")
    formatter = logging.Formatter(LOG_FORMAT, "%Y-%m-%dT%H:%M:%SZ")
    formatter.converter = time.gmtime
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logging.basicConfig(level=numeric, handlers=[handler], force=True)
    for name in PINNED_LOGGERS:
        logging.getLogger(name).setLevel(max(numeric, logging.INFO))


# production factories


def telethon_client(settings: Settings) -> TelegramClient:
    """Never a proxy: the session must stay on the server's own IP. A missing session is an
    error here, or Telethon would create an empty one."""
    session = session_file(settings.telethon_session_path)
    if not session.is_file():
        raise FileNotFoundError(f"no Telethon session at {session}: run scripts/telethon_login.py")
    return TelegramClient(
        str(session),
        settings.telegram_api_id,
        settings.telegram_api_hash.get_secret_value(),
        catch_up=True,
        receive_updates=True,
    )


def aiogram_card_bot(settings: Settings) -> CardService:
    return CardBot(Bot(token=settings.card_bot_token.get_secret_value()), settings)


def anthropic_llm(settings: Settings) -> LlmClient:
    return AnthropicLlm(AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value()))


async def langfuse_reachable(host: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{host.rstrip('/')}/api/public/health")
    except Exception as e:
        log.info("langfuse at %s unreachable: %s", host, type(e).__name__)
        return False
    return response.is_success


@dataclass(frozen=True)
class Wiring:
    """The outside world main builds on; tests swap in fakes."""

    migrate: Callable[[AsyncEngine, Path], Awaitable[None]] = upgrade_head
    telegram_client: Callable[[Settings], Any] = telethon_client
    card_bot: Callable[[Settings], CardService] = aiogram_card_bot
    llm: Callable[[Settings], LlmClient] = anthropic_llm
    langfuse_reachable: Callable[[str], Awaitable[bool]] = langfuse_reachable


# dry run stand-ins


class DryRunAdapter:
    channel = Channel.TELEGRAM_DM

    def __init__(self) -> None:
        self.ready = asyncio.Event()

    async def start(self, sink: ChannelSink) -> None:
        log.info("dry run: Telegram is not connected, no DMs are read")
        self.ready.set()
        await asyncio.Event().wait()

    async def send(
        self,
        thread_id: str,
        messages: list[str],
        skip: Collection[int] = (),
        on_part: OnPart | None = None,
    ) -> SendResult:
        done = sum(1 for i in range(len(messages)) if i in skip)
        log.info("dry run: send of %d messages skipped", len(messages) - done)
        return SendResult(done, len(messages), "dry run")


class DryRunCards:
    def __init__(self) -> None:
        self.orchestrator: CardActions | None = None
        self._cases: dict[int, int] = {}

    async def check(self) -> None:
        pass

    async def run(self) -> None:
        log.info("dry run: the card bot is not polling")
        await asyncio.Event().wait()

    async def close(self) -> None:
        pass

    async def publish(self, case: Case, view: CardView) -> int:
        message_id = len(self._cases) + 1
        self._cases[message_id] = case.id
        log.info("dry run: card %s published for case %s", message_id, case.id)
        return message_id

    async def update(self, message_id: int, view: CardView) -> None:
        log.info("dry run: card %s updated for case %s", message_id, self._cases.get(message_id))

    async def notify(self, text: str) -> None:
        log.info("dry run: notification of %d chars", len(text))

    async def notify_strict(self, text: str) -> None:
        await self.notify(text)


class DryRunLlm:
    async def create(self, **kwargs: Any) -> BetaMessage:
        raise RuntimeError("dry run makes no LLM calls")


# composition


@dataclass
class App:
    orchestrator: Orchestrator
    adapter: ServiceAdapter
    cards: CardService
    tracer: Tracer
    kb_editor: KbEditor | None
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    async def close(self) -> None:
        for close in reversed(self.closers):
            try:
                await close()
            except Exception:
                log.exception("shutdown step failed")


async def _tracer(settings: Settings, wiring: Wiring) -> Tracer:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key.get_secret_value()):
        log.info("langfuse keys not set, tracing is off")
        return NULL_TRACER
    if settings.dry_run:
        if not await wiring.langfuse_reachable(settings.langfuse_host):
            return NULL_TRACER
        return LangfuseTracer(settings, environment="dry-run")
    return LangfuseTracer(settings)


def _kb_editor(
    settings: Settings, kb: KnowledgeBase, repo: Repo, cards: CardSink
) -> KbEditor | None:
    try:
        subdir = settings.kb_dir.resolve().relative_to(settings.kb_repo_dir.resolve())
    except ValueError:
        log.warning(
            "KB edits are off: KB_DIR %s is not inside KB_REPO_DIR %s",
            settings.kb_dir,
            settings.kb_repo_dir,
        )
        return None

    async def record_spend(cost: Decimal) -> None:
        now = datetime.now(UTC)
        await repo.bump_counter(f"eval_spend:{week_key(now)}", cost)
        await repo.bump_counter(f"spend:{day_key(now)}", cost)

    return KbEditor(
        kb,
        settings.kb_repo_dir,
        kb_subdir=subdir.as_posix(),
        notify=cards.notify,
        eval_runner=settings_eval_runner,
        record_spend=record_spend,
        deploy_key=settings.kb_deploy_key_path,
    )


async def build(settings: Settings, engine: AsyncEngine, wiring: Wiring) -> App:
    set_subscription_hosts(settings.subscription_hosts)
    repo = Repo(
        make_sessionmaker(engine),
        silence=timedelta(seconds=settings.batch_silence_seconds),
        followup=timedelta(seconds=settings.followup_seconds),
        stale_card=timedelta(seconds=settings.stale_card_seconds),
    )
    gateway = DataGateway(
        settings.bot_dsn.get_secret_value(), settings.panel_dsn.get_secret_value()
    )
    ssh_target = settings.incidents_ssh_target

    async def incidents() -> list[Incident]:
        return await fetch_incidents(ssh_target)

    kb = KnowledgeBase()
    kb.load(settings.kb_dir)
    ref_key = settings.card_bot_token.get_secret_value().encode()
    adapter: ServiceAdapter
    cards: CardService
    llm: LlmClient
    kb_editor: KbEditor | None
    chat_link: Callable[[str], Awaitable[str]] | None = None
    if settings.dry_run:
        adapter, cards, llm = DryRunAdapter(), DryRunCards(), DryRunLlm()
        # Its eval run would call Anthropic.
        kb_editor = None
    else:
        llm = wiring.llm(settings)
        cards = wiring.card_bot(settings)
        client = wiring.telegram_client(settings)
        adapter = TelegramDmAdapter(
            client,
            repo,
            settings.excluded_chat_ids,
            alert=cards.notify,
            ref=lambda thread_id: case_ref(thread_id, ref_key),
        )
        chat_link = adapter.chat_link
        kb_editor = _kb_editor(settings, kb, repo, cards)
    tracer = await _tracer(settings, wiring)
    orchestrator = Orchestrator(
        repo=repo,
        llm=llm,
        gateway=gateway,
        incidents=incidents,
        kb=kb,
        cards=cards,
        ref_key=ref_key,
        subscription_base_url=settings.subscription_base_url,
        config=agent_config(settings),
        tracer=tracer,
        adapter=adapter,
        kb_editor=kb_editor,
        weekly=True,
        daily_spend_limit=settings.daily_spend_limit_usd,
        new_chat_daily_drafts=settings.new_chat_daily_drafts,
        gate_model=settings.gate_model,
        # A dry run makes no LLM calls.
        readiness_model=None if settings.dry_run else settings.readiness_model,
        chat_link=chat_link,
    )
    cards.orchestrator = orchestrator
    app = App(orchestrator, adapter, cards, tracer, kb_editor)
    app.closers.append(gateway.close)
    app.closers.append(cards.close)
    if isinstance(tracer, LangfuseTracer):
        app.closers.append(lambda: asyncio.to_thread(tracer.shutdown))
    # Closers run in reverse: the readiness verdicts in flight end before anything closes.
    app.closers.append(lambda: orchestrator.settle(SETTLE_TIMEOUT_S))
    return app


async def _until_stopped(name: str, job: Callable[[], Coroutine[Any, Any, None]]) -> None:
    # A factory: a task cancelled before it starts then leaves no coroutine unawaited.
    await job()
    raise RuntimeError(f"{name} stopped")


async def main(settings: Settings | None = None, wiring: Wiring | None = None) -> None:
    settings = settings or get_settings()
    wiring = wiring or Wiring()
    if settings.dry_run:
        log.warning(DRY_RUN_BANNER)
    engine = make_engine(settings.database_url)
    try:
        await wiring.migrate(engine, settings.alembic_ini)
        log.info("migrations applied")
        app = await build(settings, engine, wiring)
        try:
            await app.orchestrator.recover()
            log.info("startup recovery done, starting Telegram")
            # The adapter registers its handlers before it connects: caught-up updates are
            # not dispatched to nobody.
            async with asyncio.TaskGroup() as tg:
                orch = app.orchestrator
                tg.create_task(_until_stopped("telegram", lambda: app.adapter.start(orch)))
                # Card taps and ticks send through Telethon: they wait until it is authorised
                # and the bot token works.
                await app.adapter.ready.wait()
                await app.cards.check()
                log.info("Telegram and the card bot are up, starting polling and ticks")
                tg.create_task(_until_stopped("card bot", app.cards.run))
                state = TickState()
                tg.create_task(_until_stopped("ticks", lambda: run_ticks(orch, state=state)))
                path = settings.heartbeat_path
                tg.create_task(_until_stopped("heartbeat", lambda: write_heartbeat(path, state)))
        finally:
            await app.close()
    finally:
        await engine.dispose()


async def _serve(settings: Settings) -> None:
    task = asyncio.current_task()
    assert task is not None
    # docker stop: a clean shutdown disconnects Telethon and closes the session file.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    await main(settings)


def run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    try:
        asyncio.run(_serve(settings))
    except (asyncio.CancelledError, KeyboardInterrupt):
        log.info("stopped")
    except Exception:
        log.critical("service stopped on an error", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    run()
