import asyncio
import functools
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import anthropic
import pytest
import yaml
from anthropic.types.beta import BetaMessage
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncEngine

from support_agent import main as main_module
from support_agent.cards.render import CardView, case_ref
from support_agent.channels.telegram_dm import TelegramDmAdapter
from support_agent.config import Settings
from support_agent.data.gateway import DataGateway
from support_agent.db.repo import Case
from support_agent.db.session import make_engine, upgrade_head
from support_agent.main import (
    DRY_RUN_BANNER,
    PINNED_LOGGERS,
    DryRunAdapter,
    DryRunCards,
    Wiring,
    build,
    configure_logging,
    main,
)
from support_agent.observability.tracing import NullTracer
from support_agent.pii import DEFAULT_SUBSCRIPTION_HOSTS, mask_text, set_subscription_hosts
from support_agent.pipeline.orchestrator import Orchestrator
from support_agent.pipeline.ticks import TickLoopDown, TickState, run_ticks, write_heartbeat
from support_agent.weeks import day_key
from tests.db import conftest as db

db_url = db.db_url

ROOT = Path(__file__).resolve().parents[1]


class FailingOnceOrch:
    def __init__(self) -> None:
        self.ticks = 0

    def now(self) -> datetime:
        return datetime.now(UTC)

    async def tick(self, now: datetime) -> None:
        self.ticks += 1
        if self.ticks == 1:
            raise RuntimeError("boom")


@pytest.fixture
def orch_failing_once() -> FailingOnceOrch:
    return FailingOnceOrch()


async def test_tick_failure_does_not_stop_the_loop(orch_failing_once: FailingOnceOrch) -> None:
    await run_ticks(orch_failing_once, interval=0, iterations=2)
    assert orch_failing_once.ticks == 2


def test_compose_has_no_public_ports() -> None:
    compose = yaml.safe_load(Path("deploy/compose.yml").read_text())
    for name, svc in compose["services"].items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), name


# heartbeat


class Stop(Exception):
    pass


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def take(path: Path) -> bool:
    """Whether the file was there; it is removed."""
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


async def writes(path: Path, state: TickState, clock: FakeClock, until: float) -> list[float]:
    """Runs the heartbeat writer on the fake clock up to `until`: the times it wrote."""
    written: list[float] = []

    async def sleep(seconds: float) -> None:
        if take(path):
            written.append(clock.t)
        clock.t += seconds
        if clock.t > until:
            raise Stop()

    with pytest.raises(Stop):
        await write_heartbeat(path, state, sleep=sleep)
    return written


def ticking(clock: FakeClock) -> TickState:
    """A loop that is running and has been in one tick since t=0."""
    state = TickState(clock)
    state.running, state.tick_since = True, 0.0
    return state


async def test_run_ticks_records_the_tick_in_progress() -> None:
    state = TickState()
    seen: list[tuple[bool, bool]] = []

    class Orch:
        def now(self) -> datetime:
            return datetime.now(UTC)

        async def tick(self, now: datetime) -> None:
            seen.append((state.running, state.tick_since is not None))
            raise RuntimeError("a failing tick still counts as the loop running")

    await run_ticks(Orch(), interval=0, iterations=2, state=state)
    assert seen == [(True, True), (True, True)]
    assert not state.running and state.tick_since is None


async def test_heartbeat_is_a_utc_timestamp(tmp_path: Path) -> None:
    path = tmp_path / "heartbeat"
    state = TickState()
    state.running = True

    async def sleep(seconds: float) -> None:
        raise Stop()

    with pytest.raises(Stop):
        await write_heartbeat(path, state, sleep=sleep)
    beat = datetime.fromisoformat(path.read_text())
    assert beat.utcoffset() == timedelta(0)
    assert datetime.now(UTC) - beat < timedelta(seconds=5)


async def test_a_long_tick_stays_healthy(tmp_path: Path) -> None:
    clock = FakeClock()
    written = await writes(tmp_path / "hb", ticking(clock), clock, until=300)
    assert written == [float(t) for t in range(0, 301, 10)]


async def test_a_hung_tick_stops_the_heartbeat_and_the_process(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clock = FakeClock()
    with pytest.raises(TickLoopDown):
        await writes(tmp_path / "hb", ticking(clock), clock, until=1200)
    assert clock.t == 910
    assert "heartbeat stops" in caplog.text


async def test_a_dead_loop_writes_no_heartbeat_and_stops_the_process(tmp_path: Path) -> None:
    clock = FakeClock()
    state = TickState(clock)
    with pytest.raises(TickLoopDown):
        await writes(tmp_path / "hb", state, clock, until=100)
    assert not (tmp_path / "hb").exists()


async def test_the_loop_ending_stops_the_heartbeat(tmp_path: Path) -> None:
    state = TickState()

    class Orch:
        def now(self) -> datetime:
            return datetime.now(UTC)

        async def tick(self, now: datetime) -> None:
            pass

    await run_ticks(Orch(), interval=0, iterations=1, state=state)
    clock = FakeClock()
    state.clock = clock
    with pytest.raises(TickLoopDown):
        await writes(tmp_path / "hb", state, clock, until=30)


# logging


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    pinned = {name: logging.getLogger(name).level for name in PINNED_LOGGERS}
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    for name, value in pinned.items():
        logging.getLogger(name).setLevel(value)


@pytest.mark.usefixtures("restore_logging")
@pytest.mark.parametrize(
    "name",
    ["telethon.network.mtprotosender", "anthropic._base_client", "httpx", "httpcore"]
    + ["aiogram.event"],
)
def test_noisy_loggers_stay_at_info_under_debug(name: str) -> None:
    configure_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger(name).getEffectiveLevel() == logging.INFO


@pytest.mark.usefixtures("restore_logging")
def test_pinned_loggers_follow_a_higher_level() -> None:
    configure_logging("WARNING")
    assert all(logging.getLogger(n).getEffectiveLevel() == logging.WARNING for n in PINNED_LOGGERS)


# settings and migrations


def make_settings(
    tmp_path: Path, url: URL | str = "postgresql://u:p@db/x", **extra: Any
) -> Settings:
    repo_dir = tmp_path / "kb-repo"
    (repo_dir / "kb").mkdir(parents=True, exist_ok=True)
    (repo_dir / "kb" / "faq.md").write_text("- факт\n", "utf-8")
    database_url = url.render_as_string(hide_password=False) if isinstance(url, URL) else url
    values: dict[str, Any] = {
        "anthropic_api_key": "sk-test-key",
        "database_url": database_url,
        "bot_dsn": "postgresql://u:p@localhost/bot",
        "panel_dsn": "postgresql://u:p@localhost/panel",
        "incidents_ssh_target": "host",
        "telegram_api_id": 1,
        "telegram_api_hash": "hash",
        "telethon_session_path": tmp_path / "support.session",
        "card_bot_token": "token",
        "ops_chat_id": -1,
        "cards_topic_id": 1,
        "owner_telegram_id": 1,
        "kb_dir": repo_dir / "kb",
        "kb_repo_dir": repo_dir,
        "heartbeat_path": tmp_path / "heartbeat",
        **extra,
    }
    return Settings(_env_file=None, **values)


def test_new_settings_defaults(tmp_path: Path) -> None:
    s = make_settings(tmp_path)
    assert s.dry_run is False
    assert s.heartbeat_path == tmp_path / "heartbeat"
    assert Settings.model_fields["heartbeat_path"].default == Path("/tmp/support-agent.heartbeat")
    assert s.kb_deploy_key_path is None
    assert s.log_level == "INFO"
    assert (s.langfuse_public_key, s.langfuse_secret_key.get_secret_value()) == ("", "")


def test_config_does_not_import_the_db_layer() -> None:
    source = (ROOT / "src" / "support_agent" / "config.py").read_text()
    assert "support_agent.db" not in source


async def test_alembic_config_is_found_outside_the_repo_root(
    tmp_path: Path, db_url: URL, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = make_settings(tmp_path)
    assert settings.alembic_ini == ROOT / "alembic.ini"
    engine = make_engine(db_url)
    try:
        await upgrade_head(engine, settings.alembic_ini)
    finally:
        await engine.dispose()


def test_alembic_config_path_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALEMBIC_INI", "/app/alembic.ini")
    assert make_settings(tmp_path).alembic_ini == Path("/app/alembic.ini")


async def test_missing_alembic_config_is_a_clear_error(tmp_path: Path) -> None:
    engine = make_engine("postgresql://u:p@localhost/x")
    with pytest.raises(FileNotFoundError, match="ALEMBIC_INI"):
        await upgrade_head(engine, tmp_path / "alembic.ini")
    await engine.dispose()


# wiring


class BotDown(Exception):
    pass


class FakeMe:
    id = 42


class FakeClient:
    """Stands in for TelegramClient; `run_until_disconnected` blocks until cancelled."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.disconnected = False
        self.return_at_once = False
        self.hang_connect = False

    def add_event_handler(self, callback: Any, event: Any) -> None:
        self.events.append("handler")

    def remove_event_handler(self, callback: Any) -> None:
        pass

    def is_connected(self) -> bool:
        return False

    async def connect(self) -> None:
        self.events.append("connect")
        if self.hang_connect:
            await asyncio.Event().wait()

    async def get_me(self) -> FakeMe:
        self.events.append("get_me")
        return FakeMe()

    async def run_until_disconnected(self) -> None:
        if not self.return_at_once:
            await asyncio.Event().wait()

    async def disconnect(self) -> None:
        self.disconnected = True


class FakeCardService:
    """A card sink. `run` waits for `stop_after`, then raises Stop; `check` raises
    `check_error` when set."""

    def __init__(
        self,
        events: list[str] | None = None,
        stop_after: asyncio.Event | None = None,
        *,
        crash: bool = True,
        check_error: Exception | None = None,
    ) -> None:
        self.events = [] if events is None else events
        self.orchestrator: Any = None
        self.stop_after = stop_after
        self.crash = crash
        self.check_error = check_error
        self.closed = False

    async def check(self) -> None:
        self.events.append("check")
        if self.check_error is not None:
            raise self.check_error

    async def run(self) -> None:
        self.events.append("run")
        if self.stop_after is not None:
            await self.stop_after.wait()
        if self.crash:
            raise Stop()
        await asyncio.Event().wait()

    async def close(self) -> None:
        self.closed = True

    async def publish(self, case: Case, view: CardView) -> int:
        return 1

    async def update(self, message_id: int, view: CardView) -> None:
        pass

    async def notify(self, text: str) -> None:
        pass

    async def notify_strict(self, text: str) -> None:
        pass


class NoLlm:
    async def create(self, **kwargs: Any) -> BetaMessage:
        raise AssertionError("no LLM calls in tests")


def forbidden(what: str) -> Any:
    def factory(*args: Any) -> Any:
        raise AssertionError(f"{what} must not be built")

    return factory


def fake_wiring(client: FakeClient, cards: FakeCardService, **extra: Any) -> Wiring:
    return Wiring(
        **{
            "telegram_client": lambda settings: client,
            "card_bot": lambda settings: cards,
            "llm": lambda settings: NoLlm(),
            **extra,
        }
    )


@pytest.fixture
def ticks(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], asyncio.Event]:
    """Records ticks into the returned list; the event is set on the first one."""
    events: list[str] = []
    ticked = asyncio.Event()
    real_tick = Orchestrator.tick

    async def tick(self: Orchestrator, now: datetime) -> None:
        events.append("tick")
        ticked.set()
        await real_tick(self, now)

    monkeypatch.setattr(Orchestrator, "tick", tick)
    return events, ticked


async def test_startup_order(
    tmp_path: Path,
    db_url: URL,
    monkeypatch: pytest.MonkeyPatch,
    ticks: tuple[list[str], asyncio.Event],
) -> None:
    events, ticked = ticks
    real_recover = Orchestrator.recover

    async def recover(self: Orchestrator, stale_after: timedelta = timedelta(0)) -> None:
        events.append("recover")
        await real_recover(self, stale_after)

    async def migrate(engine: AsyncEngine, ini: Path) -> None:
        events.append("migrate")
        await upgrade_head(engine, ini)

    monkeypatch.setattr(Orchestrator, "recover", recover)
    client = FakeClient(events)
    cards = FakeCardService(events, stop_after=ticked)
    wiring = fake_wiring(client, cards, migrate=migrate)
    with pytest.raises(ExceptionGroup) as raised:
        await asyncio.wait_for(main(make_settings(tmp_path, db_url), wiring), 30)
    assert raised.group_contains(Stop)
    # Handlers go in before connect; the card bot's polling and ticks wait for Telethon to be
    # authorised and the bot's getMe.
    assert events[:7] == ["migrate", "recover", "handler", "handler", "connect", "get_me", "check"]
    assert set(events[7:9]) == {"run", "tick"}
    assert isinstance(cards.orchestrator, Orchestrator)


async def test_nothing_polls_or_ticks_before_telegram_is_up(
    tmp_path: Path, db_url: URL, ticks: tuple[list[str], asyncio.Event]
) -> None:
    events, _ = ticks
    client = FakeClient(events)
    client.hang_connect = True
    cards = FakeCardService(events)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(main(make_settings(tmp_path, db_url), fake_wiring(client, cards)), 3)
    assert events == ["handler", "handler", "connect"]
    assert not (tmp_path / "heartbeat").exists()


async def test_card_bot_get_me_failure_ends_main_before_ticks(
    tmp_path: Path, db_url: URL, ticks: tuple[list[str], asyncio.Event]
) -> None:
    events, _ = ticks
    client = FakeClient(events)
    cards = FakeCardService(events, check_error=BotDown("getMe failed"))
    with pytest.raises(ExceptionGroup) as raised:
        await asyncio.wait_for(
            main(make_settings(tmp_path, db_url), fake_wiring(client, cards)), 30
        )
    assert raised.group_contains(BotDown)
    assert "run" not in events and "tick" not in events
    assert client.disconnected and cards.closed


async def test_a_crashing_task_ends_main(tmp_path: Path, db_url: URL) -> None:
    client = FakeClient([])
    cards = FakeCardService()
    with pytest.raises(ExceptionGroup) as raised:
        await asyncio.wait_for(
            main(make_settings(tmp_path, db_url), fake_wiring(client, cards)), 30
        )
    assert raised.group_contains(Stop)
    assert client.disconnected and cards.closed


async def test_a_hung_tick_ends_main(
    tmp_path: Path, db_url: URL, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hang(self: Orchestrator, now: datetime) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(Orchestrator, "tick", hang)
    monkeypatch.setattr(
        main_module, "write_heartbeat", functools.partial(write_heartbeat, every=0.05, max_tick=0.2)
    )
    client = FakeClient([])
    cards = FakeCardService(crash=False)
    with pytest.raises(ExceptionGroup) as raised:
        await asyncio.wait_for(
            main(make_settings(tmp_path, db_url), fake_wiring(client, cards)), 30
        )
    assert raised.group_contains(TickLoopDown)
    assert client.disconnected and cards.closed


async def test_telegram_disconnect_ends_main(tmp_path: Path, db_url: URL) -> None:
    client = FakeClient([])
    client.return_at_once = True
    cards = FakeCardService(crash=False)
    with pytest.raises(ExceptionGroup) as raised:
        await asyncio.wait_for(
            main(make_settings(tmp_path, db_url), fake_wiring(client, cards)), 30
        )
    assert raised.group_contains(RuntimeError, match="telegram stopped")


async def test_dry_run_builds_no_telegram_objects(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, dry_run=True)
    wiring = Wiring(
        telegram_client=forbidden("TelegramClient"),
        card_bot=forbidden("card bot"),
        llm=forbidden("Anthropic client"),
    )
    engine = make_engine(settings.database_url)
    try:
        app = await build(settings, engine, wiring)
    finally:
        await engine.dispose()
    assert isinstance(app.adapter, DryRunAdapter)
    assert isinstance(app.cards, DryRunCards)
    assert isinstance(app.tracer, NullTracer)
    assert app.kb_editor is None


async def test_build_applies_the_subscription_hosts(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, dry_run=True, subscription_hosts=("sub.next.example",))
    engine = make_engine(settings.database_url)
    try:
        app = await build(settings, engine, Wiring())
        assert mask_text("https://sub.next.example/abc") == "{{subscription_link}}"
        assert app.orchestrator._subscription_base_url == "https://sub.next.example/"
    finally:
        await engine.dispose()
        set_subscription_hosts(DEFAULT_SUBSCRIPTION_HOSTS)


async def test_dry_run_has_no_readiness_model(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, dry_run=True)
    assert settings.readiness_model
    engine = make_engine(settings.database_url)
    try:
        app = await build(settings, engine, Wiring())
    finally:
        await engine.dispose()
    assert app.orchestrator._readiness_model is None


async def test_dry_run_uses_null_tracer_when_langfuse_is_unreachable(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path, dry_run=True, langfuse_public_key="pk", langfuse_secret_key="sk"
    )
    hosts: list[str] = []

    async def unreachable(host: str) -> bool:
        hosts.append(host)
        return False

    engine = make_engine(settings.database_url)
    try:
        app = await build(settings, engine, Wiring(langfuse_reachable=unreachable))
    finally:
        await engine.dispose()
    assert isinstance(app.tracer, NullTracer) and hosts == [settings.langfuse_host]


async def test_kb_editor_is_wired_with_the_deploy_key(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, kb_deploy_key_path=tmp_path / "key")
    engine = make_engine(settings.database_url)
    try:
        app = await build(
            settings, engine, fake_wiring(FakeClient([]), FakeCardService(crash=False))
        )
    finally:
        await engine.dispose()
    assert app.kb_editor is not None
    ssh = app.kb_editor._env["GIT_SSH_COMMAND"]
    assert f"-i {tmp_path / 'key'}" in ssh and "StrictHostKeyChecking=accept-new" in ssh


async def test_spend_limits_are_wired_and_kb_evals_count_toward_them(
    tmp_path: Path, db_url: URL
) -> None:
    settings = make_settings(tmp_path, db_url)
    assert settings.daily_spend_limit_usd == Decimal(3) and settings.new_chat_daily_drafts == 5
    engine = make_engine(settings.database_url)
    try:
        app = await build(
            settings, engine, fake_wiring(FakeClient([]), FakeCardService(crash=False))
        )
        assert app.kb_editor is not None and app.kb_editor._record_spend is not None
        await app.kb_editor._record_spend(Decimal("0.25"))
        spent = await app.orchestrator._repo.get_counter(f"spend:{day_key(datetime.now(UTC))}")
        await app.close()
    finally:
        await engine.dispose()
    assert spent == Decimal("0.25")
    assert app.orchestrator._daily_spend_limit == Decimal(3)
    assert app.orchestrator._new_chat_daily_drafts == 5


async def test_readiness_model_is_wired(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, readiness_model="claude-haiku-test")
    engine = make_engine(settings.database_url)
    try:
        app = await build(
            settings, engine, fake_wiring(FakeClient([]), FakeCardService(crash=False))
        )
    finally:
        await engine.dispose()
    assert app.orchestrator._readiness_model == "claude-haiku-test"


async def test_readiness_settles_before_anything_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class FakeTracer:
        def __init__(self, settings: Settings) -> None:
            pass

        def shutdown(self) -> None:
            events.append("tracer")

    async def settle(
        self: Orchestrator,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> None:
        events.append(f"settle {timeout}")

    async def gateway_close(self: DataGateway) -> None:
        events.append("gateway")

    async def cards_close() -> None:
        events.append("cards")

    monkeypatch.setattr(main_module, "LangfuseTracer", FakeTracer)
    monkeypatch.setattr(Orchestrator, "settle", settle)
    monkeypatch.setattr(DataGateway, "close", gateway_close)
    cards = FakeCardService(crash=False)
    monkeypatch.setattr(cards, "close", cards_close)
    settings = make_settings(tmp_path, langfuse_public_key="pk", langfuse_secret_key="sk")
    engine = make_engine(settings.database_url)
    try:
        app = await build(settings, engine, fake_wiring(FakeClient([]), cards))
        await app.close()
    finally:
        await engine.dispose()
    # A verdict in flight still writes its span; the wait fits in Docker's stop grace.
    assert events[0] == "settle 3.0" and sorted(events[1:]) == ["cards", "gateway", "tracer"]


async def test_lost_updates_are_told_through_the_card_bot(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    cards = FakeCardService(crash=False)
    engine = make_engine(settings.database_url)
    try:
        app = await build(settings, engine, fake_wiring(FakeClient([]), cards))
    finally:
        await engine.dispose()
    assert isinstance(app.adapter, TelegramDmAdapter)
    assert app.adapter._alert == cards.notify
    assert app.adapter._ref is not None
    assert app.adapter._ref("111") == case_ref("111", b"token")


async def test_kb_dir_outside_the_repo_turns_kb_edits_off(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    settings = make_settings(tmp_path, kb_dir=outside)
    engine = make_engine(settings.database_url)
    try:
        app = await build(
            settings, engine, fake_wiring(FakeClient([]), FakeCardService(crash=False))
        )
    finally:
        await engine.dispose()
    assert app.kb_editor is None
    assert "KB edits are off" in caplog.text


async def test_dry_run_main_logs_banner_and_heartbeat_without_anthropic(
    tmp_path: Path,
    db_url: URL,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_client(self: Any, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("dry run constructed an AsyncAnthropic")

    monkeypatch.setattr(anthropic.AsyncAnthropic, "__init__", no_client)
    caplog.set_level(logging.INFO)
    settings = make_settings(tmp_path, db_url, dry_run=True)
    wiring = Wiring(
        telegram_client=forbidden("TelegramClient"),
        card_bot=forbidden("card bot"),
        llm=forbidden("Anthropic client"),
    )
    task = asyncio.create_task(main(settings, wiring))
    try:
        async with asyncio.timeout(30):
            while not settings.heartbeat_path.exists():
                assert not task.done(), task
                await asyncio.sleep(0.05)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert DRY_RUN_BANNER in caplog.text


# deployment files


def test_the_shipped_compose_is_a_dry_run() -> None:
    compose = yaml.safe_load((ROOT / "deploy" / "compose.yml").read_text())
    svc = compose["services"]["assistant"]
    env = svc["environment"]
    assert env["DRY_RUN"] == "true"
    assert svc["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    assert svc["read_only"] and svc["cap_drop"] == ["ALL"]
    assert env["HEARTBEAT_PATH"] in " ".join(svc["healthcheck"]["test"])


def test_env_example_covers_every_required_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    for line in (ROOT / "deploy" / "assistant.env.example").read_text().splitlines():
        if line and not line.startswith("#"):
            monkeypatch.setenv(*line.split("=", 1))
    settings = Settings()
    assert settings.anthropic_api_key.get_secret_value() == "placeholder"
    assert settings.excluded_chat_ids == frozenset()


def test_image_runs_as_non_root_without_secrets() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    users = [line.split()[1] for line in dockerfile.splitlines() if line.startswith("USER ")]
    assert users and users[-1] not in ("root", "0")
    assert 'ENTRYPOINT ["python", "-m", "support_agent.main"]' in dockerfile
    ignored = set((ROOT / ".dockerignore").read_text().split())
    assert {"**/.env", "**/*.session", ".git"} <= ignored
