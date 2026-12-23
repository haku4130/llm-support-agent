from collections.abc import Iterator

import pytest
from sqlalchemy.engine import URL
from testcontainers.community.postgres import PostgresContainer

REQUIRED_ENV = {
    "ANTHROPIC_API_KEY": "sk-test-key",
    "DATABASE_URL": "postgresql://u:p@localhost/support",
    "BOT_DSN": "postgresql://u:p@localhost/bot",
    "PANEL_DSN": "postgresql://u:p@localhost/panel",
    "INCIDENTS_SSH_TARGET": "host",
    "TELEGRAM_API_ID": "1",
    "TELEGRAM_API_HASH": "hash",
    "TELETHON_SESSION_PATH": "/tmp/test.session",
    "CARD_BOT_TOKEN": "token",
    "OPS_CHAT_ID": "-1",
    "CARDS_TOPIC_ID": "1",
    "OWNER_TELEGRAM_ID": "1",
    "KB_DIR": "/tmp/kb",
    "KB_REPO_DIR": "/tmp/kb-repo",
    "LANGFUSE_HOST": "http://localhost:3000",
    "LANGFUSE_PUBLIC_KEY": "pk",
    "LANGFUSE_SECRET_KEY": "sk",
}


@pytest.fixture
def required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in REQUIRED_ENV.items():
        monkeypatch.setenv(key, value)


@pytest.fixture(scope="session")
def server() -> Iterator[URL]:
    """One support-DB Postgres for every test directory that uses tests.db fixtures."""
    with PostgresContainer("postgres:17.9", username="postgres", password="postgres") as pg:
        yield URL.create(
            "postgresql+asyncpg",
            username="postgres",
            password="postgres",
            host=pg.get_container_host_ip(),
            port=int(pg.get_exposed_port(5432)),
            database="postgres",
        )
