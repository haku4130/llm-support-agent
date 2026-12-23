from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from support_agent.pii import DEFAULT_SUBSCRIPTION_HOSTS

# The source tree's; the image sets ALEMBIC_INI.
ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr
    model: str = "claude-opus-5-5"
    judge_model: str = "claude-sonnet-5-5"
    # The new-chat filter; empty turns it off.
    gate_model: str = "claude-haiku-5-5"
    # Decides after a customer's message whether the draft can start at once; empty turns it off.
    readiness_model: str = "claude-haiku-5-5"
    effort: str = "medium"

    database_url: str
    bot_dsn: SecretStr
    panel_dsn: SecretStr
    incidents_ssh_target: str

    telegram_api_id: int
    telegram_api_hash: SecretStr
    telethon_session_path: Path
    card_bot_token: SecretStr
    ops_chat_id: int
    cards_topic_id: int
    owner_telegram_id: int
    excluded_chat_ids: frozenset[int] = frozenset()

    batch_silence_seconds: int = 60
    followup_seconds: int = 10800
    stale_card_seconds: int = 600
    tool_call_limit: int = 8
    # Per day in the owner's zone: past the spend nothing new is drafted; a sender without an
    # account gets this many draft rounds.
    daily_spend_limit_usd: Decimal = Decimal(3)
    new_chat_daily_drafts: int = 5

    kb_dir: Path
    kb_repo_dir: Path
    kb_deploy_key_path: Path | None = None
    # JSON list; the first one goes into drafts. Keep in step with the panel.
    subscription_hosts: tuple[str, ...] = DEFAULT_SUBSCRIPTION_HOSTS

    # Tracing is off unless both keys are set.
    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")

    alembic_ini: Path = ALEMBIC_INI
    heartbeat_path: Path = Path("/tmp/support-agent.heartbeat")
    log_level: str = "INFO"
    # Logging stand-ins for Telegram and the card bot, and no LLM calls: a local smoke run.
    dry_run: bool = False

    @field_validator("subscription_hosts")
    @classmethod
    def _hosts(cls, hosts: tuple[str, ...]) -> tuple[str, ...]:
        hosts = tuple(h.strip().lower() for h in hosts)
        if not hosts or not all(hosts):
            raise ValueError("SUBSCRIPTION_HOSTS needs at least one host")
        return hosts

    @property
    def subscription_base_url(self) -> str:
        return f"https://{self.subscription_hosts[0]}/"


@lru_cache
def get_settings() -> Settings:
    return Settings()
