import pytest

from support_agent.config import Settings, get_settings


def test_defaults(required_env: None) -> None:
    s = Settings()
    assert (s.model, s.effort, s.batch_silence_seconds) == ("claude-opus-5-5", "medium", 60)
    assert (s.followup_seconds, s.tool_call_limit) == (10800, 8)
    assert s.stale_card_seconds == 600
    assert s.excluded_chat_ids == frozenset()
    assert s.subscription_hosts == ("sub.acmevpn.example", "links.acmevpn.example")
    assert s.subscription_base_url == "https://sub.acmevpn.example/"


def test_readiness_model_default_and_env(
    required_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert Settings.model_fields["readiness_model"].default == "claude-haiku-5-5"
    monkeypatch.setenv("READINESS_MODEL", "claude-sonnet-5-5")
    assert Settings().readiness_model == "claude-sonnet-5-5"
    monkeypatch.setenv("READINESS_MODEL", "")
    assert Settings().readiness_model == ""


def test_secrets_not_in_repr(required_env: None) -> None:
    assert "sk-test" not in repr(Settings())


def test_excluded_chat_ids_parsed_from_json(
    required_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXCLUDED_CHAT_IDS", "[1, -2]")
    assert Settings().excluded_chat_ids == frozenset({1, -2})


def test_get_settings_is_cached(required_env: None) -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()


def test_subscription_hosts_from_json_env(
    required_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUBSCRIPTION_HOSTS", '[" Sub.New.example ", "sub.acmevpn.example"]')
    s = Settings()
    assert s.subscription_hosts == ("sub.new.example", "sub.acmevpn.example")
    assert s.subscription_base_url == "https://sub.new.example/"


def test_empty_subscription_hosts_rejected(
    required_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUBSCRIPTION_HOSTS", "[]")
    with pytest.raises(ValueError):
        Settings()
