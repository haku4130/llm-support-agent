import stat
from pathlib import Path
from typing import Any

import pytest
from scripts import telethon_login


class FakeClient:
    def __init__(self, session: str, api_id: int, api_hash: str, **kwargs: Any) -> None:
        self.session = Path(session)
        self.kwargs = kwargs
        self.started = False
        self.disconnected = False

    async def start(self) -> None:
        self.started = True
        self.session.write_bytes(b"sqlite")
        self.session.chmod(0o644)

    async def disconnect(self) -> None:
        self.disconnected = True


@pytest.mark.parametrize("var", ["HTTPS_PROXY", "ALL_PROXY", "https_proxy", "all_proxy"])
def test_refuses_with_a_proxy_set(
    var: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(var, "socks5://127.0.0.1:1080")
    assert telethon_login.run() == 2
    assert var in capsys.readouterr().err


async def test_writes_the_session_with_mode_600(tmp_path: Path) -> None:
    clients: list[FakeClient] = []

    def factory(*args: Any, **kwargs: Any) -> FakeClient:
        clients.append(FakeClient(*args, **kwargs))
        return clients[-1]

    session = await telethon_login.login(tmp_path / "s" / "support", 1, "hash", factory)
    assert session == tmp_path / "s" / "support.session"
    assert stat.S_IMODE(session.stat().st_mode) == 0o600
    assert stat.S_IMODE(session.parent.stat().st_mode) == 0o700
    (client,) = clients
    assert client.started and client.disconnected
    assert "proxy" not in client.kwargs
