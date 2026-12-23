"""Creates the Telethon session of the support account. Interactive: asks for the phone, the
login code and the 2FA password. Run it on the server, through no proxy or VPN:

    uv run python scripts/telethon_login.py
"""

import asyncio
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from telethon import TelegramClient

from support_agent.channels.telegram_dm import session_file
from support_agent.config import get_settings

PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
REMINDER = (
    "The session must be created and used from this server's IP only. "
    "Never copy it to another machine and never put a proxy or VPN in front of it."
)


def proxies(env: Mapping[str, str]) -> list[str]:
    return [name for name in PROXY_VARS if env.get(name)]


async def login(
    path: Path,
    api_id: int,
    api_hash: str,
    client_factory: Callable[..., Any] = TelegramClient,
) -> Path:
    """The session file, mode 600 in a directory of mode 700."""
    session = session_file(path)
    session.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    session.parent.chmod(0o700)
    client = client_factory(str(session), api_id, api_hash)
    try:
        # Prompts for the phone, the code and the 2FA password.
        await client.start()
    finally:
        await client.disconnect()
    session.chmod(0o600)
    return session


def run() -> int:
    if found := proxies(os.environ):
        print(f"refusing to log in: proxy variables are set: {', '.join(found)}", file=sys.stderr)
        return 2
    print(REMINDER)
    settings = get_settings()
    os.umask(0o077)
    session = asyncio.run(
        login(
            settings.telethon_session_path,
            settings.telegram_api_id,
            settings.telegram_api_hash.get_secret_value(),
        )
    )
    print(f"session written to {session} (mode 600)")
    return 0


if __name__ == "__main__":
    sys.exit(run())
