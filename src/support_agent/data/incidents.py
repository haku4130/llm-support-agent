import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass

from support_agent.data.gateway import DataUnavailable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Incident:
    check: str
    detail: str


def _parse(stdout: bytes) -> list[Incident]:
    data = json.loads(stdout)
    if not isinstance(data, list):
        raise ValueError("expected a list")
    incidents = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("expected objects")
        check, detail = item.get("check"), item.get("detail")
        if not isinstance(check, str) or not isinstance(detail, str):
            raise ValueError("expected string check and detail")
        incidents.append(Incident(check, detail))
    return incidents


async def fetch_incidents(ssh_target: str, timeout: float = 10) -> list[Incident]:  # noqa: ASYNC109
    """Alerts that are firing now, from the monitoring host via a forced-command SSH key."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *("ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_target),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as e:
        raise DataUnavailable("incidents") from e
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await proc.communicate()
    except TimeoutError as e:
        raise DataUnavailable("incidents") from e
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
    if proc.returncode != 0:
        log.warning(
            "incidents: ssh exit %s: %s", proc.returncode, stderr[-500:].decode(errors="replace")
        )
        raise DataUnavailable("incidents")
    try:
        return _parse(stdout)
    except ValueError as e:
        log.warning("incidents: bad output: %s", e)
        raise DataUnavailable("incidents") from e
