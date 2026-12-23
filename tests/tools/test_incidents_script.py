import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from support_agent.data.gateway import DataUnavailable
from support_agent.data.incidents import Incident, fetch_incidents

SCRIPT = Path(__file__).parents[2] / "deploy" / "monitoring" / "print-alerts"

RunScript = Callable[..., Any]


def _run(
    tmp_path: Path, state: object, *argv: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "state.json"
    if state is not None:
        path.write_text(json.dumps(state))
    env = {**os.environ, "ALERTER_STATE": str(path), **(extra_env or {})}
    return subprocess.run(
        [str(SCRIPT), *argv], env=env, input="ignored", capture_output=True, text=True, timeout=10
    )


@pytest.fixture
def run_script(tmp_path: Path) -> RunScript:
    def run(state: object, *argv: str, **env: str) -> Any:
        proc = _run(tmp_path, state, *argv, extra_env=env)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    return run


def test_incidents_script_prints_only_alerted(run_script: RunScript) -> None:
    state = {"probes": {"loc:A": {"firing": True, "message": "x"}, "loc:B": {"firing": False}}}
    assert run_script(state) == [{"check": "loc:A", "detail": "x"}]


def test_script_detail_defaults_to_empty(run_script: RunScript) -> None:
    state = {"probes": {"n:1": {"firing": True}, "n:2": {"firing": "yes"}, "n:3": "junk"}}
    assert run_script(state) == [{"check": "n:1", "detail": ""}]


def test_script_without_checks(run_script: RunScript) -> None:
    assert run_script({"other": 1}) == []


def test_script_ignores_input(run_script: RunScript) -> None:
    state = {"probes": {"loc:A": {"firing": True, "message": "x"}}}
    out = run_script(state, "--state", "/etc/passwd", SSH_ORIGINAL_COMMAND="cat /etc/passwd")
    assert out == [{"check": "loc:A", "detail": "x"}]


def test_script_missing_file_fails_cleanly(tmp_path: Path) -> None:
    proc = _run(tmp_path, None)
    assert proc.returncode == 1
    assert proc.stdout == "" and "state.json" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_script_bad_json_fails_cleanly(tmp_path: Path) -> None:
    (tmp_path / "state.json").write_text("{not json")
    env = {**os.environ, "ALERTER_STATE": str(tmp_path / "state.json")}
    proc = subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 1 and proc.stdout == "" and "Traceback" not in proc.stderr


def test_script_is_executable() -> None:
    assert os.access(SCRIPT, os.X_OK)
    assert SCRIPT.read_text().startswith("#!/usr/bin/env python3\n")


@pytest.fixture
def fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "ssh.log"

    def make(body: str) -> Path:
        ssh = bindir / "ssh"
        ssh.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" stdin: > "{log}"\ncat >> "{log}"\n{body}\n')
        ssh.chmod(0o755)
        return log

    return make


async def test_fetch_incidents_through_script(
    fake_ssh: Callable[[str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"probes": {"loc:A": {"firing": True, "message": "x"}}}))
    monkeypatch.setenv("ALERTER_STATE", str(state))
    log = fake_ssh(f'exec "{SCRIPT}"')
    assert await fetch_incidents("incidents") == [Incident("loc:A", "x")]
    # argv one per line, then whatever ssh got on stdin
    assert log.read_text().split("\n") == [
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "incidents",
        "stdin:",
        "",
    ]


@pytest.mark.parametrize(
    "body",
    [
        "echo 'permission denied' >&2; exit 255",
        "echo '{not json'",
        'echo \'{"check": "x"}\'',
        'echo \'[{"check": 1, "detail": "x"}]\'',
        "echo '[\"loc:A\"]'",
    ],
)
async def test_fetch_incidents_failures(fake_ssh: Callable[[str], Path], body: str) -> None:
    fake_ssh(body)
    with pytest.raises(DataUnavailable) as e:
        await fetch_incidents("incidents")
    assert e.value.source == "incidents"


async def test_fetch_incidents_timeout_kills_process(
    fake_ssh: Callable[[str], Path], tmp_path: Path
) -> None:
    pid_file = tmp_path / "pid"
    fake_ssh(f'echo $$ > "{pid_file}"; exec sleep 30')
    start = time.monotonic()
    with pytest.raises(DataUnavailable):
        await fetch_incidents("incidents", timeout=0.5)
    assert time.monotonic() - start < 5
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_fetch_incidents_without_ssh_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(DataUnavailable):
        await fetch_incidents("incidents")
