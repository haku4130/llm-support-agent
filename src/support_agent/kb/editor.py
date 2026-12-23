"""Accepted KB edits: one bullet appended to a KB file, committed and pushed with the deploy
key, the KB reloaded, then an informational eval run whose result goes to the owner."""

import asyncio
import json
import logging
import os
import re
import shlex
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from anthropic import AsyncAnthropic

from support_agent.agent.loop import AnthropicLlm
from support_agent.agent.schema import KbSuggestion
from support_agent.config import get_settings
from support_agent.evals.run import main as eval_main
from support_agent.kb.loader import KnowledgeBase

log = logging.getLogger(__name__)

NAME = re.compile(r"[a-z0-9-]+\.md")
MAX_TEXT = 500
SUBJECT_CHARS = 60
TAIL_CHARS = 300
AUTHOR_NAME, AUTHOR_EMAIL = "support-agent", "support-agent@localhost"
EVAL_MAX_USD = "3"
_BULLET = re.compile(r"^[-*•]\s*")
# The KB is rendered into the system prompt between these tags.
_PROMPT_TAGS = re.compile(r"kb_file|customer_message", re.IGNORECASE)
_REJECTED = ("[rejected]", "non-fast-forward", "fetch first")
_IDENTITY = ("-c", f"user.name={AUTHOR_NAME}", "-c", f"user.email={AUTHOR_EMAIL}")


class KbEditError(Exception):
    """A KB edit that did not happen; the message is shown on the card."""


class KbPushFailed(Exception):
    """The commit is made locally; only the push failed."""

    def __init__(self, sha: str, stderr_tail: str) -> None:
        super().__init__(f"push failed: {stderr_tail}")
        self.sha = sha
        self.stderr_tail = stderr_tail


@dataclass(frozen=True)
class GitResult:
    code: int
    stdout: str
    stderr: str
    timed_out: bool = False


GitRunner = Callable[[Sequence[str], Path, float, Mapping[str, str] | None], Awaitable[GitResult]]
Notify = Callable[[str], Awaitable[None]]
EvalRunner = Callable[[Sequence[str]], Awaitable[int]]
RecordSpend = Callable[[Decimal], Awaitable[None]]


async def run_git(
    args: Sequence[str],
    cwd: Path,
    timeout: float,  # noqa: ASYNC109
    env: Mapping[str, str] | None = None,
) -> GitResult:
    """No shell; a git that outlives `timeout` is killed and reaped before this returns."""
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=cwd,
        env=None if env is None else dict(env),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout):
            out, err = await proc.communicate()
    except TimeoutError:
        return GitResult(-1, "", f"git timed out after {timeout}s", timed_out=True)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    return GitResult(
        proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
    )


async def settings_eval_runner(argv: Sequence[str]) -> int:
    """The eval CLI in-process, with the service's own API key."""
    key = get_settings().anthropic_api_key.get_secret_value()
    client = AsyncAnthropic(api_key=key)
    try:
        return await eval_main(argv, llm=AnthropicLlm(client))
    finally:
        await client.close()


def _tail(text: str) -> str:
    return " ".join(text.split())[-TAIL_CHARS:]


def kb_line(text: str) -> str:
    """The bullet text as it will be committed. It ends up in the system prompt, so angle
    brackets, control and format characters are neutralised."""
    chars = []
    for ch in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(ch)
        if category == "Cc":
            chars.append(" ")
        elif category != "Cf":
            chars.append(ch)
    line = " ".join("".join(chars).split()).replace("<", "‹").replace(">", "›")
    line = _BULLET.sub("", line)[:MAX_TEXT].rstrip()
    if not line:
        raise ValueError("правка базы отклонена: пустой текст")
    if _PROMPT_TAGS.search(line):
        raise ValueError("правка базы отклонена: текст похож на разметку промпта")
    return line


def _append(path: Path, file: str, line: str) -> bytes:
    """Appends the bullet as a tight list item; returns the original content for a rollback."""
    original = path.read_bytes()
    text = original.decode("utf-8")
    if f"- {line}" in (existing.strip() for existing in text.splitlines()):
        raise ValueError(f"правка базы отклонена: этот факт уже есть в {file}")
    separator = "" if not text or text.endswith("\n") else "\n"
    path.write_text(f"{text}{separator}- {line}\n", "utf-8")
    return original


def _restore(path: Path, original: bytes) -> None:
    path.write_bytes(original)


def _drop_stale_lock(repo_dir: Path) -> None:
    lock = repo_dir / ".git" / "index.lock"
    if lock.exists():
        log.warning("removing stale %s after a git timeout", lock)
        lock.unlink(missing_ok=True)


def _cost(path: Path) -> Decimal | None:
    try:
        total = json.loads(path.read_text("utf-8"), parse_float=Decimal)["summary"]["all"]
        return Decimal(str(total["cost_usd"]["total"]))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        return None


def _report(path: Path) -> str:
    try:
        data = json.loads(path.read_text("utf-8"))
        s = data["summary"]["all"]
        line = f"прошло {s['passed']}/{s['cases']}"
        if s.get("send_as_is_rate") is not None:
            line += f", без правок {s['send_as_is_rate']:.0%}"
        line += f", ${float(s['cost_usd']['total']):.2f}"
        if blocking := data.get("blocking_failures"):
            line += f", блокирующих провалов: {len(blocking)}"
        budget = data.get("budget") or {}
        if budget.get("stopped"):
            line += f", остановлен по бюджету, пропущено {len(budget.get('skipped') or [])}"
        return line
    except (OSError, ValueError, KeyError, TypeError):
        return "отчёта нет"


_PASSED_ENV = ("PATH", "HOME", "LANG", "SSH_AUTH_SOCK")


def _git_env(environ: Mapping[str, str]) -> dict[str, str]:
    """What git and ssh need, and none of the service's secrets."""
    env = {k: v for k, v in environ.items() if k in _PASSED_ENV or k.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


class KbEditor:
    def __init__(
        self,
        kb: KnowledgeBase,
        repo_dir: Path,
        kb_subdir: str = "kb",
        runner: GitRunner = run_git,
        notify: Notify | None = None,
        eval_runner: EvalRunner = settings_eval_runner,
        record_spend: RecordSpend | None = None,
        *,
        deploy_key: Path | None = None,
        git_timeout: float = 60,
    ) -> None:
        self._kb = kb
        self._repo_dir = repo_dir
        self._kb_dir = repo_dir / kb_subdir
        self._runner = runner
        self._notify = notify
        self._eval_runner = eval_runner
        self._record_spend = record_spend
        self._timeout = git_timeout
        self._env = _git_env(os.environ)
        if deploy_key is not None:
            key = shlex.quote(str(deploy_key))
            self._env["GIT_SSH_COMMAND"] = (
                f"ssh -i {key} -o IdentitiesOnly=yes -o BatchMode=yes"
                " -o StrictHostKeyChecking=accept-new"
            )
        self._lock = asyncio.Lock()
        self._running = 0
        # Kept so the running eval task isn't garbage-collected.
        self._tasks: set[asyncio.Task[None]] = set()
        self._eval_task: asyncio.Task[None] | None = None
        self._eval_again = False
        self._eval_sha = ""

    async def accept(self, suggestion: KbSuggestion) -> str:
        """The commit sha. ValueError for a suggestion that can't be applied, KbEditError when
        git or the sync failed (nothing committed), KbPushFailed when only the push failed."""
        path = self._path(suggestion.file)
        line = kb_line(suggestion.text)
        rel = path.relative_to(self._repo_dir).as_posix()
        async with self._lock:
            status = await self._check("status", "--porcelain", "--", rel)
            if status.stdout.strip():
                raise KbEditError(f"в {rel} есть незакоммиченные правки")
            # Other tracked changes would fail the rebase with a misleading reason.
            dirty = await self._check("status", "--porcelain", "--untracked-files=no")
            if files := [line[3:] for line in dirty.stdout.splitlines() if line.strip()]:
                raise KbEditError(
                    "в репозитории базы есть незакоммиченные изменения: " + ", ".join(files)
                )
            # The owner edits the KB directly too: start from the remote's head.
            branch = await self._sync()
            await self._commit(path, rel, suggestion.file, line)
            push_error = await self._push(branch)
            sha = (await self._check("rev-parse", "HEAD")).stdout.strip()
            try:
                self._kb.reload_if_changed()
            except Exception:
                log.exception("KB reload after commit %s failed", sha)
            self._schedule_eval(sha)
        if push_error is not None:
            raise KbPushFailed(sha, push_error)
        return sha

    async def wait_idle(self) -> None:
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    def _path(self, file: str) -> Path:
        if not NAME.fullmatch(file):
            raise ValueError(f"правка базы отклонена: недопустимое имя файла «{file}»")
        path = self._kb_dir / file
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"правка базы отклонена: файла {file} нет в базе")
        return path

    async def _git(self, *args: str) -> GitResult:
        self._running += 1
        try:
            result = await self._runner(args, self._repo_dir, self._timeout, self._env)
        finally:
            self._running -= 1
        if result.timed_out and self._running == 0:
            _drop_stale_lock(self._repo_dir)
        return result

    async def _check(self, *args: str) -> GitResult:
        result = await self._git(*args)
        if result.code != 0:
            name = next((a for a in args if not a.startswith("-") and "=" not in a), "git")
            raise KbEditError(f"git {name} не прошёл: {_tail(result.stderr)}")
        return result

    async def _sync(self) -> str:
        """Fetches and rebases onto the remote branch; on failure nothing is left half-done."""
        branch = (await self._check("symbolic-ref", "--short", "HEAD")).stdout.strip()
        fetch = await self._git("fetch", "-q", "origin")
        if fetch.code != 0:
            raise KbEditError(f"не удалось получить базу из репозитория: {_tail(fetch.stderr)}")
        rebase = await self._git(*_IDENTITY, "rebase", "-q", f"origin/{branch}")
        if rebase.code != 0:
            await self._git("rebase", "--abort")
            raise KbEditError(
                f"локальная база разошлась с репозиторием, rebase не прошёл: {_tail(rebase.stderr)}"
            )
        return branch

    async def _push(self, branch: str) -> str | None:
        """None when pushed; a rejected push is rebased and retried once."""
        push = await self._git("push", "-q", "origin", f"HEAD:refs/heads/{branch}")
        if push.code != 0 and any(s in push.stderr for s in _REJECTED):
            try:
                await self._sync()
            except KbEditError as e:
                return str(e)
            push = await self._git("push", "-q", "origin", f"HEAD:refs/heads/{branch}")
        return None if push.code == 0 else _tail(push.stderr)

    async def _commit(self, path: Path, rel: str, file: str, line: str) -> None:
        original = _append(path, file, line)
        try:
            await self._check("add", "--", rel)
            await self._check(
                *_IDENTITY,
                *("-c", "commit.gpgsign=false", "commit", "-q"),
                *("--author", f"{AUTHOR_NAME} <{AUTHOR_EMAIL}>"),
                *("-m", f"kb: {file}: {line[:SUBJECT_CHARS]}", "--", rel),
            )
        except BaseException:
            _restore(path, original)
            await self._git("reset", "-q", "--", rel)
            raise

    # eval run

    def _schedule_eval(self, sha: str) -> None:
        """One run at a time; accepts during a run queue a single rerun on the latest KB."""
        self._eval_sha = sha
        if self._eval_task is not None and not self._eval_task.done():
            self._eval_again = True
            return
        task = asyncio.create_task(self._eval_loop())
        self._eval_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _eval_loop(self) -> None:
        while True:
            self._eval_again = False
            await self._run_eval(self._eval_sha)
            if not self._eval_again:
                return

    async def _run_eval(self, sha: str) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = self._repo_dir / "evals" / "runs" / f"{stamp}-kb-{sha[:7]}.json"
        argv = [
            *("--cases", str(self._repo_dir / "evals" / "cases")),
            *("--kb", str(self._kb_dir)),
            *("--out", str(out)),
            *("--max-usd", EVAL_MAX_USD),
        ]
        try:
            code = await self._eval_runner(argv)
            line = f"eval после правки базы {sha[:7]}: {_report(out)}, exit {code}"
        except (Exception, SystemExit) as e:
            log.exception("eval run after KB commit %s failed", sha)
            line = f"eval после правки базы {sha[:7]} не прошёл: {type(e).__name__}: {e}"
        await self._spend(out)
        if self._notify is None:
            log.info("%s", line)
            return
        try:
            await self._notify(line)
        except Exception:
            log.exception("eval result notify failed")

    async def _spend(self, out: Path) -> None:
        """The run's cost, from its report, whatever the exit code: a stopped or failed run
        has spent money too."""
        cost = _cost(out)
        if self._record_spend is None or cost is None:
            return
        try:
            await self._record_spend(cost)
        except Exception:
            log.exception("recording the eval spend failed")
