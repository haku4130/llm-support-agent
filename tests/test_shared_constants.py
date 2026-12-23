"""Constants used in more than one place have one definition."""

from types import ModuleType

import pytest

from support_agent import config, domain, pii, weeks
from support_agent.agent import prompts
from support_agent.channels import telegram_dm
from support_agent.checks import post_check
from support_agent.db import repo, session
from support_agent.kb.editor import KbEditor
from support_agent.observability.tracing import LangfuseTracer
from support_agent.pipeline import followups
from support_agent.tools import customer


@pytest.mark.parametrize(
    ("name", "source", "users"),
    [
        ("MAX_IMAGE_BYTES", domain, [prompts, telegram_dm]),
        ("MOSCOW", weeks, [prompts, followups, customer]),
        ("ALEMBIC_INI", config, [session]),
        ("EMAIL", pii, [post_check]),
        ("HANDLE", pii, [post_check]),
    ],
)
def test_shared_constant_has_one_definition(
    name: str, source: ModuleType, users: list[ModuleType]
) -> None:
    for module in users:
        assert getattr(module, name) is getattr(source, name), module.__name__


def test_no_duplicate_helpers() -> None:
    assert not hasattr(repo.Repo, "is_excluded")
    assert not hasattr(LangfuseTracer, "flush")
    # Kept: the KB editor tests wait on it for the background eval.
    assert hasattr(KbEditor, "wait_idle")
