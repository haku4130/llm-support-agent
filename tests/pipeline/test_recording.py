from datetime import datetime
from pathlib import Path

from support_agent.data.gateway import DataUnavailable
from support_agent.db.repo import Repo
from support_agent.domain import InboundMessage, OwnerReply
from support_agent.evals.cases import DEFAULT_SENDER, SnapshotGateway, load_cases
from support_agent.evals.harvest import export_candidates
from support_agent.pipeline.orchestrator import Orchestrator
from tests.agent.fakes import final, tool_use
from tests.pipeline.conftest import THREAD, ScriptedLlm
from tests.tools.conftest import OWN_TG, FakeGateway


async def test_draft_records_the_snapshot(
    orch: Orchestrator, msg: InboundMessage, llm: ScriptedLlm, repo: Repo, after_silence: datetime
) -> None:
    llm.responses = [tool_use("get_my_devices"), final()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.trace is not None
    snap = case.trace["snapshot"]
    assert set(snap["bot"]["customer_by_telegram"]) == {str(OWN_TG)}
    assert snap["panel"]["subscription_devices"]["own-short"][0]["device_model"] == "iPhone 15"
    assert snap["unavailable"] == []


async def test_snapshot_records_unavailable_source(
    orch: Orchestrator,
    msg: InboundMessage,
    llm: ScriptedLlm,
    gateway: FakeGateway,
    repo: Repo,
    after_silence: datetime,
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    llm.responses = [tool_use("get_my_devices"), final()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    case = await repo.latest_case(THREAD)
    assert case is not None and case.trace is not None
    assert case.trace["snapshot"]["unavailable"] == ["panel"]


async def test_owner_reply_candidate_replays(
    orch: Orchestrator,
    msg: InboundMessage,
    llm: ScriptedLlm,
    repo: Repo,
    reply: OwnerReply,
    after_silence: datetime,
    tmp_path: Path,
) -> None:
    llm.responses = [tool_use("get_subscription_requests"), final()]
    await orch.on_message(msg)
    await orch.tick(after_silence)
    await orch.on_owner_reply(reply)
    (candidate,) = await repo.eval_candidates()
    assert candidate["input_json"]["sender_telegram_id"] == OWN_TG
    assert candidate["input_json"]["snapshot"]["panel"]["subscription_requests"]
    assert await export_candidates(repo, tmp_path) == 1
    (case,) = load_cases(tmp_path)
    assert case.reference_reply == reply.text and case.sender_telegram_id == DEFAULT_SENDER
    replay = SnapshotGateway(case.tool_snapshot)
    (sub,) = [
        s for s in await replay.customer_subscriptions(DEFAULT_SENDER) if s["status"] == "active"
    ]
    (request,) = await replay.subscription_requests(sub["link_id"], 30)
    assert request["user_agent"] == "AcmeApp/3.2"
