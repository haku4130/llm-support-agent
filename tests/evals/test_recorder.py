import json
from datetime import UTC, datetime

import pytest

from support_agent.data.gateway import DataUnavailable
from support_agent.data.incidents import Incident
from support_agent.evals.cases import SnapshotGateway, validate_snapshot
from support_agent.evals.recorder import RecordingGateway
from tests.tools.conftest import OWN_TG, FakeGateway, FakeIncidents


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def incidents() -> FakeIncidents:
    return FakeIncidents()


@pytest.fixture
def recorder(gateway: FakeGateway, incidents: FakeIncidents) -> RecordingGateway:
    return RecordingGateway(gateway, incidents)


async def test_rows_are_recorded_by_key_as_json(
    recorder: RecordingGateway, gateway: FakeGateway
) -> None:
    gateway.devices["own-short"][0]["device_key"] = "secret-device-key"
    rows = await recorder.subscription_devices("own-short")
    assert rows == gateway.devices["own-short"]
    await recorder.customer_by_telegram(OWN_TG)
    await recorder.customer_transactions(OWN_TG, 20)
    await recorder.active_tariffs()
    await recorder.trial_days()
    snap = recorder.snapshot()
    json.dumps(snap)
    validate_snapshot(snap)
    (device,) = snap["panel"]["subscription_devices"]["own-short"]
    assert "device_key" not in device and device["created_at"] == "2026-03-01T10:00:00"
    assert snap["bot"]["customer_by_telegram"][str(OWN_TG)][0]["user_id"] == 1
    assert snap["bot"]["trial_days"] == 3
    assert snap["bot"]["active_tariffs"] == gateway.tariffs
    assert snap["unavailable"] == []


async def test_snapshot_replays(recorder: RecordingGateway, gateway: FakeGateway) -> None:
    await recorder.subscription_requests("own-short", 30)
    await recorder.customer_subscriptions(OWN_TG)
    replay = SnapshotGateway(recorder.snapshot())
    (request,) = await replay.subscription_requests("own-short", 30)
    assert request["user_agent"] == "AcmeApp/3.2"
    subs = await replay.customer_subscriptions(OWN_TG)
    assert [s["link_id"] for s in subs] == ["own-old1", "own-short"]
    assert await replay.subscription_requests("other", 30) == []


async def test_unavailable_sources_are_recorded(
    recorder: RecordingGateway, gateway: FakeGateway, incidents: FakeIncidents
) -> None:
    gateway.fail_with = DataUnavailable("panel")
    with pytest.raises(DataUnavailable):
        await recorder.subscription_activity("own-short")
    incidents.fail = True
    with pytest.raises(DataUnavailable):
        await recorder.fetch_incidents()
    snap = recorder.snapshot()
    assert snap["unavailable"] == ["incidents", "panel"]
    validate_snapshot(snap)
    with pytest.raises(DataUnavailable):
        await SnapshotGateway(snap).subscription_activity("own-short")


async def test_incidents_are_recorded(recorder: RecordingGateway, incidents: FakeIncidents) -> None:
    assert await recorder.fetch_incidents() == [Incident("loc:IS", "node-b unreachable for 12 min")]
    assert recorder.snapshot()["incidents"] == [
        {"check": "loc:IS", "detail": "node-b unreachable for 12 min"}
    ]


async def test_aware_times_and_missing_columns(
    recorder: RecordingGateway, gateway: FakeGateway
) -> None:
    gateway.activity["own-short"] = [
        {"online_at": datetime(2026, 11, 8, 9, 0, tzinfo=UTC), "first_seen_at": None}
    ]
    await recorder.subscription_activity("own-short")
    (row,) = recorder.snapshot()["panel"]["subscription_activity"]["own-short"]
    assert row == {
        "online_at": "2026-11-08T09:00:00+00:00",
        "first_seen_at": None,
        "node_name": None,
    }
