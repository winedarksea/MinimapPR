"""HassBridge delivery guarantees across session loss, offline backlog, and purge.

Regression tests for: a failed publish losing the rest of the drained batch,
the offline backlog crowding out the reconnect birth message, discovery not
being republished after a reconnect, and purge being undone by reconcile.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from minimappr.core.hass.transport import MqttPublish
from tests.hass_helpers import (
    RecordingMqttTransport,
    build_test_bridge,
    node,
    snapshot,
    static_snapshot_provider,
    zone,
)

AVAILABILITY_TOPIC = "minimappr/status"
ZONE_CONFIG_TOPIC = "homeassistant/binary_sensor/minimappr/zone_occupancy_z1/config"


def _impulse(topic: str, payload: str = "fire") -> MqttPublish:
    return MqttPublish(topic=topic, payload=payload, coalescable=False)


# -- (a) a failed publish must not lose the rest of the batch ------------------


@pytest.mark.asyncio
async def test_failed_publish_requeues_the_unsent_remainder_in_order(
    tmp_path: Path, monkeypatch
) -> None:
    transport = RecordingMqttTransport(fail_publish_once_on={"minimappr/alert/b"})
    bridge, _ = build_test_bridge(tmp_path, monkeypatch, transport=transport)
    await bridge._connect_once()
    transport.clear()

    for name in ("a", "b", "c", "d"):
        assert bridge.enqueue(_impulse(f"minimappr/alert/{name}"))
    await bridge._flush_outbound()

    assert transport.topics() == ["minimappr/alert/a"]
    assert bridge.connection_state == "error"

    await bridge._connect_once()
    alert_topics = [topic for topic in transport.topics() if topic.startswith("minimappr/alert/")]
    assert alert_topics == [
        "minimappr/alert/a",
        "minimappr/alert/b",
        "minimappr/alert/c",
        "minimappr/alert/d",
    ]
    await bridge.stop()


# -- (b) offline backlog coalesces and never blocks the birth message ---------


@pytest.mark.asyncio
async def test_offline_updates_to_one_topic_coalesce_instead_of_filling_the_queue(
    tmp_path: Path, monkeypatch
) -> None:
    bridge, transport = build_test_bridge(tmp_path, monkeypatch, queue_size=3)
    for value in range(10):
        assert bridge.enqueue(MqttPublish(topic="minimappr/x", payload=str(value), retain=True))
    assert bridge.metrics.messages_dropped_queue_full == 0

    await bridge._connect_once()
    assert transport.count_for("minimappr/x") == 1
    assert transport.payload_for("minimappr/x") == "9"
    await bridge.stop()


@pytest.mark.asyncio
async def test_reconnect_birth_message_is_delivered_even_with_a_full_queue(
    tmp_path: Path, monkeypatch
) -> None:
    bridge, transport = build_test_bridge(tmp_path, monkeypatch, queue_size=3)
    # Impulses cannot be coalesced, so these genuinely fill the queue.
    for name in ("a", "b", "c"):
        assert bridge.enqueue(_impulse(f"minimappr/alert/{name}"))
    assert bridge.enqueue(_impulse("minimappr/alert/overflow")) is False

    await bridge._connect_once()

    assert transport.retained()[AVAILABILITY_TOPIC] == "online"
    assert transport.topics()[0] == AVAILABILITY_TOPIC, "birth must precede the backlog"
    await bridge.stop()


@pytest.mark.asyncio
async def test_offline_polling_never_crowds_out_availability(tmp_path: Path, monkeypatch) -> None:
    bridge, transport = build_test_bridge(tmp_path, monkeypatch, queue_size=4)
    bridge.set_state_snapshot_provider(
        static_snapshot_provider(snapshot(zones=(zone("z1"), zone("z2")), nodes=(node("n1"),)))
    )
    for _ in range(20):
        await bridge._collect_pending()

    await bridge._connect_once()
    assert transport.retained()[AVAILABILITY_TOPIC] == "online"
    await bridge.stop()


# -- (c) reconnect republishes discovery; ledger tracks only enqueued configs --


@pytest.mark.asyncio
async def test_reconnect_republishes_discovery_after_broker_lost_retained(
    tmp_path: Path, monkeypatch
) -> None:
    transport = RecordingMqttTransport()
    bridge, _ = build_test_bridge(tmp_path, monkeypatch, transport=transport)
    bridge.set_state_snapshot_provider(static_snapshot_provider(snapshot(zones=(zone("z1"),))))
    await bridge._connect_once()
    assert ZONE_CONFIG_TOPIC in transport.retained()

    # Broker restarted without persistence: every retained message is gone.
    transport._retained.clear()
    transport.clear()
    transport._fail_publish_once_on.add("minimappr/alert/trigger")
    bridge.enqueue(_impulse("minimappr/alert/trigger"))
    await bridge._flush_outbound()
    assert bridge.connection_state == "error"

    await bridge._connect_once()
    assert ZONE_CONFIG_TOPIC in transport.retained()
    await bridge.stop()


@pytest.mark.asyncio
async def test_reconcile_records_ledger_only_for_enqueued_configs(
    tmp_path: Path, monkeypatch
) -> None:
    bridge, _ = build_test_bridge(tmp_path, monkeypatch, queue_size=1)
    bridge.set_state_snapshot_provider(
        static_snapshot_provider(snapshot(zones=(zone("z1"), zone("z2")), nodes=(node("n1"),)))
    )
    await bridge._collect_pending()

    # Distinct discovery configs cannot coalesce: only one fit the queue.
    assert bridge.status()["discovery_entity_count"] == 1

    assert bridge.enqueue(_impulse("minimappr/alert/blocked")) is False


# -- (d) purge sticks until explicitly re-enabled ------------------------------


@pytest.mark.asyncio
async def test_purge_is_not_undone_by_the_next_reconcile_or_reconnect(
    tmp_path: Path, monkeypatch
) -> None:
    bridge, transport = build_test_bridge(tmp_path, monkeypatch)
    bridge.set_state_snapshot_provider(
        static_snapshot_provider(snapshot(zones=(zone("z1"),), nodes=(node("n1"),)))
    )
    await bridge._connect_once()
    await bridge.purge_discovery()
    await bridge._flush_outbound()
    assert transport.retained() == {}

    bridge.request_reconcile()
    await bridge._publish_cycle_once()
    await bridge.stop()
    await bridge._connect_once()

    assert transport.retained() == {}, "purge must stick across reconcile and reconnect"
    assert bridge.status()["discovery_purged"] is True
    await bridge.stop()


@pytest.mark.asyncio
async def test_purge_survives_a_restart_until_discovery_is_resumed(
    tmp_path: Path, monkeypatch
) -> None:
    provider = static_snapshot_provider(snapshot(zones=(zone("z1"),)))
    bridge, transport = build_test_bridge(tmp_path, monkeypatch)
    bridge.set_state_snapshot_provider(provider)
    await bridge._connect_once()
    await bridge.purge_discovery()
    await bridge._flush_outbound()
    await bridge.stop()

    restarted, _ = build_test_bridge(tmp_path, monkeypatch, transport=transport)
    restarted.set_state_snapshot_provider(provider)
    restarted._ledger.load()
    await restarted._connect_once()
    assert transport.retained() == {}

    restarted.resume_discovery()
    await restarted._publish_cycle_once()
    assert ZONE_CONFIG_TOPIC in transport.retained()
    assert transport.retained()[AVAILABILITY_TOPIC] == "online"
    assert restarted.status()["discovery_purged"] is False
    await restarted.stop()
