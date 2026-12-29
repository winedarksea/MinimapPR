"""At shutdown the fusion node releases the calls it still holds; their alerts
must still be sent, and must not move a camera that was already let go."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.core.hass import bridge as bridge_module
from minimappr.core.hass.transport import MqttPublish
from minimappr.main import app
from tests.entity_alert_scene import COYOTE, LONG_GRACE_SECONDS, EntityAlertScene
from tests.hass_helpers import RecordingMqttTransport, build_test_bridge

HELD_CALL_RULE = {
    "id": "held_coyote",
    "when": {"labels": [COYOTE], "reporting_modalities": ["omni"], "min_confidence": 0.5},
    "actions": [
        {"type": "alert", "destination": "hass", "payload": {"topic": "coyote_heard", "message": "ON"}},
        # Reaches the bridge through the live hub instead of the rule handler.
        {"type": "alert", "destination": "cop"},
        # A still needs no target position, so only the camera shutdown can refuse it.
        {"type": "capture", "destination": "effector", "payload": {"node_id": "camera-1"}},
    ],
}


def test_alerts_of_held_calls_are_delivered_at_shutdown_without_moving_a_camera(
    monkeypatch, tmp_path: Path
) -> None:
    transport = RecordingMqttTransport()
    monkeypatch.setattr(bridge_module, "_build_transport", lambda _config: transport)
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(json.dumps({"rules": [HELD_CALL_RULE]}), encoding="utf-8")
    database_path = tmp_path / "test.db"
    environment = {
        "PROCESS_ROLE": "combined",
        "INGEST_BACKEND": "python",
        "INGEST_SIDECAR_ENABLED": "false",
        "DB_PATH": str(database_path),
        "SNIPPET_DIR": str(tmp_path / "snippets"),
        "LARGE_ARTIFACT_DIR": str(tmp_path / "artifacts"),
        "CONFIG_PATH": str(tmp_path / "config.yml"),
        "RULES_CONFIG_PATH": str(rules_path),
        "ENTITY_NOTIFICATION_GRACE_SECONDS": str(LONG_GRACE_SECONDS),
        "EFFECTORS_ENABLED": "true",
        "STT_ENABLED": "false",
        "OMNI_SCAN_ENABLED": "false",
        "HASS_ENABLED": "true",
        "HASS_MQTT_HOST": "broker.test",
        "HASS_DISCOVERY_LEDGER_PATH": str(tmp_path / "ledger.json"),
    }
    for name, value in environment.items():
        monkeypatch.setenv(f"MINIMAPPR_{name}", value)

    with TestClient(app) as client:
        scene = EntityAlertScene(fusion=app.state.fusion_node, storage=app.state.storage)
        client.portal.call(partial(scene.hear, 0, confidence=0.9))
        rule_topic = app.state.hass_bridge.mapper.topics.rule_topic("coyote_heard")
        alert_event_topic = app.state.hass_bridge.mapper.topics.alert_event
        assert rule_topic not in transport.topics(), "the call must still be held"

    assert transport.payload_for(rule_topic) == "ON"
    assert alert_event_topic in transport.topics()
    with sqlite3.connect(database_path) as database:
        camera_payloads = [
            json.loads(payload)
            for (payload,) in database.execute("SELECT payload_json FROM alerts WHERE destination = 'effector'")
        ]
    assert [payload["failure_class"] for payload in camera_payloads] == ["camera_shut_down"]


class _BrokerThatHangsOnce(RecordingMqttTransport):
    """The first publish to ``hanging_topic`` never returns."""

    def __init__(self, hanging_topic: str) -> None:
        super().__init__()
        self.hanging_topic = hanging_topic
        self.is_hanging = asyncio.Event()

    async def publish(self, message: MqttPublish) -> None:
        if message.topic == self.hanging_topic and not self.is_hanging.is_set():
            self.is_hanging.set()
            await asyncio.Event().wait()
        await super().publish(message)


@pytest.mark.asyncio
async def test_a_batch_being_sent_when_the_bridge_stops_is_not_lost(tmp_path: Path, monkeypatch) -> None:
    transport = _BrokerThatHangsOnce("minimappr/second")
    bridge, _ = build_test_bridge(tmp_path, monkeypatch, transport=transport)
    for topic in ("minimappr/first", "minimappr/second", "minimappr/third"):
        bridge.enqueue_rule_action(MqttPublish(topic=topic, payload="ON", retain=False, coalescable=False))
    await bridge.start()
    await asyncio.wait_for(transport.is_hanging.wait(), 5.0)

    await bridge.stop(flush_timeout_seconds=5.0)

    sent = [topic for topic in transport.topics() if topic in {"minimappr/first", "minimappr/second", "minimappr/third"}]
    assert sent == ["minimappr/first", "minimappr/second", "minimappr/third"]
