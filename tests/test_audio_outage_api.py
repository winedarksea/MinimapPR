from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from minimappr.core.host_clock import host_uptime_seconds
from minimappr.main import app
from tests.test_http_api import _binary_frame, _binary_ingest_payload, _configure_env
from tests.test_ingest_bit_report_lock_isolation import _json_frame, _write_lock_held


def _post(client: TestClient, *, index: int, start_time_ns: int):
    samples = 1600
    frame = _binary_frame(
        np.zeros((1, samples), dtype=np.float32),
        start_time_ns=start_time_ns,
        sequence=index,
        start_sample_index=index * samples,
        queue_overflows=index,
    )
    response = client.post(
        "/api/v1/ingest/binary",
        content=_binary_ingest_payload([frame]),
        headers={"content-type": "application/octet-stream"},
    )
    assert response.status_code == 200, response.text


def test_the_running_server_records_an_outage_without_delaying_audio(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_OUTAGE_LATE_AUDIO_WINDOW_SECONDS", "1")
    base_ns = time.time_ns()
    with TestClient(app) as client:
        assert client.get("/api/v1/audio-outages").json()["outages"] == []
        _post(client, index=0, start_time_ns=base_ns)
        with _write_lock_held(client):
            for index in (41, 42, 42):  # 4 s missing on the node's own clock and count; one resent.
                started = time.monotonic()
                _post(client, index=index, start_time_ns=base_ns + index * 100_000_000)
                assert time.monotonic() - started < 2.0
            time.sleep(2.5)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            body = client.get("/api/v1/audio-outages", params={"node_id": "binary-node-1"}).json()
            if any(not outage["ongoing"] for outage in body["outages"]):
                break
            time.sleep(0.2)
    (outage,) = [outage for outage in body["outages"] if not outage["ongoing"]]
    assert outage["lost_seconds"] == pytest.approx(4.0)
    assert outage["lost_frames"] == 40
    assert outage["failure_counter_changes"]["runner_queue_overflows"] == 41
    assert outage["server_longest_stall_seconds"] is not None
    assert body["daily"][0]["outage_count"] == 1
    with TestClient(app) as client:
        # On record as ongoing until the node is heard again.
        (stopped,) = [row for row in client.get("/api/v1/audio-outages").json()["outages"] if row["ongoing"]]
        assert stopped["silent_seconds"] > 0.0 and stopped["lost_seconds"] is None
        assert client.get("/api/v1/audio-outages", params={"node_id": "nobody"}).json()["outages"] == []


def test_only_the_nodes_own_microphone_audio_is_followed(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    node = {
        "id": "json-node",
        "node_type": "point",
        "position_m": [0.0, 0.0, 0.0],
        "sensor_offsets_m": [[0.0, 0.0, 0.0]],
        "capabilities": ["audio"],
    }
    followed: list[int] = []
    with TestClient(app) as client:
        recorder = app.state.fusion_node._audio_outage_recorder
        monkeypatch.setattr(recorder, "observe", lambda frame: followed.append(frame.sequence))
        for sequence, source_type in enumerate(["raw_sensor", "peer_track", "local_track", "raw_sensor"]):
            frame = {**_json_frame(sequence), "source_type": source_type}
            response = client.post("/api/v1/ingest/frame", json={"node": node, "frame": frame})
            assert response.status_code == 200, response.text
    assert followed == [0, 3]


def test_stalls_and_outages_are_timed_by_the_same_clock(monkeypatch, tmp_path: Path) -> None:
    # Else no stall is found for an outage: the clocks differ by the time the host was suspended.
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    with TestClient(app):
        recorder = app.state.fusion_node._audio_outage_recorder
        assert recorder._monotonic_seconds is host_uptime_seconds
        assert app.state.event_loop_stall_monitor._monotonic_seconds is host_uptime_seconds
