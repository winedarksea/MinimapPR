from __future__ import annotations

import asyncio
import functools
import json
import io
import sqlite3
import struct
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.helpers import synthesize_delayed_array_channels
from tests.hybrid_settings import hybrid_production_settings
from minimappr.api.stream_consumer import SidecarNodeSnapshot
from minimappr.config import Settings
from minimappr.main import app
from minimappr.models import DetectionEvent, GeoPoint, NodeSpec, NodeType, TrackState
from minimappr.storage.db import Storage
from minimappr.core.live_ingest_state import frame_identity_key
from minimappr.utils.audio import encode_pcm16le_b64


def _binary_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    assert len(encoded) <= 255
    return struct.pack("<B", len(encoded)) + encoded


def _binary_node(*, node_id: str = "binary-node-1", sensor_count: int = 1) -> bytes:
    payload = bytearray()
    payload += _binary_string(node_id)
    payload += struct.pack("<B", 0)
    payload += struct.pack("<B", 1)  # has_geo_position
    payload += struct.pack("<fff", 44.987, -93.258, 0.0)  # fallback geo
    payload += struct.pack("<B", sensor_count)
    for _ in range(sensor_count):
        payload += struct.pack("<fff", 0.0, 0.0, 0.0)
    capabilities = ["audio", "gps_optional"]
    payload += struct.pack("<B", len(capabilities))
    for capability in capabilities:
        payload += _binary_string(capability)
    payload += _binary_string("test-hardware")
    payload += _binary_string("test-firmware")
    payload += _binary_string("gps_locked")
    payload += _binary_string("test")
    payload += struct.pack("<I", 3)
    return bytes(payload)


def _binary_frame(
    samples: np.ndarray,
    *,
    start_time_ns: int,
    sequence: int,
    start_sample_index: int,
    sample_rate_hz: int = 16000,
    queue_overflows: int = 0,
) -> bytes:
    channels, samples_per_channel = samples.shape
    end_sample_index = start_sample_index + samples_per_channel
    end_time_ns = start_time_ns + int(round(samples_per_channel / sample_rate_hz * 1_000_000_000))
    pcm = np.clip(samples.T, -1.0, 0.9999695)
    pcm16 = (pcm * 32768.0).astype("<i2").tobytes()
    payload = bytearray()
    payload += struct.pack(
        "<QQQQIBQQQB",
        start_time_ns,
        end_time_ns,
        start_sample_index,
        end_sample_index,
        sample_rate_hz,
        channels,
        sequence,
        start_time_ns,
        start_time_ns + 1_000_000,
        0,
    )
    payload += struct.pack("<B", 1)
    payload += struct.pack("<B", 1)
    payload += struct.pack("<I", 123)
    payload += struct.pack("<I", 2)
    payload += struct.pack("<q", -17)
    payload += struct.pack("<d", 0.25)
    payload += struct.pack("<Q", sequence)
    payload += struct.pack("<Q", 0)
    payload += struct.pack("<Q", 0)
    payload += struct.pack("<Q", 0)
    payload += struct.pack("<I", 1)
    payload += struct.pack("<Q", queue_overflows)
    payload += struct.pack("<i", 200)
    payload += struct.pack("<Q", 2500)
    payload += struct.pack("<B", 6)
    payload += struct.pack("<i", -4)
    payload += struct.pack("<I", 2)
    payload += struct.pack("<Q", 11)
    payload += struct.pack("<Q", 7)
    payload += struct.pack("<Q", 3)
    payload += struct.pack("<Q", 5)
    payload += struct.pack("<B", 0)
    payload += struct.pack("<I", samples_per_channel)
    payload += pcm16
    return bytes(payload)


def _binary_ingest_payload(frames: list[bytes], *, sort_by_toa: bool = False) -> bytes:
    payload = bytearray()
    payload += b"MMB2"
    payload += struct.pack("<BBH", 2, 1 if sort_by_toa else 0, len(frames))
    payload += _binary_node()
    for frame in frames:
        payload += frame
    return bytes(payload)


def _configure_env(
    monkeypatch,
    tmp_path: Path,
    *,
    snippet_retention_seconds: int,
) -> Path:
    db_path = tmp_path / "http_api.db"
    snippet_dir = tmp_path / "snippets"
    artifact_dir = tmp_path / "artifacts"
    spool_dir = tmp_path / "spool"
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(db_path))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(snippet_dir))
    monkeypatch.setenv("MINIMAPPR_TRAINING_DATASET_DIR", str(tmp_path / "training"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(artifact_dir))
    monkeypatch.setenv("MINIMAPPR_INGEST_SPOOL_DIR", str(spool_dir))
    monkeypatch.setenv("MINIMAPPR_INGEST_STORAGE_MODE", "spool")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "true")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_SPOOL_POLL_INTERVAL_SECONDS", "3600")
    monkeypatch.setenv("MINIMAPPR_TRIGGER_RMS", "0.000001")
    monkeypatch.setenv("MINIMAPPR_TRIGGER_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("MINIMAPPR_LOCALIZATION_WINDOW_SECONDS", "0.02")
    monkeypatch.setenv("MINIMAPPR_FUSION_WORKER_COUNT", "1")
    monkeypatch.setenv("MINIMAPPR_SNIPPET_RETENTION_SECONDS", str(snippet_retention_seconds))
    monkeypatch.setenv("MINIMAPPR_REPORTING_WINDOW_SECONDS", "1.0")
    # Triggered classification is beamformed-only (post detection/omni dedupe):
    # noise renders classify as low-confidence "unknown", so don't let the
    # listing endpoints' confidence floor hide the pipeline's output.
    monkeypatch.setenv("MINIMAPPR_DETECTION_MIN_CONFIDENCE", "0")
    return db_path


HTTP_TETRA_SENSOR_OFFSETS_M = ((0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, 0.05, 0.0), (0.0, 0.0, 0.05))
# ~1 m away, so the farthest mic's delay (~3 ms) leaves most of the 64 ms frame.
HTTP_TETRA_SOURCE_POSITION_M = (0.6, 0.7, 0.3)


def _ingest_single_frame(
    client: TestClient,
    *,
    start_time_ns: int,
    metadata: dict | None = None,
    environment: dict | None = None,
    frame_updates: dict | None = None,
    capabilities: list[str] | None = None,
) -> dict:
    # A 4-sensor tetra array with a coherent signal: triggered classification is
    # beamformed-only, so a single-sensor point node would never yield detections.
    # The channels carry a real source's propagation delays: identical channels
    # (every lag 0) have no direction on a non-coplanar array, and the solver
    # now reports that as degenerate instead of fitting round-off.
    # sigma 0.15 keeps the pcm16 frame unclipped: at 0.5 a third of the samples
    # hit full scale and the participation gate rightly drops clipping channels.
    base = np.random.default_rng(1234).normal(0.0, 0.15, size=1024).astype(np.float32)
    samples = synthesize_delayed_array_channels(
        base, 16_000, source_position_m=HTTP_TETRA_SOURCE_POSITION_M, sensor_offsets_m=HTTP_TETRA_SENSOR_OFFSETS_M
    )
    payload = {
        "node": {
            "id": "http-node-1",
            "node_type": "sirith_tetra",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [list(offset_m) for offset_m in HTTP_TETRA_SENSOR_OFFSETS_M],
            "capabilities": capabilities or ["audio"],
            "metadata": metadata or {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": start_time_ns,
            "sample_rate_hz": 16000,
            "channels": 4,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(samples),
            "sequence": 1,
            "source_type": "raw_sensor",
        },
    }
    if frame_updates:
        payload["frame"].update(frame_updates)
    if environment is not None:
        payload["environment"] = environment
    response = client.post("/api/v1/ingest/frame", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] is True
    return body


def _wait_for_detections(client: TestClient, *, timeout_s: float = 5.0) -> list[dict]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        response = client.get("/api/v1/detections", params={"limit": 10})
        assert response.status_code == 200
        detections = response.json()
        if detections:
            return detections
        time.sleep(0.05)
    return []


def _wait_for_tracks(client: TestClient, *, timeout_s: float = 5.0) -> list[dict]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        response = client.get("/api/v1/tracks", params={"limit": 10})
        assert response.status_code == 200
        tracks = response.json()
        if tracks:
            return tracks
        time.sleep(0.05)
    return []


def test_http_ingest_and_cop_status(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections

        nodes_response = client.get("/api/v1/nodes", params={"limit": 1})
        assert nodes_response.status_code == 200
        nodes = nodes_response.json()
        assert len(nodes) <= 1

        cop_response = client.get("/api/v1/cop/status")
        assert cop_response.status_code == 200
        cop = cop_response.json()
        assert cop["active_nodes"] >= 1
        assert cop["active_tracks"] >= 0

        fusion_response = client.get("/api/v1/fusion/status")
        assert fusion_response.status_code == 200
        fusion = fusion_response.json()
        assert fusion["started"] is True
        assert "metrics" in fusion
        assert "realtime" in fusion
        assert isinstance(fusion["metrics"].get("last_localization_algorithm"), str)

        diagnostics_response = client.get("/api/v1/system/diagnostics")
        assert diagnostics_response.status_code == 200
        diagnostics = diagnostics_response.json()
        assert "pipeline" in diagnostics
        assert "realtime" in diagnostics["pipeline"]
        assert "metrics" in diagnostics["pipeline"]
        assert diagnostics["ingest"]["concurrency_limit"]["max_concurrent"] == 64
        assert diagnostics["ingest"]["concurrency_limit"]["active"] == 0
        assert diagnostics["ingest"]["concurrency_limit"]["total_admissions"] >= 1
        assert diagnostics["ingest"]["concurrency_limit"]["total_shed"] == 0
        # 5B funnel: one view, Python direct ingest counts the trigger stage.
        funnel = diagnostics["detection_funnel"]
        assert funnel["active_pipeline"] == "python"
        assert funnel["trigger"]["counted_by"] == "python_ingest"
        assert isinstance(funnel["trigger"]["triggers_opened_by_kind"], dict)
        assert funnel["localization"]["solves_attempted"] is None


def test_cop_detections_and_tracks_include_contributor_summaries(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())

        detections = _wait_for_detections(client)
        assert detections
        detection = detections[0]
        assert isinstance(detection.get("contributors"), list)
        assert detection["contributors"]
        assert detection["contributors"][0]["node_id"] == "http-node-1"
        assert "source" in detection["contributors"][0]["roles"]

        track = TrackState(
            id="trk-http-contrib-1",
            first_seen_ns=int(detection["timestamp_ns"]),
            last_seen_ns=int(detection["timestamp_ns"]),
            position_m=tuple(float(value) for value in detection["position_m"]),
            position_geo=detection.get("position_geo"),
            label=detection["label"],
            label_category=detection.get("label_category") or "unknown",
            confidence=float(detection["confidence"]),
            update_count=1,
            status="confirmed",
        )
        client.portal.call(client.app.state.storage.upsert_track, track)
        client.portal.call(
            functools.partial(
                client.app.state.storage.insert_track_update,
                track=track,
                timestamp_ns=int(detection["timestamp_ns"]),
                event_id=detection["event_id"],
                update_type="detection",
                detection_id=detection["id"],
                observation_ids=list(detection.get("source_observation_ids") or []),
                metadata={"reference_sensor": detection["reference_sensor"]},
            )
        )

        tracks = _wait_for_tracks(client)
        assert tracks
        track_payload = next(item for item in tracks if item["id"] == "trk-http-contrib-1")
        assert isinstance(track_payload.get("contributors"), list)
        assert track_payload["contributors"]
        assert track_payload["contributor_count"] == len(track_payload["contributors"])
        assert track_payload["contributors"][0]["node_id"] == "http-node-1"


def test_node_omni_detection_summary_groups_only_omni_detections(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    now_ns = time.time_ns()

    def detection(
        detection_id: str,
        *,
        node_id: str,
        timestamp_ns: int,
        modality: str,
        label: str,
        category: str = "bird",
        confidence: float = 0.9,
    ) -> DetectionEvent:
        return DetectionEvent(
            id=detection_id,
            event_id=detection_id,
            source_node_id=node_id,
            timestamp_ns=timestamp_ns,
            reporting_modality=modality,
            position_m=(0.0, 0.0, 0.0),
            position_geo=GeoPoint(lat=44.987, lon=-93.258, alt_m=0.0),
            confidence=0.2 if modality == "omni" else 0.8,
            gdop=float("inf") if modality == "omni" else 1.0,
            label=label,
            label_category=category,
            label_confidence=confidence,
            reference_sensor=f"{node_id}:mic0",
            source_sensors=[f"{node_id}:mic0"],
        )

    with TestClient(app) as client:
        storage = client.app.state.storage

        async def insert_fixture_data() -> None:
            await storage.upsert_node(
                NodeSpec(
                    id="omni-node-1",
                    node_type=NodeType.POINT,
                    position_m=(0.0, 0.0, 0.0),
                    position_geo=GeoPoint(lat=44.987, lon=-93.258, alt_m=0.0),
                ),
                last_seen_ns=now_ns,
                position_geo=GeoPoint(lat=44.987, lon=-93.258, alt_m=0.0),
            )
            for item in (
                detection(
                    "det-omni-active",
                    node_id="omni-node-1",
                    timestamp_ns=now_ns - 10_000_000_000,
                    modality="omni",
                    label="sparrow",
                ),
                detection(
                    "det-omni-recent",
                    node_id="omni-node-1",
                    timestamp_ns=now_ns - 120_000_000_000,
                    modality="omni",
                    label="sparrow",
                ),
                detection(
                    "det-localized-ignored",
                    node_id="omni-node-1",
                    timestamp_ns=now_ns - 5_000_000_000,
                    modality="localized",
                    label="drone",
                    category="security",
                ),
            ):
                await storage.insert_detection(
                    detection=item,
                    snippet_path=None,
                    snippet_expires_ns=None,
                    retention_tier="short",
                )

        client.portal.call(insert_fixture_data)

        response = client.get(
            "/api/v1/nodes/omni-detection-summary",
            params={"active_seconds": 60, "recent_seconds": 600, "limit_per_node": 3},
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body) == 1
        summary = body[0]
        assert summary["node_id"] == "omni-node-1"
        assert summary["active_count"] == 1
        assert summary["recent_count"] == 2
        assert summary["last_detection_ns"] == now_ns - 10_000_000_000
        assert summary["top_labels"] == [{"label": "sparrow", "count": 2}]
        assert "det-localized-ignored" not in summary["sample_detection_ids"]


def test_detection_review_patch_persists_and_round_trips(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        response = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "confirmed",
                "review_label": "song_sparrow",
                "review_label_category": "bird",
                "review_notes": "confirmed by operator",
                "promote_to_training": True,
            },
        )
        assert response.status_code == 200
        reviewed = response.json()
        assert reviewed["review_state"] == "confirmed"
        assert reviewed["review_label"] == "song_sparrow"
        assert reviewed["review_label_category"] == "bird"
        assert reviewed["review_notes"] == "confirmed by operator"
        assert reviewed["promote_to_training"] is True
        assert reviewed["review_label_id"].startswith("lbl-")
        assert isinstance(reviewed["review_updated_ns"], int)

        fetched = client.get(f"/api/v1/detections/{detection_id}")
        assert fetched.status_code == 200
        fetched_body = fetched.json()
        assert fetched_body["review_state"] == "confirmed"
        assert fetched_body["review_label"] == "song_sparrow"
        assert fetched_body["promote_to_training"] is True

        listing = client.get("/api/v1/detections", params={"limit": 10})
        assert listing.status_code == 200
        listed = next(item for item in listing.json() if item["id"] == detection_id)
        assert listed["review_state"] == "confirmed"
        assert listed["review_label"] == "song_sparrow"

        stored = client.portal.call(client.app.state.storage.get_detection, detection_id)
        assert stored is not None
        assert stored["review_state"] == "confirmed"
        assert stored["review_label"] == "song_sparrow"
        assert stored["promote_to_training"] is True


def test_confirmed_review_materializes_negative_training_example_and_unconfirmed_removes_it(
    monkeypatch, tmp_path: Path
) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detection_id = _wait_for_detections(client)[0]["id"]

        promoted = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "confirmed",
                "review_label": "ambient",
                "review_label_category": "background",
                "promote_to_training": True,
                "training_example_kind": "negative",
            },
        )
        assert promoted.status_code == 200
        assert promoted.json()["training_example_kind"] == "negative"

        training_dir = tmp_path / "training"
        audio_file = training_dir / f"{detection_id}.wav"
        manifest_file = training_dir / f"{detection_id}.json"
        assert audio_file.read_bytes().startswith(b"RIFF")
        manifest = json.loads(manifest_file.read_text())
        assert manifest["training"] == {
            "example_kind": "negative",
            "label": "ambient",
            "label_category": "background",
            "promoted_at_ns": manifest["training"]["promoted_at_ns"],
        }
        stored_example = client.portal.call(client.app.state.storage.get_training_example, detection_id)
        assert stored_example is not None
        assert stored_example["example_kind"] == "negative"

        updated = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_label": "empty",
                "review_label_category": "background",
                "training_example_kind": "positive",
            },
        )
        assert updated.status_code == 200
        assert updated.json()["promote_to_training"] is True
        assert json.loads(manifest_file.read_text())["training"]["label"] == "empty"
        updated_example = client.portal.call(client.app.state.storage.get_training_example, detection_id)
        assert updated_example is not None
        assert updated_example["example_kind"] == "positive"

        unconfirmed = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "unreviewed",
                "review_label": "ambient",
                "review_label_category": "background",
                "promote_to_training": False,
            },
        )
        assert unconfirmed.status_code == 200
        assert unconfirmed.json()["review_label"] == "ambient"
        assert unconfirmed.json()["promote_to_training"] is False
        assert not audio_file.exists()
        assert not manifest_file.exists()
        assert client.portal.call(client.app.state.storage.get_training_example, detection_id) is None


def test_rejected_review_keeps_a_negative_mark_and_no_training_clip(monkeypatch, tmp_path: Path) -> None:
    """The review form sends the kind without a promotion and tells the reader exactly this."""
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detection_id = _wait_for_detections(client)[0]["id"]
        review_url = f"/api/v1/detections/{detection_id}/review"
        promoted = client.patch(review_url, json={"review_state": "confirmed", "promote_to_training": True})
        assert promoted.status_code == 200
        assert (tmp_path / "training" / f"{detection_id}.wav").exists()

        rejected = client.patch(
            review_url,
            json={
                "review_state": "rejected",
                "review_label": None,
                "review_label_category": None,
                "review_notes": "wind",
                "training_example_kind": "negative",
            },
        )
        assert rejected.status_code == 200
        stored = client.get(f"/api/v1/detections/{detection_id}").json()
        assert stored["review_state"] == "rejected"
        assert stored["training_example_kind"] == "negative"
        assert stored["promote_to_training"] is False
        assert not (tmp_path / "training" / f"{detection_id}.wav").exists()
        assert client.portal.call(client.app.state.storage.get_training_example, detection_id) is None


def test_training_promotion_rejects_missing_audio_without_changing_review(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detection_id = _wait_for_detections(client)[0]["id"]
        detection = client.get(f"/api/v1/detections/{detection_id}").json()
        Path(detection["snippet_path"]).unlink()

        response = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={"review_state": "confirmed", "promote_to_training": True},
        )
        assert response.status_code == 409
        assert "audio is unavailable" in response.json()["detail"]
        unchanged = client.get(f"/api/v1/detections/{detection_id}").json()
        assert unchanged["review_state"] == "unreviewed"
        assert unchanged["promote_to_training"] is False


def test_known_labels_include_classifier_and_review_labels(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detection = _wait_for_detections(client)[0]
        response = client.patch(
            f"/api/v1/detections/{detection['id']}/review",
            json={"review_label": "ambient", "review_label_category": "background"},
        )
        assert response.status_code == 200

        labels_response = client.get("/api/v1/labels")
        assert labels_response.status_code == 200
        labels = {row["name"]: row for row in labels_response.json()["labels"]}
        assert detection["label"] in labels
        assert labels["ambient"]["category"] == "background"


def test_detection_review_requires_confirmed_state_for_training_promotion(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        response = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "rejected",
                "promote_to_training": True,
            },
        )
        assert response.status_code == 400
        assert response.json()["detail"] == "Training promotion requires confirmed review state"


def test_detection_review_can_transition_from_confirmed_to_rejected_without_resending_label(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        confirmed = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "confirmed",
                "review_label": "song_sparrow",
                "review_label_category": "bird",
                "promote_to_training": True,
            },
        )
        assert confirmed.status_code == 200

        rejected = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={"review_state": "rejected"},
        )
        assert rejected.status_code == 200
        rejected_body = rejected.json()
        assert rejected_body["review_state"] == "rejected"
        assert rejected_body["review_label"] is None
        assert rejected_body["review_label_category"] is None
        assert rejected_body["review_label_id"] is None
        assert rejected_body["promote_to_training"] is False


def test_detections_endpoint_can_filter_by_review_state(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        review_response = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={"review_state": "confirmed", "review_notes": "ready for export"},
        )
        assert review_response.status_code == 200

        client.app.state.settings.detection_min_confidence = 0.999999

        confirmed = client.get("/api/v1/detections", params={"limit": 10, "review_state": "confirmed"})
        assert confirmed.status_code == 200
        confirmed_items = confirmed.json()
        assert len(confirmed_items) == 1
        assert confirmed_items[0]["id"] == detection_id

        rejected = client.get("/api/v1/detections", params={"limit": 10, "review_state": "rejected"})
        assert rejected.status_code == 200
        assert rejected.json() == []


def test_detection_review_label_change_without_category_does_not_reuse_stale_category(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection = detections[0]
        detection_id = detection["id"]
        original_label_category = detection["label_category"]
        assert original_label_category != "bird"

        initial_review = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "confirmed",
                "review_label": "song_sparrow",
                "review_label_category": "bird",
            },
        )
        assert initial_review.status_code == 200

        updated_review = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={"review_label": "car_alarm"},
        )
        assert updated_review.status_code == 200
        updated_body = updated_review.json()
        assert updated_body["review_label"] == "car_alarm"
        assert updated_body["review_label_category"] == original_label_category

        export_response = client.get("/api/v1/exports/ebird", params={"format": "json", "limit": 10})
        assert export_response.status_code == 200
        assert export_response.json()["detection_count"] == 0


def test_ebird_export_packages_confirmed_reviewed_bird_detections(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        from urllib.parse import urlsplit

        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        review_response = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "confirmed",
                "review_label": "song_sparrow",
                "review_label_category": "bird",
                "review_notes": "clean call",
            },
        )
        assert review_response.status_code == 200

        client.app.state.settings.detection_min_confidence = 0.999999

        export_response = client.get("/api/v1/exports/ebird", params={"format": "json", "limit": 10})
        assert export_response.status_code == 200
        export_body = export_response.json()
        assert export_body["export_type"] == "ebird_review_package"
        assert export_body["detection_count"] == 1
        item = export_body["detections"][0]
        assert item["detection_id"] == detection_id
        assert item["effective_label"] == "song_sparrow"
        assert item["effective_label_category"] == "bird"
        assert item["review_state"] == "confirmed"
        assert item["has_audio"] is True
        assert item["audio_url"].endswith(f"/api/v1/detections/{detection_id}/audio?download=true")

        parsed_audio_url = urlsplit(item["audio_url"])
        audio_download = client.get(parsed_audio_url.path, params={"download": True})
        assert audio_download.status_code == 200
        assert audio_download.headers["content-type"].startswith("audio/wav")
        assert audio_download.content.startswith(b"RIFF")

        csv_response = client.get("/api/v1/exports/ebird", params={"format": "csv", "limit": 10})
        assert csv_response.status_code == 200
        assert csv_response.headers["content-type"].startswith("text/csv")
        assert "song_sparrow" in csv_response.text
        assert detection_id in csv_response.text


def test_ebird_export_omits_audio_link_when_snippet_file_is_missing(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        review_response = client.patch(
            f"/api/v1/detections/{detection_id}/review",
            json={
                "review_state": "confirmed",
                "review_label": "song_sparrow",
                "review_label_category": "bird",
            },
        )
        assert review_response.status_code == 200

        detection_response = client.get(f"/api/v1/detections/{detection_id}")
        assert detection_response.status_code == 200
        snippet_path = Path(detection_response.json()["snippet_path"])
        snippet_path.unlink()

        export_response = client.get("/api/v1/exports/ebird", params={"format": "json", "limit": 10})
        assert export_response.status_code == 200
        export_body = export_response.json()
        assert export_body["detection_count"] == 1
        item = export_body["detections"][0]
        assert item["detection_id"] == detection_id
        assert item["has_audio"] is False
        assert item["audio_url"] is None

        missing_audio = client.get(f"/api/v1/detections/{detection_id}/audio", params={"download": True})
        assert missing_audio.status_code == 404


def test_cluster_api_rejects_overlapping_memberships(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        first = client.post(
            "/api/v1/clusters",
            json={
                "id": "alpha",
                "member_node_ids": ["n0", "n1"],
                "declared_sync_grade": "gps_pps",
            },
        )
        assert first.status_code == 201

        second = client.post(
            "/api/v1/clusters",
            json={
                "id": "beta",
                "member_node_ids": ["n1", "n2"],
                "declared_sync_grade": "ntp",
            },
        )
        assert second.status_code == 400
        assert "overlaps existing cluster membership" in second.json()["detail"]


def test_binary_ingest_accepts_raw_pcm_batch(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    samples = np.random.default_rng(42).normal(0.0, 0.35, size=(1, 512)).astype(np.float32)
    start_time_ns = time.time_ns()
    payload = _binary_ingest_payload(
        [
            _binary_frame(
                samples,
                start_time_ns=start_time_ns,
                sequence=10,
                start_sample_index=0,
            )
        ]
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest/binary",
            content=payload,
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["accepted"] is True
        assert body["total_frames"] == 1
        assert body["accepted_frames"] == 1
        assert body["rejected_frames"] == 0

        nodes_response = client.get("/api/v1/nodes", params={"limit": 10})
        assert nodes_response.status_code == 200
        nodes = nodes_response.json()
        node = next(row for row in nodes if row["id"] == "binary-node-1")
        assert node["metadata"]["firmware"] == "test-firmware"


def test_binary_ingest_rejects_invalid_magic(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest/binary",
            content=b"BAD!",
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 400
        assert "magic" in response.json()["detail"]


def test_direct_binary_ingest_falls_back_when_sidecar_unavailable(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    samples = np.random.default_rng(24).normal(0.0, 0.2, size=(1, 256)).astype(np.float32)
    payload = _binary_ingest_payload(
        [
            _binary_frame(
                samples,
                start_time_ns=time.time_ns(),
                sequence=12,
                start_sample_index=0,
            )
        ]
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest/binary",
            content=payload,
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["accepted"] is True
        assert body["accepted_frames"] == 1


def _install_running_fake_sidecar_with_direct_ingest_disabled(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "1")

    class _FakeSidecarProcess:
        def __init__(self) -> None:
            self.pid = 2469
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    fake_process = _FakeSidecarProcess()

    async def fake_start_ingest_sidecar(settings):
        return fake_process

    async def fake_supervise_ingest_sidecar(settings, initial_process, state):
        return None

    monkeypatch.setattr("minimappr.main._start_ingest_sidecar", fake_start_ingest_sidecar)
    monkeypatch.setattr("minimappr.main._supervise_ingest_sidecar", fake_supervise_ingest_sidecar)


def test_direct_binary_ingest_is_blocked_when_sidecar_running(monkeypatch, tmp_path: Path) -> None:
    _install_running_fake_sidecar_with_direct_ingest_disabled(monkeypatch, tmp_path)

    samples = np.random.default_rng(25).normal(0.0, 0.2, size=(1, 256)).astype(np.float32)
    payload = _binary_ingest_payload(
        [
            _binary_frame(
                samples,
                start_time_ns=time.time_ns(),
                sequence=13,
                start_sample_index=0,
            )
        ]
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest/binary",
            content=payload,
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 410
        assert "sidecar" in response.json()["detail"]


def test_direct_json_frame_ingest_is_blocked_when_sidecar_running(monkeypatch, tmp_path: Path) -> None:
    """``/ingest/frame`` used to skip the gate its sibling ingest routes apply."""
    _install_running_fake_sidecar_with_direct_ingest_disabled(monkeypatch, tmp_path)
    samples = np.random.default_rng(26).normal(0.0, 0.2, size=(1, 256)).astype(np.float32)
    payload = {
        "node": {
            "id": "http-node-blocked",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0]],
            "capabilities": ["audio"],
        },
        "frame": {
            "start_time_ns": time.time_ns(),
            "sample_rate_hz": 16000,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(samples),
            "sequence": 1,
            "source_type": "raw_sensor",
        },
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/frame", json=payload)
        assert response.status_code == 410
        assert "sidecar" in response.json()["detail"]


def test_system_diagnostics_includes_sidecar_health(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "api")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "1")

    class _FakeSidecarProcess:
        def __init__(self) -> None:
            self.pid = 2468
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    fake_process = _FakeSidecarProcess()

    async def fake_start_ingest_sidecar(settings):
        return fake_process

    async def fake_supervise_ingest_sidecar(settings, initial_process, state):
        return None

    monkeypatch.setattr("minimappr.main._start_ingest_sidecar", fake_start_ingest_sidecar)
    monkeypatch.setattr("minimappr.main._supervise_ingest_sidecar", fake_supervise_ingest_sidecar)
    monkeypatch.setattr(
        "minimappr.main._fetch_ingest_sidecar_health",
        lambda *args, **kwargs: {"status": "ok", "backend": {"storage_mode": "journal", "entry_count": 3}},
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/system/diagnostics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["sidecar"]["status"] == "running"
    assert payload["sidecar"]["pid"] == 2468
    assert payload["sidecar"]["health"] == {
        "status": "ok",
        "backend": {"storage_mode": "journal", "entry_count": 3},
    }


def test_system_diagnostics_reports_event_loop_stalls_and_housekeeping(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    with TestClient(app) as client:
        for _ in range(100):
            payload = client.get("/api/v1/system/diagnostics").json()
            if payload["housekeeping"]["last_cycle_seconds"] is not None:
                break
            time.sleep(0.05)
    assert payload["housekeeping"]["last_cycle_seconds"] > 0.0
    assert payload["housekeeping"]["steps"]["row retention"]["is_failing"] is False
    assert payload["event_loop"]["longest_recent_stall_ms"] >= 0.0


def test_system_diagnostics_serves_sidecar_detection_funnel(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "api")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "1")

    class _FakeSidecarProcess:
        pid = 1357
        returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            return self.returncode or 0

    fake_process = _FakeSidecarProcess()

    async def fake_start_ingest_sidecar(settings):
        return fake_process

    async def fake_supervise_ingest_sidecar(settings, initial_process, state):
        return None

    sidecar_detection_funnel = {
        "triggers_opened_by_kind": {"impulsive": 4},
        "trigger_rejections_by_reason": {"below_rms_gate": 2},
        "localization_solves_attempted": 3,
        "localization_solves_usable": 1,
        "localization_drops_by_reason": {"insufficient_sensors": 2},
    }

    def fake_fetch_json_from_sidecar(base_url, path, *args, **kwargs):
        if path == "/api/v1/dsp/status":
            return {"total_failures": 0, "detection_funnel": sidecar_detection_funnel}
        return {}

    monkeypatch.setattr("minimappr.main._start_ingest_sidecar", fake_start_ingest_sidecar)
    monkeypatch.setattr("minimappr.main._supervise_ingest_sidecar", fake_supervise_ingest_sidecar)
    monkeypatch.setattr("minimappr.main._fetch_ingest_sidecar_health", lambda *args, **kwargs: {"status": "ok"})
    monkeypatch.setattr("minimappr.main._fetch_json_from_sidecar", fake_fetch_json_from_sidecar)

    with TestClient(app) as client:
        response = client.get("/api/v1/system/diagnostics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["sidecar"]["dsp_metrics"]["detection_funnel"] == sidecar_detection_funnel
    funnel = payload["detection_funnel"]
    assert funnel["active_pipeline"] == "rust"
    assert funnel["trigger"]["counted_by"] == "rust_sidecar"
    assert funnel["trigger"]["triggers_opened_by_kind"] == {"impulsive": 4}
    assert funnel["trigger"]["trigger_rejections_by_reason"] == {"below_rms_gate": 2}
    assert funnel["localization"]["solves_attempted"] == 3
    assert funnel["localization"]["solves_usable"] == 1
    assert funnel["localization"]["drops_by_reason"] == {"insufficient_sensors": 2}


def test_system_diagnostics_reports_stream_consumer_state(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "1")

    class _FakeSidecarProcess:
        def __init__(self) -> None:
            self.pid = 3579
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    class _FakeIngestStreamConsumer:
        instances: list["_FakeIngestStreamConsumer"] = []

        def __init__(
            self,
            *,
            config,
            ingest_transport,
            audio_buffer=None,
            coordinate_frame=None,
        ) -> None:
            self._config = config
            self._ingest_transport = ingest_transport
            self._audio_buffer = audio_buffer
            self._coordinate_frame = coordinate_frame
            self._running = False
            self._last_event_id = "27"
            self.start_calls = 0
            self.stop_calls = 0
            self.__class__.instances.append(self)

        def start(self) -> None:
            self.start_calls += 1
            self._running = True

        async def stop(self) -> None:
            self.stop_calls += 1
            self._running = False

        @property
        def is_running(self) -> bool:
            return self._running

    fake_process = _FakeSidecarProcess()

    async def fake_start_ingest_sidecar(settings):
        return fake_process

    async def fake_supervise_ingest_sidecar(settings, initial_process, state):
        return None

    monkeypatch.setattr("minimappr.main._start_ingest_sidecar", fake_start_ingest_sidecar)
    monkeypatch.setattr("minimappr.main._supervise_ingest_sidecar", fake_supervise_ingest_sidecar)
    monkeypatch.setattr("minimappr.main.IngestStreamConsumer", _FakeIngestStreamConsumer)
    monkeypatch.setattr(
        "minimappr.main._fetch_ingest_sidecar_health",
        lambda *args, **kwargs: {"status": "ok", "backend": {"storage_mode": "memory_only_live_path"}},
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/system/diagnostics")

    assert response.status_code == 200
    payload = response.json()
    assert _FakeIngestStreamConsumer.instances
    consumer = _FakeIngestStreamConsumer.instances[0]
    assert consumer.start_calls >= 1
    assert payload["sidecar"]["stream_consumer"] == {
        "configured": True,
        "present": True,
        "running": True,
        "last_event_id": "27",
        "sidecar_base_url": "http://127.0.0.1:8081",
    }


def test_system_diagnostics_uses_configured_ingest_concurrency_limit(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_MAX_CONCURRENT", "7")

    with TestClient(app) as client:
        response = client.get("/api/v1/system/diagnostics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ingest"]["concurrency_limit"]["max_concurrent"] == 7
    assert payload["ingest"]["concurrency_limit"]["active"] == 0
    assert payload["ingest"]["request_timeout_seconds"] > 0


def test_system_diagnostics_reports_rust_capture_unavailable_without_live_buffer(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "api")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_SIDECAR_MEMORY_ONLY_LIVE_PATH", "true")

    with TestClient(app) as client:
        response = client.get("/api/v1/system/diagnostics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ingest"]["capture_available"] is False
    assert "in-memory live buffer" in payload["ingest"]["capture_unavailable_reason"]


@pytest.mark.asyncio
async def test_start_ingest_sidecar_passes_classifier_helper_env(monkeypatch, tmp_path: Path) -> None:
    import minimappr.main as main_module

    binary_path = tmp_path / "fake-sidecar"
    binary_path.write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    class _FakeProcess:
        pid = 4321
        returncode = None

        async def wait(self) -> int:
            return 0

    async def fake_create_subprocess_exec(*argv, env, **kwargs):
        captured["argv"] = argv
        captured["env"] = env
        return _FakeProcess()

    async def fake_wait_for_ingest_sidecar_ready(
        process,
        *,
        port,
        timeout_seconds=5.0,
        poll_interval_seconds=0.1,
        probe_ready=None,
    ):
        del process, port, timeout_seconds, poll_interval_seconds, probe_ready
        return None

    monkeypatch.setattr("minimappr.main.asyncio.create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("minimappr.main._wait_for_ingest_sidecar_ready", fake_wait_for_ingest_sidecar_ready)
    monkeypatch.setattr("minimappr.main._probe_ingest_sidecar_ready", lambda *args, **kwargs: False)
    monkeypatch.delenv("MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON", raising=False)

    settings = hybrid_production_settings(
        ingest_sidecar_binary_path=binary_path,
        ingest_spool_dir=tmp_path / "spool",
        ingest_storage_mode="journal",
        ingest_sidecar_port=8899,
        site_origin_lat=37.0,
        site_origin_lon=-122.0,
        site_origin_alt_m=12.5,
        birdnet_trigger_min_confidence=0.27,
        birdnet_geo_min_confidence=0.08,
        classification_window_seconds=30.0,
        max_sensor_buffer_seconds=32.0,
    )

    process = await main_module._start_ingest_sidecar(settings)

    assert process is not None
    env = captured["env"]
    assert isinstance(env, dict)
    helper_command = json.loads(str(env["MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON"]))
    assert helper_command == [sys.executable, "-m", "minimappr.sidecar_classifier_helper"]
    assert env["MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS"] == "30.0"
    assert env["MINIMAPPR_CLASSIFIER_RENDER_MIN_INTERVAL_SECONDS"] == "28.0"
    assert env["MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS"] == "32.0"
    assert env["MINIMAPPR_DSP_LOCALIZATION_RMS_GATE"] == str(settings.trigger_rms)
    assert env["MINIMAPPR_TRIGGER_COOLDOWN_SECONDS"] == str(settings.trigger_cooldown_seconds)
    # Coverage race fix: same keys/meaning as the Python coverage wait, default on.
    assert env["MINIMAPPR_LOCALIZATION_COVERAGE_WAIT_ALL_STREAMING_NODES_ENABLED"] == "true"
    assert env["MINIMAPPR_LOCALIZATION_COVERAGE_STALL_BUDGET_SECONDS"] == "0.5"
    # 0 = derived from node geometry (core/localization_event_timing.py).
    assert env["MINIMAPPR_LOCALIZATION_COVERAGE_TOTAL_CAP_SECONDS"] == "0.0"
    assert env["MINIMAPPR_SITE_ORIGIN_LAT"] == "37.0"
    assert env["MINIMAPPR_SITE_ORIGIN_LON"] == "-122.0"
    assert env["MINIMAPPR_SITE_ORIGIN_ALT_M"] == "12.5"
    assert env["MINIMAPPR_BIRDNET_TRIGGER_MIN_CONFIDENCE"] == "0.27"
    assert env["MINIMAPPR_BIRDNET_GEO_MIN_CONFIDENCE"] == "0.08"


def test_spa_refresh_fallback_serves_index_for_frontend_routes(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    frontend_dir = tmp_path / "frontend"
    frontend_dir.mkdir(parents=True, exist_ok=True)
    (frontend_dir / "index.html").write_text("<html><body>spa-ok</body></html>", encoding="utf-8")
    monkeypatch.setattr("minimappr.main.frontend_dir", frontend_dir)

    with TestClient(app) as client:
        browser_refresh = client.get("/analysis/labels")
        assert browser_refresh.status_code == 200
        assert "spa-ok" in browser_refresh.text

        api_not_found = client.get("/api/v1/does-not-exist")
        assert api_not_found.status_code == 404
        assert api_not_found.json() == {"detail": "Not Found"}


def test_debug_endpoints_expose_runtime_and_event_provenance(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        ingest = _ingest_single_frame(client, start_time_ns=time.time_ns())
        assert ingest["queued_event_id"] is not None

        detections = _wait_for_detections(client)
        assert detections
        detection = detections[0]
        assert detection["reporting_modality"] in {"localized", "omni"}
        assert detection["report_window_start_ns"] is not None
        assert detection["report_window_end_ns"] is not None

        config_response = client.get("/api/v1/debug/config")
        assert config_response.status_code == 200
        config_body = config_response.json()
        assert config_body["runtime"]["classifier"]["active_classifier_class"] == "HeuristicClassifier"
        assert "python_version" in config_body["runtime"]

        selftest_response = client.get("/api/v1/debug/selftest")
        assert selftest_response.status_code == 200
        selftest_body = selftest_response.json()
        assert selftest_body["summary"]["total"] >= 1
        assert any(check["name"] == "fusion_workers_running" for check in selftest_body["checks"])

        event_response = client.get(f"/api/v1/debug/event/{detection['event_id']}")
        assert event_response.status_code == 200
        event_body = event_response.json()
        assert event_body["event_id"] == detection["event_id"]
        assert event_body["classification"]["label"] == detection["label"]
        assert event_body["reporting"]["modality"] == detection["reporting_modality"]
        assert event_body["reporting"]["report_window_start_ns"] == detection["report_window_start_ns"]
        assert event_body["reporting"]["report_window_end_ns"] == detection["report_window_end_ns"]
        assert event_body["selection"]["selected_sensor_ids"] == detection["source_sensors"]
        assert event_body["provenance"]["source_observation_ids"] == detection["source_observation_ids"]
        assert len(event_body["ingest"]["observations"]) == len(detection["source_observation_ids"])
        tracking_updates = event_body["tracking"]["updates"]
        if tracking_updates:
            assert any(update.get("detection_id") == detection["id"] for update in tracking_updates)


def test_debug_config_reports_routing_config_path(monkeypatch, tmp_path: Path) -> None:
    _configure_env(
        monkeypatch,
        tmp_path,
        snippet_retention_seconds=0,
    )

    with TestClient(app) as client:
        config_response = client.get("/api/v1/debug/config")
        assert config_response.status_code == 200
        config_body = config_response.json()
        assert "routing_config_path" in config_body["runtime"]["classifier"]
        assert "yamnet_input_target_rms" in config_body["thresholds"]
        assert "yamnet_max_input_gain" in config_body["thresholds"]
        for key in (
            "classification_texture_gate_enabled",
            "classification_texture_gate_contrast_db",
            "classification_texture_gate_flatness_min",
            "classification_texture_gate_confidence_factor",
        ):
            assert key in config_body["thresholds"]
        assert "python_version" in config_body["runtime"]


def test_http_ingest_duplicate_frame_is_idempotent(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    start_time_ns = time.time_ns()
    samples = np.random.default_rng(55).normal(0.0, 0.45, size=(1, 1024)).astype(np.float32)
    payload = {
        "node": {
            "id": "http-node-duplicate",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0]],
            "capabilities": ["audio"],
            "metadata": {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": start_time_ns,
            "sample_rate_hz": 16000,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(samples),
            "sequence": 11,
            "source_type": "raw_sensor",
        },
    }

    with TestClient(app) as client:
        first = client.post("/api/v1/ingest/frame", json=payload)
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["duplicate"] is False

        second = client.post("/api/v1/ingest/frame", json=payload)
        assert second.status_code == 200
        second_body = second.json()
        assert second_body["accepted"] is True
        assert second_body["duplicate"] is True
        assert second_body["triggered"] is False


def test_free_running_dedupe_key_does_not_depend_on_receipt_bucket() -> None:
    key_a = frame_identity_key(
        node_id="http-node-free-running",
        boot_session="boot-11",
        frame_sequence=11,
        start_time_ns=1_000_000_000_000_000_000,
        utc_end_ns=None,
        start_sample_index=None,
        end_sample_index=None,
        source_type="raw_sensor",
        time_quality="free_running",
        tor_ns=1_800_000_000_000_000_000,
    )
    key_b = frame_identity_key(
        node_id="http-node-free-running",
        boot_session="boot-11",
        frame_sequence=11,
        start_time_ns=1_000_000_000_000_000_000,
        utc_end_ns=None,
        start_sample_index=None,
        end_sample_index=None,
        source_type="raw_sensor",
        time_quality="free_running",
        tor_ns=1_800_000_011_000_000_000,
    )

    assert key_a == key_b


def test_free_running_dedupe_key_distinguishes_reboots() -> None:
    key_a = frame_identity_key(
        node_id="http-node-free-running",
        boot_session="boot-11",
        frame_sequence=11,
        start_time_ns=1_000_000_000_000_000_000,
        utc_end_ns=1_000_000_000_064_000_000,
        start_sample_index=0,
        end_sample_index=1024,
        source_type="raw_sensor",
        time_quality="free_running",
        tor_ns=1_800_000_000_000_000_000,
    )
    key_b = frame_identity_key(
        node_id="http-node-free-running",
        boot_session="boot-12",
        frame_sequence=11,
        start_time_ns=1_000_000_000_000_000_000,
        utc_end_ns=1_000_000_000_064_000_000,
        start_sample_index=0,
        end_sample_index=1024,
        source_type="raw_sensor",
        time_quality="free_running",
        tor_ns=1_800_000_011_000_000_000,
    )

    assert key_a != key_b


def test_sample_index_dedupe_key_ignores_retry_timestamp_correction() -> None:
    key_a = frame_identity_key(
        node_id="http-node-free-running",
        boot_session="boot-11",
        frame_sequence=11,
        start_time_ns=1_000_000_000_000_000_000,
        utc_end_ns=1_000_000_000_032_000_000,
        start_sample_index=5120,
        end_sample_index=5632,
        source_type="raw_sensor",
        time_quality="ntp_disciplined",
        tor_ns=1_800_000_000_000_000_000,
    )
    key_b = frame_identity_key(
        node_id="http-node-free-running",
        boot_session="boot-11",
        frame_sequence=11,
        start_time_ns=1_000_000_100_000_000_000,
        utc_end_ns=1_000_000_100_032_000_000,
        start_sample_index=5120,
        end_sample_index=5632,
        source_type="raw_sensor",
        time_quality="ntp_disciplined",
        tor_ns=1_800_000_011_000_000_000,
    )

    assert key_a == key_b


def test_http_store_forward_deduplicates_and_preserves_last_seen(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    latest_live_start_ns = time.time_ns()
    older_start_ns = latest_live_start_ns - 4_000_000_000
    oldest_start_ns = latest_live_start_ns - 5_000_000_000
    oldest_toa_ns = oldest_start_ns - 1_000_000
    older_toa_ns = older_start_ns - 1_000_000

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=latest_live_start_ns)

        buffered_payload = {
            "node": {
                "id": "http-node-1",
                "node_type": "point",
                "position_m": [0.0, 0.0, 0.0],
                "sensor_offsets_m": [[0.0, 0.0, 0.0]],
                "capabilities": ["audio"],
                "metadata": {},
                "properties": {},
            },
            "sort_by_toa": True,
            "buffered_frames": [
                {
                    "frame": {
                        "start_time_ns": older_start_ns,
                        "sample_rate_hz": 16000,
                        "channels": 1,
                        "encoding": "pcm16le",
                        "samples_b64": encode_pcm16le_b64(
                            np.random.default_rng(1).normal(0.0, 0.4, size=(1, 1024)).astype(np.float32)
                        ),
                        "sequence": 102,
                        "source_type": "raw_sensor",
                        "toa_ns": older_toa_ns,
                    }
                },
                {
                    "frame": {
                        "start_time_ns": oldest_start_ns,
                        "sample_rate_hz": 16000,
                        "channels": 1,
                        "encoding": "pcm16le",
                        "samples_b64": encode_pcm16le_b64(
                            np.random.default_rng(2).normal(0.0, 0.42, size=(1, 1024)).astype(np.float32)
                        ),
                        "sequence": 101,
                        "source_type": "raw_sensor",
                        "toa_ns": oldest_toa_ns,
                    }
                },
                {
                    "frame": {
                        "start_time_ns": oldest_start_ns,
                        "sample_rate_hz": 16000,
                        "channels": 1,
                        "encoding": "pcm16le",
                        "samples_b64": encode_pcm16le_b64(
                            np.random.default_rng(2).normal(0.0, 0.42, size=(1, 1024)).astype(np.float32)
                        ),
                        "sequence": 101,
                        "source_type": "raw_sensor",
                        "toa_ns": oldest_toa_ns,
                    }
                },
            ],
        }

        response = client.post("/api/v1/ingest/store-forward", json=buffered_payload)
        assert response.status_code == 200
        body = response.json()
        assert body["accepted"] is True
        assert body["total_frames"] == 3
        assert body["accepted_frames"] == 3
        assert body["duplicate_frames"] == 1
        assert body["rejected_frames"] == 0
        assert body["results"][0]["start_time_ns"] == oldest_start_ns
        assert sum(1 for row in body["results"] if row["duplicate"]) == 1

        nodes_response = client.get("/api/v1/nodes", params={"limit": 10})
        assert nodes_response.status_code == 200
        nodes = nodes_response.json()
        node = next(row for row in nodes if row["id"] == "http-node-1")
        assert node["last_seen_ns"] >= latest_live_start_ns


def test_http_ingest_preserves_last_seen_for_timestamped_packets(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    samples = np.random.default_rng(77).normal(0.0, 0.4, size=(1, 1024)).astype(np.float32)
    stale_packet_start_ns = 1_739_810_000_000_000_000
    request_started_ns = time.time_ns()
    payload = {
        "node": {
            "id": "http-node-timestamped",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0]],
            "capabilities": ["audio", "gps_optional"],
            "metadata": {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": stale_packet_start_ns,
            "utc_end_ns": stale_packet_start_ns + 64_000_000,
            "start_sample_index": 32_000,
            "end_sample_index": 33_024,
            "sample_rate_hz": 16000,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_per_channel": 1024,
            "samples_b64": encode_pcm16le_b64(samples),
            "sequence": 21,
            "time_quality": "gps_locked",
            "source_type": "raw_sensor",
        },
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/frame", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["accepted"] is True

        nodes_response = client.get("/api/v1/nodes", params={"limit": 10})
        assert nodes_response.status_code == 200
        nodes = nodes_response.json()
        node = next(row for row in nodes if row["id"] == "http-node-timestamped")
        assert node["last_seen_ns"] >= request_started_ns


def test_detection_audio_rejects_paths_outside_snippet_root(monkeypatch, tmp_path: Path) -> None:
    db_path = _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        rogue_snippet = tmp_path / "outside.wav"
        rogue_snippet.write_bytes(b"RIFF0000WAVEfmt ")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE detections SET snippet_path = ?, snippet_expires_ns = ? WHERE id = ?",
                (str(rogue_snippet), int(time.time_ns() + 1_000_000_000), detection_id),
            )
            conn.commit()

        response = client.get(f"/api/v1/detections/{detection_id}/audio")
        assert response.status_code == 403
        assert "outside snippet directory" in response.text


def test_detection_audio_endpoint_supports_explicit_download(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]

        inline_response = client.get(f"/api/v1/detections/{detection_id}/audio")
        assert inline_response.status_code == 200
        assert inline_response.headers["content-type"].startswith("audio/wav")
        inline_disposition = inline_response.headers.get("content-disposition", "")
        assert "inline" in inline_disposition
        assert detection_id in inline_disposition
        assert inline_response.headers["x-minimappr-audio-level-profile"] == "listening"
        assert float(inline_response.headers["x-minimappr-output-peak-dbfs"]) <= -0.99

        canonical_response = client.get(
            f"/api/v1/detections/{detection_id}/audio",
            params={"level": "canonical"},
        )
        assert canonical_response.status_code == 200
        assert canonical_response.headers["x-minimappr-audio-level-profile"] == "canonical"
        assert "_canonical.wav" in canonical_response.headers["content-disposition"]

        download_response = client.get(
            f"/api/v1/detections/{detection_id}/audio",
            params={"download": True},
        )
        assert download_response.status_code == 200
        assert download_response.headers["content-type"].startswith("audio/wav")
        download_disposition = download_response.headers.get("content-disposition", "")
        assert "attachment" in download_disposition
        assert detection_id in download_disposition


def test_track_audio_endpoint_returns_latest_detection_snippet(monkeypatch, tmp_path: Path) -> None:
    db_path = _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections
        detection_id = detections[0]["id"]
        track_id = detections[0].get("track_id")
        if not isinstance(track_id, str) or not track_id:
            track_id = f"trk-test-{detection_id}"
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "UPDATE detections SET track_id = ? WHERE id = ?",
                    (track_id, detection_id),
                )
                conn.commit()

        response = client.get(f"/api/v1/tracks/{track_id}/audio")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        disposition = response.headers.get("content-disposition", "")
        assert "inline" in disposition
        assert track_id in disposition
        assert response.headers["x-minimappr-audio-level-profile"] == "listening"

        download_response = client.get(f"/api/v1/tracks/{track_id}/audio", params={"download": True})
        assert download_response.status_code == 200
        download_disposition = download_response.headers.get("content-disposition", "")
        assert "attachment" in download_disposition
        assert "track_" in download_disposition
        assert "detection_" in download_disposition


def test_config_exposes_updated_detection_threshold_and_cop_defaults(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    # _configure_env zeroes the confidence floor for pipeline tests; this test
    # verifies the endpoint reflects settings, so pin an explicit value.
    monkeypatch.setenv("MINIMAPPR_DETECTION_MIN_CONFIDENCE", "0.4")

    with TestClient(app) as client:
        response = client.get("/api/v1/config")
        assert response.status_code == 200
        body = response.json()
        assert abs(float(body["detection_min_confidence"]) - 0.4) < 1e-9
        assert body["cop"]["detections_max_items"] == 150
        assert body["cop"]["tracks_max_items"] == 150
        assert abs(float(body["cop"]["detections_max_age_seconds"]) - 86_400.0) < 1e-9
        assert abs(float(body["cop"]["tracks_max_age_seconds"]) - 86_400.0) < 1e-9


def test_patch_config_persists_and_exposes_new_fields(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    config_path = tmp_path / "config.yml"
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(config_path))

    with TestClient(app) as client:
        get = client.get("/api/v1/config").json()
        assert "classification_audio_source" in get
        assert "classifier_backends_available" in get
        assert "classifier_routing_config_path" in get
        assert "persisted_override_keys" in get

        resp = client.patch(
            "/api/v1/config",
            json={"classification_audio_source": "nearest_node_omni", "min_localization_confidence": 0.4},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["classification_audio_source"] == "nearest_node_omni"
        assert "restart_required" in body

    # Persisted to YAML and re-read on the next GET.
    from minimappr.settings_store import load_overrides

    persisted = load_overrides(config_path)
    assert persisted["classification_audio_source"] == "nearest_node_omni"
    assert persisted["min_localization_confidence"] == 0.4


def test_patch_config_rejects_invalid_audio_source(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(tmp_path / "config.yml"))
    with TestClient(app) as client:
        resp = client.patch("/api/v1/config", json={"classification_audio_source": "bogus"})
        assert resp.status_code == 422


def test_classifier_routing_api_returns_defaults_when_file_is_missing(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    routing_path = tmp_path / "missing-routing.json"
    monkeypatch.setenv("MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH", str(routing_path))

    with TestClient(app) as client:
        response = client.get("/api/v1/classifier-routing")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "default"
    assert body["path"] == str(routing_path)
    assert body["restart_required"] is False
    # Post-dedupe default: detection_trigger is an admission gate only; model
    # inference runs on localized_render (and omni_continuous for BirdNET).
    assert body["routing"]["contexts"]["detection_trigger"]["run"] == []
    assert body["routing"]["contexts"]["localized_render"]["run"] == ["yamnet", "birdnet"]


def test_classifier_routing_api_put_validates_writes_and_round_trips(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    routing_path = tmp_path / "classifier-routing.json"
    monkeypatch.setenv("MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH", str(routing_path))
    document = {
        "version": 1,
        "classifiers": {"heuristic": {"backend": "heuristic"}},
        "contexts": {
            "detection_trigger": {"run": ["heuristic"]},
            "localized_render": {"run": ["heuristic"]},
            "omni_continuous": {"run": []},
        },
        "chains": [],
        "triggers": [],
    }

    with TestClient(app) as client:
        put = client.put("/api/v1/classifier-routing", json={"routing": document})
        get = client.get("/api/v1/classifier-routing")

    assert put.status_code == 200, put.text
    assert put.json()["restart_required"] is True
    assert put.json()["source"] == "file"
    assert get.status_code == 200, get.text
    assert get.json()["routing"] == put.json()["routing"]
    assert not (routing_path.parent / f".{routing_path.name}.tmp").exists()
    assert json.loads(routing_path.read_text(encoding="utf-8")) == get.json()["routing"]


def test_classifier_routing_api_rejects_invalid_chain(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH", str(tmp_path / "routing.json"))
    invalid_document = {
        "version": 1,
        "classifiers": {"heuristic": {"backend": "heuristic"}},
        "contexts": {"detection_trigger": {"run": ["heuristic"]}},
        "chains": [{"id": "heuristic", "after": "missing", "input": "audio"}],
        "triggers": [],
    }

    with TestClient(app) as client:
        response = client.put("/api/v1/classifier-routing", json={"routing": invalid_document})

    assert response.status_code == 422
    assert "unknown classifier" in response.json()["detail"]


def test_cop_detections_and_tracks_apply_configured_caps(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_COP_DETECTIONS_MAX_ITEMS", "7")
    monkeypatch.setenv("MINIMAPPR_COP_TRACKS_MAX_ITEMS", "9")
    monkeypatch.setenv("MINIMAPPR_COP_DETECTIONS_MAX_AGE_SECONDS", "123")
    monkeypatch.setenv("MINIMAPPR_COP_TRACKS_MAX_AGE_SECONDS", "456")

    with TestClient(app) as client:
        state = app.state
        captured = {}

        original_list_detections = state.storage.list_detections
        original_list_tracks = state.storage.list_tracks

        async def _capture_list_detections(*args, **kwargs):
            captured["detections_limit"] = kwargs.get("limit")
            captured["detections_since_ns"] = kwargs.get("since_ns")
            return await original_list_detections(*args, **kwargs)

        async def _capture_list_tracks(*args, **kwargs):
            captured["tracks_limit"] = kwargs.get("limit")
            captured["tracks_since_ns"] = kwargs.get("since_ns")
            return await original_list_tracks(*args, **kwargs)

        state.storage.list_detections = _capture_list_detections
        state.storage.list_tracks = _capture_list_tracks
        try:
            before_detections_ns = time.time_ns()
            detections_response = client.get("/api/v1/detections", params={"limit": 1000})
            after_detections_ns = time.time_ns()
            assert detections_response.status_code == 200
            assert captured["detections_limit"] == 7
            expected_detection_cutoff_start = before_detections_ns - int(123 * 1_000_000_000)
            expected_detection_cutoff_end = after_detections_ns - int(123 * 1_000_000_000)
            assert expected_detection_cutoff_start <= int(captured["detections_since_ns"]) <= expected_detection_cutoff_end

            before_tracks_ns = time.time_ns()
            tracks_response = client.get("/api/v1/tracks", params={"limit": 1000})
            after_tracks_ns = time.time_ns()
            assert tracks_response.status_code == 200
            assert captured["tracks_limit"] == 9
            expected_track_cutoff_start = before_tracks_ns - int(456 * 1_000_000_000)
            expected_track_cutoff_end = after_tracks_ns - int(456 * 1_000_000_000)
            assert expected_track_cutoff_start <= int(captured["tracks_since_ns"]) <= expected_track_cutoff_end
        finally:
            state.storage.list_detections = original_list_detections
            state.storage.list_tracks = original_list_tracks


def test_node_recent_audio_endpoint_returns_wav(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())

        response = client.get("/api/v1/nodes/http-node-1/audio/recent", params={"seconds": 10})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        with wave.open(io.BytesIO(response.content), "rb") as wav:
            assert wav.getnchannels() == 1
            assert wav.getframerate() == 16000
            assert wav.getnframes() > 0


def test_node_recent_audio_endpoint_can_render_single_channel(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    channels = np.vstack(
        [
            np.linspace(-0.75, 0.75, 1024, dtype=np.float32),
            (0.35 * np.sin(np.linspace(0.0, 12.0 * np.pi, 1024, dtype=np.float32))).astype(np.float32),
        ]
    )
    payload = {
        "node": {
            "id": "http-node-stereo",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            "capabilities": ["audio"],
            "metadata": {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": time.time_ns(),
            "sample_rate_hz": 16000,
            "channels": 2,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(channels),
            "sequence": 1,
            "source_type": "raw_sensor",
        },
    }

    def _read_pcm_mono(wav_bytes: bytes) -> np.ndarray:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            assert wav.getnchannels() == 1
            assert wav.getframerate() == 16000
            return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/frame", json=payload)
        assert response.status_code == 200

        mix_response = client.get("/api/v1/nodes/http-node-stereo/audio/recent", params={"seconds": 10})
        channel0_response = client.get(
            "/api/v1/nodes/http-node-stereo/audio/recent",
            params={"seconds": 10, "channel": 0},
        )
        channel1_response = client.get(
            "/api/v1/nodes/http-node-stereo/audio/recent",
            params={"seconds": 10, "channel": 1},
        )

        assert mix_response.status_code == 200
        assert mix_response.headers["x-minimappr-rendered-channel"] == "mix"
        assert mix_response.headers["x-minimappr-render-mode"] == "auto_mix"
        assert channel0_response.status_code == 200
        assert channel0_response.headers["x-minimappr-rendered-channel"] == "0"
        assert channel0_response.headers["x-minimappr-render-mode"] == "single_channel"
        assert channel1_response.status_code == 200
        assert channel1_response.headers["x-minimappr-rendered-channel"] == "1"
        assert channel1_response.headers["x-minimappr-render-mode"] == "single_channel"

        mix_pcm = _read_pcm_mono(mix_response.content)
        channel0_pcm = _read_pcm_mono(channel0_response.content)
        channel1_pcm = _read_pcm_mono(channel1_response.content)
        assert mix_pcm.size > 0
        assert channel0_pcm.size == mix_pcm.size
        assert channel1_pcm.size == mix_pcm.size
        assert not np.array_equal(channel0_pcm, channel1_pcm)
        assert not np.array_equal(mix_pcm, channel0_pcm)
        assert not np.array_equal(mix_pcm, channel1_pcm)

        missing_channel = client.get(
            "/api/v1/nodes/http-node-stereo/audio/recent",
            params={"seconds": 10, "channel": 2},
        )
        assert missing_channel.status_code == 404


def test_node_recent_audio_endpoint_defaults_array_nodes_to_first_channel(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    channels = np.vstack(
        [
            np.linspace(-0.9, 0.9, 1024, dtype=np.float32),
            (0.25 * np.sin(np.linspace(0.0, 8.0 * np.pi, 1024, dtype=np.float32))).astype(np.float32),
            (0.2 * np.cos(np.linspace(0.0, 11.0 * np.pi, 1024, dtype=np.float32))).astype(np.float32),
            np.full(1024, 0.05, dtype=np.float32),
        ]
    )
    payload = {
        "node": {
            "id": "http-node-array",
            "node_type": "sirith_tetra",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [
                [0.0, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                [0.0, 0.05, 0.0],
                [0.0, 0.0, 0.05],
            ],
            "capabilities": ["audio", "array_localization"],
            "metadata": {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": time.time_ns(),
            "sample_rate_hz": 16000,
            "channels": 4,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(channels),
            "sequence": 1,
            "source_type": "raw_sensor",
        },
    }

    def _read_pcm_channels(wav_bytes: bytes) -> np.ndarray:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            channel_count = wav.getnchannels()
            assert wav.getframerate() == 16000
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        return pcm.reshape(-1, channel_count).T

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/frame", json=payload)
        assert response.status_code == 200

        auto_response = client.get("/api/v1/nodes/http-node-array/audio/recent", params={"seconds": 10})
        mix_response = client.get(
            "/api/v1/nodes/http-node-array/audio/recent",
            params={"seconds": 10, "render": "mix"},
        )
        multichannel_response = client.get(
            "/api/v1/nodes/http-node-array/audio/recent",
            params={"seconds": 10, "render": "multichannel"},
        )
        channel0_response = client.get(
            "/api/v1/nodes/http-node-array/audio/recent",
            params={"seconds": 10, "channel": 0},
        )

        assert auto_response.status_code == 200
        assert auto_response.headers["x-minimappr-rendered-channel"] == "0"
        assert auto_response.headers["x-minimappr-render-mode"] == "auto_first_channel"
        assert mix_response.status_code == 200
        assert mix_response.headers["x-minimappr-rendered-channel"] == "mix"
        assert mix_response.headers["x-minimappr-render-mode"] == "mix"
        assert multichannel_response.status_code == 200
        assert multichannel_response.headers["x-minimappr-rendered-channel"] == "all"
        assert multichannel_response.headers["x-minimappr-render-mode"] == "multichannel"
        assert channel0_response.status_code == 200

        auto_pcm = _read_pcm_channels(auto_response.content)
        mix_pcm = _read_pcm_channels(mix_response.content)
        multichannel_pcm = _read_pcm_channels(multichannel_response.content)
        channel0_pcm = _read_pcm_channels(channel0_response.content)

        assert auto_pcm.shape[0] == 1
        assert mix_pcm.shape[0] == 1
        assert multichannel_pcm.shape[0] == 4
        assert np.array_equal(auto_pcm, channel0_pcm)
        assert not np.array_equal(auto_pcm, mix_pcm)


def test_node_recent_audio_endpoint_rejects_unknown_node(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        response = client.get("/api/v1/nodes/unknown-node/audio/recent")
        assert response.status_code == 404


def test_node_recent_audio_endpoint_rejects_stale_audio(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        stale_start_time_ns = time.time_ns() - 60_000_000_000
        _ingest_single_frame(
            client,
            start_time_ns=stale_start_time_ns,
            frame_updates={"time_quality": "gps_locked"},
        )

        response = client.get("/api/v1/nodes/http-node-1/audio/recent")
        assert response.status_code == 404
        assert "No recent audio available" in response.text


def test_node_recent_audio_endpoint_uses_receipt_time_for_free_running_skew(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        stale_start_time_ns = time.time_ns() - 21_600_000_000_000
        _ingest_single_frame(
            client,
            start_time_ns=stale_start_time_ns,
            frame_updates={"time_quality": "free_running"},
            capabilities=["audio", "gps_optional"],
        )
        body = _ingest_single_frame(
            client,
            start_time_ns=stale_start_time_ns + 64_000_000,
            frame_updates={"time_quality": "free_running", "sequence": 2},
            capabilities=["audio", "gps_optional"],
        )
        assert body["triggered"] is False

        response = client.get("/api/v1/nodes/http-node-1/audio/recent", params={"seconds": 10})
        assert response.status_code == 200
        assert float(response.headers["x-minimappr-audio-age-seconds"]) < 5.0


@pytest.mark.parametrize(
    ("capabilities", "start_offset_ns", "time_quality", "expected_untrusted"),
    [
        # Re-timed to server receipt (gps_optional) and kept on packet time: both untrusted.
        (["audio", "gps_optional"], -21_600_000_000_000, "free_running", True),
        (["audio"], -21_600_000_000_000, "free_running", True),
        (["audio"], 0, "free_running", False),
        (["audio"], -21_600_000_000_000, "gps_locked", False),
    ],
)
def test_ingest_flags_skewed_free_running_clock_as_cross_node_untrusted(
    monkeypatch, tmp_path: Path, capabilities, start_offset_ns, time_quality, expected_untrusted
) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(
            client,
            start_time_ns=time.time_ns() + start_offset_ns,
            frame_updates={"time_quality": time_quality},
            capabilities=capabilities,
        )
        # Read without the registry lock: its asyncio.Lock belongs to the app's loop.
        evidence = client.app.state.registry._node_clock_evidence["http-node-1"]
        assert evidence.cross_node_timing_untrusted is expected_untrusted


def test_nodes_endpoint_exposes_latest_firmware_timing_diagnostics(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_PERSIST_OBSERVATIONS_ON_INGEST", "true")

    diagnostics = {
        "runner_frames_captured": 120,
        "runner_frames_dropped": 0,
        "runner_continuity_violations": 0,
        "runner_publish_errors": 2,
        "runner_queue_depth": 1,
        "runner_queue_overflows": 0,
        "runner_last_publish_status": -4,
        "packet_age_us": 64000,
        "runner_last_publish_failure_stage": "timeout",
        "runner_last_publish_lwip_error": -3,
        "runner_consecutive_publish_failures": 3,
        "runner_publish_timeout_failures": 11,
        "runner_publish_connect_or_reset_failures": 7,
        "runner_publish_dns_failures": 3,
        "runner_publish_wifi_down_failures": 5,
    }

    with TestClient(app) as client:
        _ingest_single_frame(
            client,
            start_time_ns=time.time_ns(),
            frame_updates={"timing_diagnostics": diagnostics},
        )

        response = client.get("/api/v1/nodes", params={"limit": 1})
        assert response.status_code == 200
        node = response.json()[0]
        assert node["latest_timing_diagnostics"]["runner_frames_captured"] == 120
        assert node["latest_timing_diagnostics"]["runner_last_publish_status"] == -4
        assert node["latest_timing_diagnostics"]["runner_last_publish_failure_stage"] == "timeout"


def test_node_recent_audio_endpoint_validates_seconds(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())

        response = client.get("/api/v1/nodes/http-node-1/audio/recent", params={"seconds": 0.5})
        assert response.status_code == 422


def test_nodes_include_audio_debug_summary(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())

        response = client.get("/api/v1/nodes", params={"limit": 10})
        assert response.status_code == 200
        rows = response.json()
        node = next(row for row in rows if row["id"] == "http-node-1")
        audio_debug = node.get("audio_debug")
        assert isinstance(audio_debug, dict)
        assert audio_debug["status"] in {"recent", "stale", "no_audio"}
        assert int(audio_debug["sensor_count"]) >= 1


def _make_fake_rust_stream_consumer() -> object:
    class _FakeStreamConsumer:
        def snapshot_nodes(self) -> dict[str, SidecarNodeSnapshot]:
            now_ns = time.time_ns()
            return {
                "rust-node-1": SidecarNodeSnapshot(
                    node_payload={
                        "id": "rust-node-1",
                        "node_type": "sirith_tetra",
                        "position_m": [1.0, 2.0, 3.0],
                        "position_geo": None,
                        "sensor_offsets_m": [
                            [0.0, 0.0, 0.0],
                            [0.1, 0.0, 0.0],
                            [0.0, 0.1, 0.0],
                            [0.0, 0.0, 0.1],
                        ],
                        "capabilities": ["audio"],
                        "mobility": "stationary",
                        "metadata": {"time_quality": "gps_locked"},
                        "properties": {},
                    },
                    last_seen_ns=now_ns,
                    last_sample_time_ns=now_ns,
                    sample_rate_hz=16000,
                    active_sensor_count=4,
                    rms=0.03125,
                    latest_environment={
                        "timestamp_ns": now_ns,
                        "temperature_c": 21.5,
                        "humidity_fraction": 0.44,
                        "source": "sht45",
                        "metadata": {},
                    },
                )
            }

        @property
        def is_running(self) -> bool:
            return False

        async def stop(self) -> None:
            return None

    return _FakeStreamConsumer()


def test_rust_nodes_use_in_memory_stream_consumer_snapshot(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")

    with TestClient(app) as client:
        client.app.state.ingest_stream_consumer = _make_fake_rust_stream_consumer()
        response = client.get("/api/v1/nodes", params={"limit": 10})

    assert response.status_code == 200
    rows = response.json()
    node = next(row for row in rows if row["id"] == "rust-node-1")
    assert node["latest_time_quality"] == "gps_locked"
    assert node["audio_debug"]["status"] == "recent"
    assert node["audio_debug"]["sensor_count"] == 4
    assert node["audio_debug"]["active_sensor_count"] == 4
    assert node["audio_debug"]["sample_rate_hz"] == 16000
    assert node["audio_debug"]["rms"] == pytest.approx(0.03125)
    assert node["latest_environment"]["temperature_c"] == pytest.approx(21.5)
    assert node["latest_environment"]["humidity_fraction"] == pytest.approx(0.44)


def test_rust_snapshot_nodes_drive_cop_and_context_health(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")

    with TestClient(app) as client:
        client.app.state.ingest_stream_consumer = _make_fake_rust_stream_consumer()

        cop_response = client.get("/api/v1/cop/status")
        assert cop_response.status_code == 200
        cop = cop_response.json()
        assert cop["active_nodes"] == 1
        assert cop["degraded_nodes"] == 0
        assert cop["offline_nodes"] == 0

        context_response = client.get("/api/v1/context/current")
        assert context_response.status_code == 200
        context = context_response.json()
        assert context["node_health"] == {"online": 1, "degraded": 0, "offline": 0}
        assert context["system_health"] == "ok"


def test_rust_snapshot_health_aggregation_skips_node_detail_queries(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "rust")
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")

    async def _unexpected(*args, **kwargs):
        raise AssertionError("aggregate health endpoint should not call node-detail query")

    with TestClient(app) as client:
        client.app.state.ingest_stream_consumer = _make_fake_rust_stream_consumer()
        monkeypatch.setattr(client.app.state.storage, "list_latest_environment_per_node", _unexpected)
        monkeypatch.setattr(client.app.state.storage, "list_latest_time_quality_per_node", _unexpected)
        monkeypatch.setattr(client.app.state.storage, "list_latest_observation_metadata_per_node", _unexpected)

        cop_response = client.get("/api/v1/cop/status")
        assert cop_response.status_code == 200

        context_response = client.get("/api/v1/context/current")
        assert context_response.status_code == 200


def test_environment_ingest_from_node_metadata(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_DEFAULT_TEMPERATURE_C", "7.5")
    monkeypatch.setenv("MINIMAPPR_DEFAULT_HUMIDITY", "0.41")

    with TestClient(app) as client:
        _ingest_single_frame(
            client,
            start_time_ns=time.time_ns(),
            metadata={"temperature_c": 29.25, "temperature_source": "board_sensor"},
        )

        # The entry is saved just after the frame is accepted, not before.
        ingest_processor = client.app.state.fusion_node._ingest_processor
        assert client.portal.call(ingest_processor.drain_background_writes, 5.0)
        rows_response = client.get("/api/v1/environment", params={"limit": 10})
        assert rows_response.status_code == 200
        rows = rows_response.json()
        assert rows
        assert rows[0]["node_id"] == "http-node-1"
        assert rows[0]["temperature_c"] == pytest.approx(29.25, abs=1e-3)

        current_response = client.get("/api/v1/environment/current")
        assert current_response.status_code == 200
        current = current_response.json()
        assert current["temperature_c"] == pytest.approx(29.25, abs=1e-3)
        assert current["metadata"]["source"] == "live"


def test_environment_current_falls_back_when_no_live_temperature(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_DEFAULT_TEMPERATURE_C", "12.0")
    monkeypatch.setenv("MINIMAPPR_DEFAULT_HUMIDITY", "0.35")

    with TestClient(app) as client:
        _ingest_single_frame(
            client,
            start_time_ns=time.time_ns(),
            environment={"pressure_pa": 101420.0, "source": "pressure_only"},
        )

        current_response = client.get("/api/v1/environment/current")
        assert current_response.status_code == 200
        current = current_response.json()
        assert current["temperature_c"] == pytest.approx(12.0, abs=1e-6)
        assert current["humidity_fraction"] == pytest.approx(0.35, abs=1e-6)
        assert current["pressure_pa"] == pytest.approx(101420.0, abs=1e-3)
        assert current["metadata"]["source"] == "static_fallback"


def test_http_ingest_rejects_invalid_base64_payload(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    payload = {
        "node": {
            "id": "http-node-bad-b64",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0]],
            "capabilities": ["audio"],
            "metadata": {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": time.time_ns(),
            "sample_rate_hz": 16000,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_b64": "%%%not_base64%%%",
            "sequence": 1,
            "source_type": "raw_sensor",
        },
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/frame", json=payload)
        assert response.status_code == 400
        assert "Invalid base64 audio payload" in response.text


def test_http_ingest_rejects_odd_byte_length_pcm(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    payload = {
        "node": {
            "id": "http-node-odd-pcm",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0]],
            "capabilities": ["audio"],
            "metadata": {},
            "properties": {},
        },
        "frame": {
            "start_time_ns": time.time_ns(),
            "sample_rate_hz": 16000,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_b64": "AA==",  # one byte payload, invalid for pcm16le
            "sequence": 1,
            "source_type": "raw_sensor",
        },
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/frame", json=payload)
        assert response.status_code == 400
        assert "byte length must be even" in response.text


def test_soundscape_render_endpoint_returns_bformat_and_surround(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=3600)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        detections = _wait_for_detections(client)
        assert detections

        bformat_response = client.get("/api/v1/soundscape/render", params={"limit": 16, "render_format": "bformat"})
        assert bformat_response.status_code == 200
        assert bformat_response.headers["content-type"].startswith("audio/wav")
        assert int(bformat_response.headers["x-minimappr-rendered-sources"]) >= 1
        with wave.open(io.BytesIO(bformat_response.content), "rb") as wav:
            assert wav.getnchannels() == 4
            assert wav.getframerate() == 16000

        surround_response = client.get(
            "/api/v1/soundscape/render",
            params={"limit": 16, "render_format": "surround_5_1"},
        )
        assert surround_response.status_code == 200
        with wave.open(io.BytesIO(surround_response.content), "rb") as wav:
            assert wav.getnchannels() == 6
            assert wav.getframerate() == 16000


def test_soundscape_render_returns_404_without_snippets(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        _ = _wait_for_detections(client)
        response = client.get("/api/v1/soundscape/render", params={"limit": 16})
        assert response.status_code == 404
        assert "No compatible detection snippets" in response.text


def test_analytics_daily_returns_matrix_shape(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        # Ingest a frame so at least one detection exists to bucket.
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        _ = _wait_for_detections(client)

        # Rolling 24h default.
        response = client.get("/api/v1/analytics/daily", params={"tz": "UTC"})
        assert response.status_code == 200
        body = response.json()
        assert body["mode"] == "rolling"
        assert body["tz"] == "UTC"
        assert body["hours"] == 24
        assert len(body["bucket_starts"]) == 24
        assert len(body["bucket_totals"]) == 24
        # counts is a list of rows (one per label); each row must match bucket width.
        for row in body["counts"]:
            assert len(row) == 24
        # Label totals match per-row sums.
        for idx, row in enumerate(body["counts"]):
            assert sum(row) == body["label_totals"][idx]

        # Calendar mode (today in UTC).
        from datetime import datetime, timezone
        today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        cal_response = client.get(
            "/api/v1/analytics/daily", params={"date": today, "tz": "UTC"}
        )
        assert cal_response.status_code == 200
        cal_body = cal_response.json()
        assert cal_body["mode"] == "calendar"
        assert cal_body["hours"] == 24
        assert len(cal_body["bucket_starts"]) == 24

        # Bad tz → 400.
        bad = client.get("/api/v1/analytics/daily", params={"tz": "Not/A_Zone"})
        assert bad.status_code == 400


def test_analytics_labels_and_detail(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(client, start_time_ns=time.time_ns())
        dets = _wait_for_detections(client)
        assert dets
        label = dets[0].get("label") or "unknown"

        summary = client.get("/api/v1/analytics/labels", params={"window": "24h"})
        assert summary.status_code == 200
        body = summary.json()
        assert body["window"] == "24h"
        assert isinstance(body["labels"], list)
        assert any(row["label"] == label for row in body["labels"])

        detail = client.get(
            f"/api/v1/analytics/labels/{label}",
            params={"window": "24h", "recent_limit": 10},
        )
        assert detail.status_code == 200
        detail_body = detail.json()
        assert detail_body["label"] == label
        assert len(detail_body["hour_histogram"]) == 24
        assert len(detail_body["dow_histogram"]) == 7
        assert len(detail_body["month_histogram"]) == 12
        assert detail_body["total"] >= 1
        assert detail_body["recent"]


def test_analytics_heatmap_returns_binned_points(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    with TestClient(app) as client:
        _ingest_single_frame(
            client,
            start_time_ns=time.time_ns(),
            metadata={"gps": {"lat": 44.987, "lon": -93.258, "alt_m": 0.0}},
        )
        _ = _wait_for_detections(client)

        response = client.get(
            "/api/v1/analytics/heatmap",
            params={"window": "24h", "bin": 0.001, "max_bins": 100},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["window"] == "24h"
        assert abs(body["bin_deg"] - 0.001) < 1e-9
        assert isinstance(body["bins"], list)
        # Each bin has lat/lon/weight; weight >= 1.
        for b in body["bins"]:
            assert "lat" in b and "lon" in b and "weight" in b
            assert b["weight"] >= 1


def _write_spool_item(spool_dir: Path, *, endpoint: str, body: bytes, received_ns: int, spool_id: str) -> None:
    ready_dir = spool_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    body_filename = f"{spool_id}.body"
    (ready_dir / body_filename).write_bytes(body)
    (ready_dir / f"{spool_id}.json").write_text(
        "{"
        f'"spool_id":"{spool_id}",'
        f'"endpoint":"{endpoint}",'
        '"content_type":"application/octet-stream",'
        f'"received_ns":{received_ns},'
        f'"body_filename":"{body_filename}"'
        "}\n",
        encoding="utf-8",
    )


def test_direct_store_forward_ingest_falls_back_when_sidecar_unavailable(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_DIRECT_INGEST_ENABLED", "false")
    payload = {
        "node": {
            "id": "http-node-1",
            "node_type": "point",
            "position_m": [0.0, 0.0, 0.0],
            "sensor_offsets_m": [[0.0, 0.0, 0.0]],
            "capabilities": ["audio"],
            "metadata": {},
        },
        "buffered_frames": [
            {
                "frame": {
                    "start_time_ns": time.time_ns(),
                    "sample_rate_hz": 16000,
                    "channels": 1,
                    "encoding": "pcm16le",
                    "samples_b64": encode_pcm16le_b64(
                        np.random.default_rng(11).normal(0.0, 0.1, size=(1, 128)).astype(np.float32)
                    ),
                }
            }
        ],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/ingest/store-forward", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["accepted"] is True
        assert body["accepted_frames"] == 1


def test_ingest_spool_consumer_processes_binary_payload(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    spool_dir = tmp_path / "spool"
    samples = np.random.default_rng(43).normal(0.0, 0.35, size=(1, 512)).astype(np.float32)
    start_time_ns = time.time_ns()
    body = _binary_ingest_payload(
        [
            _binary_frame(
                samples,
                start_time_ns=start_time_ns,
                sequence=1010,
                start_sample_index=0,
            )
        ]
    )
    _write_spool_item(
        spool_dir,
        endpoint="/api/v1/ingest/binary",
        body=body,
        received_ns=time.time_ns(),
        spool_id="binary-ok",
    )

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        nodes = []
        while time.monotonic() < deadline:
            nodes_response = client.get("/api/v1/nodes", params={"limit": 10})
            assert nodes_response.status_code == 200
            nodes = nodes_response.json()
            if any(row["id"] == "binary-node-1" for row in nodes):
                break
            time.sleep(0.05)
        assert any(row["id"] == "binary-node-1" for row in nodes)
        assert list((spool_dir / "ready").glob("*")) == []
        assert list((spool_dir / "processing").glob("*")) == []


def test_ingest_spool_consumer_expires_ready_payload(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_SPOOL_READY_TTL_SECONDS", "0.001")
    spool_dir = tmp_path / "spool"
    old_received_ns = time.time_ns() - 10_000_000_000
    _write_spool_item(
        spool_dir,
        endpoint="/api/v1/ingest/binary",
        body=b"BAD!",
        received_ns=old_received_ns,
        spool_id="expired",
    )

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and list((spool_dir / "ready").glob("*")):
            time.sleep(0.05)
        assert list((spool_dir / "ready").glob("*")) == []
        assert list((spool_dir / "failed").glob("*")) == []


def test_ingest_spool_consumer_moves_parse_error_to_failed(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    spool_dir = tmp_path / "spool"
    _write_spool_item(
        spool_dir,
        endpoint="/api/v1/ingest/binary",
        body=b"BAD!",
        received_ns=time.time_ns(),
        spool_id="bad-binary",
    )

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        failed_files = []
        while time.monotonic() < deadline:
            failed_files = sorted(path.name for path in (spool_dir / "failed").glob("*"))
            if failed_files:
                break
            time.sleep(0.05)
        assert failed_files == ["bad-binary.body", "bad-binary.json"]


def test_ingest_spool_consumer_cleans_stale_tmp_and_failed(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_SPOOL_TMP_TTL_SECONDS", "0.001")
    monkeypatch.setenv("MINIMAPPR_INGEST_SPOOL_FAILED_TTL_SECONDS", "0.001")
    spool_dir = tmp_path / "spool"
    tmp_dir = spool_dir / "tmp"
    failed_dir = spool_dir / "failed"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / "old.upload"
    failed_file = failed_dir / "old.body"
    tmp_file.write_bytes(b"tmp")
    failed_file.write_bytes(b"failed")
    old_seconds = time.time() - 10.0
    import os

    os.utime(tmp_file, (old_seconds, old_seconds))
    os.utime(failed_file, (old_seconds, old_seconds))

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (tmp_file.exists() or failed_file.exists()):
            time.sleep(0.05)
        assert not tmp_file.exists()
        assert not failed_file.exists()


def test_ingest_spool_consumer_cleans_orphan_ready_body(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    monkeypatch.setenv("MINIMAPPR_INGEST_SPOOL_TMP_TTL_SECONDS", "0.001")
    spool_dir = tmp_path / "spool"
    ready_dir = spool_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    orphan_body = ready_dir / "orphan.body"
    orphan_body.write_bytes(b"orphan")
    old_seconds = time.time() - 10.0
    import os

    os.utime(orphan_body, (old_seconds, old_seconds))

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and orphan_body.exists():
            time.sleep(0.05)
        assert not orphan_body.exists()


def test_ingest_spool_consumer_rejects_manifest_path_traversal(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    spool_dir = tmp_path / "spool"
    ready_dir = spool_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    (spool_dir / "evil.body").write_bytes(b"must-not-move")
    (ready_dir / "bad-path.json").write_text(
        "{"
        '"spool_id":"bad-path",'
        '"endpoint":"/api/v1/ingest/binary",'
        '"content_type":"application/octet-stream",'
        f'"received_ns":{time.time_ns()},'
        '"body_filename":"../evil.body"'
        "}\n",
        encoding="utf-8",
    )

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        failed_manifest = spool_dir / "failed" / "bad-path.json"
        while time.monotonic() < deadline and not failed_manifest.exists():
            time.sleep(0.05)
        assert failed_manifest.exists()
        assert (spool_dir / "evil.body").read_bytes() == b"must-not-move"


def test_cop_status_excludes_restart_orphaned_tracks(monkeypatch, tmp_path: Path) -> None:
    """Rows persisted as 'confirmed' before a restart must not count as active:
    boot reconciliation drops past-drop-age rows, and cop/status applies a
    recency cutoff (a live box reported 9 'active' tracks 7.5 h old)."""
    db_path = _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)

    async def seed() -> None:
        storage = Storage(db_path)
        await storage.initialize()
        try:
            stale_ns = time.time_ns() - int(7.5 * 3600 * 1_000_000_000)
            await storage.upsert_track(
                TrackState(
                    id="trk-orphan",
                    first_seen_ns=stale_ns,
                    last_seen_ns=stale_ns,
                    position_m=(0.0, 0.0, 0.0),
                    velocity_mps=(0.0, 0.0, 0.0),
                    label="bird_like",
                    label_category="wildlife",
                    confidence=0.8,
                    update_count=3,
                    status="confirmed",
                    tqi=0.6,
                )
            )
        finally:
            await storage.close()

    asyncio.run(seed())

    with TestClient(app) as client:
        cop_response = client.get("/api/v1/cop/status")
        tracks_response = client.get("/api/v1/tracks")

    assert cop_response.status_code == 200
    assert cop_response.json()["active_tracks"] == 0
    # /api/v1/tracks filters to active statuses; the reconciled row is gone.
    assert tracks_response.status_code == 200
    assert tracks_response.json() == []


@pytest.mark.asyncio
async def test_cleanup_loop_survives_housekeeping_exception() -> None:
    """One bad housekeeping cycle must not kill the loop — it is the only thing
    that persists track aging, so its death silently froze track status forever."""
    from types import SimpleNamespace

    from minimappr.main import _cleanup_loop

    calls = {"cleanup": 0, "tick": 0}
    ticks_before_second_cleanup: list[int] = []

    class _FlakyCleanup:
        async def run_housekeeping_cycle(self, *, now_ns: int):
            calls["cleanup"] += 1
            if calls["cleanup"] == 2:
                ticks_before_second_cleanup.append(calls["tick"])
            if calls["cleanup"] == 1:
                raise RuntimeError("planned failure")
            return {"partial_cleanup": {}, "retention_cleanup": {}}

    class _Fusion:
        async def housekeeping_tick(self, *, now_ns: int):
            calls["tick"] += 1

    fake_app = SimpleNamespace(
        state=SimpleNamespace(
            settings=SimpleNamespace(cleanup_interval_seconds=0.01),
            cleanup_service=_FlakyCleanup(),
            fusion_node=_Fusion(),
        )
    )

    task = asyncio.create_task(_cleanup_loop(fake_app))
    try:
        for _ in range(200):
            if calls["cleanup"] >= 2 and calls["tick"] >= 1:
                break
            await asyncio.sleep(0.01)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # The first cycle raised; the loop kept going, and tracks aged in every cycle.
    assert calls["cleanup"] >= 2
    assert calls["tick"] >= calls["cleanup"] - 1
    assert ticks_before_second_cleanup == [1]


def test_list_detections_serialises_infinite_gdop(monkeypatch, tmp_path: Path) -> None:
    """Omni detections carry ``gdop=inf``; the listing must stay valid JSON.

    Pydantic's JSON serializer encodes non-finite floats as ``null``, which is
    what keeps this endpoint working — but only while the response goes through
    it. Returning these dicts through a plain ``JSONResponse`` instead would
    raise ``ValueError: Out of range float values are not JSON compliant``, and
    97% of a live site's detections are omni, so the regression would take the
    whole COP feed down rather than degrade one field.
    """
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    now_ns = time.time_ns()

    with TestClient(app) as client:
        storage = client.app.state.storage

        async def insert_fixture_data() -> None:
            await storage.upsert_node(
                NodeSpec(
                    id="inf-gdop-node",
                    node_type=NodeType.POINT,
                    position_m=(0.0, 0.0, 0.0),
                    position_geo=GeoPoint(lat=44.987, lon=-93.258, alt_m=0.0),
                ),
                last_seen_ns=now_ns,
                position_geo=GeoPoint(lat=44.987, lon=-93.258, alt_m=0.0),
            )
            await storage.insert_detection(
                detection=DetectionEvent(
                    id="det-inf-gdop",
                    event_id="det-inf-gdop",
                    source_node_id="inf-gdop-node",
                    timestamp_ns=now_ns,
                    reporting_modality="omni",
                    position_m=(0.0, 0.0, 0.0),
                    position_geo=GeoPoint(lat=44.987, lon=-93.258, alt_m=0.0),
                    confidence=0.9,
                    gdop=float("inf"),
                    label="Speech",
                    label_category="human",
                    label_confidence=0.9,
                    reference_sensor="inf-gdop-node:mic0",
                    source_sensors=["inf-gdop-node:mic0"],
                ),
                snippet_path=None,
                snippet_expires_ns=None,
                retention_tier="short",
            )

        client.portal.call(insert_fixture_data)

        response = client.get("/api/v1/detections", params={"limit": 10})
        assert response.status_code == 200
        payload = response.json()
        entry = next(item for item in payload if item["id"] == "det-inf-gdop")
        # null is the honest encoding: there is no finite GDOP for an omni
        # detection, and it survives a strict JSON parse.
        assert entry["gdop"] is None
        restored = DetectionEvent.model_validate(entry)
        assert restored.gdop == float("inf")
        assert restored.reporting_modality == "omni"
        assert "spl_db" not in entry
