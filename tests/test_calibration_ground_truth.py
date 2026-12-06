"""Calibration ground-truth API round-trip + bundle export/load tests."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from minimappr.calibration.bundle import (
    build_ground_truth_payload,
    load_bundle,
    write_bundle_zip,
)
from minimappr.calibration.pipeline import write_multichannel_wav
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.main import app
from minimappr.storage.db import Storage

SESSION_ID = "cal-sess-1"


def _configure_env(monkeypatch, tmp_path: Path) -> Path:
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(db_path))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    return db_path


def _write_fake_artifact_dir(artifact_dir: Path) -> Path:
    """Create a minimal calibration artifact dir (manifest + one node WAV)."""
    audio_dir = artifact_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    samples = np.zeros((4, 1600), dtype=np.float32)
    samples[0, :] = 0.25
    write_multichannel_wav(audio_dir / "node-a.wav", samples, 16_000)
    manifest = {
        "schema_version": 1,
        "kind": "minimappr_calibration_bundle",
        "session_id": SESSION_ID,
        "created_utc": "2026-07-10T00:00:00Z",
        "time_window": {"start_ns": 0, "end_ns": 100_000_000},
        "site": {"origin": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0}, "coordinate_mode": "flat"},
        "environment": {
            "temperature_c": 21.0,
            "humidity_fraction": 0.5,
            "speed_of_sound_mps": 344.6,
            "source": "fallback",
        },
        "nodes": [
            {
                "node_id": "node-a",
                "audio_file": "audio/node-a.wav",
                "sample_rate_hz": 16_000,
                "audio_start_time_ns": 0,
                "channel_sensor_ids": [f"node-a:ch{i}" for i in range(4)],
                "position_geo": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0},
                "position_m": [0.0, 0.0, 0.0],
                "sensor_offsets_m": [[0.0, 0.0, 0.0]] * 4,
                "orientation": {},
                "sync_diag": {},
            }
        ],
        "reference_audio": None,
    }
    manifest_path = artifact_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    (artifact_dir / "detections.json").write_text(
        json.dumps({"schema_version": 1, "detections": []})
    )
    return manifest_path


def _seed_calibration_session(db_path: Path, artifact_dir: Path) -> None:
    manifest_path = _write_fake_artifact_dir(artifact_dir)

    async def _seed() -> None:
        storage = Storage(db_path)
        await storage.initialize()
        record = CaptureSessionRecord(
            session_id=SESSION_ID,
            state=CaptureState.COMPLETED,
            stream_key="calibration",
            range_lease_id=None,
            start_time_ns=time.time_ns() - 60_000_000_000,
            end_time_ns=time.time_ns(),
            first_frame_pts_ns=None,
            work_dir=artifact_dir,
            video_path=None,
            ambix_path=None,
            iamf_path=None,
            youtube_path=None,
            error=None,
            capture_kind="calibration",
            calibration_manifest_path=manifest_path,
        )
        await storage.upsert_capture_session(record)
        await storage.close()

    asyncio.run(_seed())


def _event_body(**overrides) -> dict:
    body = {
        "label": "drone",
        "label_category": "drone",
        "lat": 45.0005,
        "lon": -93.0004,
        "alt_m": 280.0,
        "start_ns": 1_000,
        "end_ns": 5_000,
        "notes": "DJI Mini hover at 30 m AGL",
    }
    body.update(overrides)
    return body


class TestCalibrationManifestAndAudio:
    def test_manifest_and_node_audio(self, monkeypatch, tmp_path):
        db_path = _configure_env(monkeypatch, tmp_path)
        artifact_dir = tmp_path / "artifacts" / f"{SESSION_ID}_calibration"
        _seed_calibration_session(db_path, artifact_dir)

        with TestClient(app) as client:
            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/manifest")
            assert resp.status_code == 200, resp.text
            manifest = resp.json()
            assert manifest["session_id"] == SESSION_ID
            assert manifest["nodes"] == [
                {"node_id": "node-a", "audio_start_time_ns": 0, "sample_rate_hz": 16_000}
            ]

            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/audio/node-a")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "audio/wav"
            assert resp.content[:4] == b"RIFF"

            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/audio/node-missing")
            assert resp.status_code == 404

            resp = client.get("/api/v1/calibration/nope/manifest")
            assert resp.status_code == 404


class TestCalibrationGroundTruthApi:
    def test_round_trip_and_bundle(self, monkeypatch, tmp_path):
        db_path = _configure_env(monkeypatch, tmp_path)
        artifact_dir = tmp_path / "artifacts" / f"{SESSION_ID}_calibration"
        _seed_calibration_session(db_path, artifact_dir)

        with TestClient(app) as client:
            # 404 for non-calibration/unknown sessions
            resp = client.post(
                "/api/v1/calibration/nope/ground-truth", json=_event_body()
            )
            assert resp.status_code == 404

            # add
            resp = client.post(
                f"/api/v1/calibration/{SESSION_ID}/ground-truth", json=_event_body()
            )
            assert resp.status_code == 200, resp.text
            event = resp.json()
            assert event["label"] == "drone"
            assert event["geometry_kind"] == "static"
            event_id = event["event_id"]

            # invalid window rejected
            resp = client.post(
                f"/api/v1/calibration/{SESSION_ID}/ground-truth",
                json=_event_body(start_ns=10, end_ns=5),
            )
            assert resp.status_code == 422

            # list
            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/ground-truth")
            assert [e["event_id"] for e in resp.json()] == [event_id]

            # patch
            resp = client.patch(
                f"/api/v1/calibration/ground-truth/{event_id}",
                json={"label": "gunshot", "label_category": "gunshot"},
            )
            assert resp.status_code == 200
            assert resp.json()["label"] == "gunshot"

            # bundle export
            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/bundle")
            assert resp.status_code == 200
            bundle_path = tmp_path / "bundle.zip"
            bundle_path.write_bytes(resp.content)

            # delete
            resp = client.delete(f"/api/v1/calibration/ground-truth/{event_id}")
            assert resp.status_code == 204
            resp = client.delete(f"/api/v1/calibration/ground-truth/{event_id}")
            assert resp.status_code == 404

        bundle = load_bundle(bundle_path)
        assert bundle.manifest["session_id"] == SESSION_ID
        assert len(bundle.events) == 1
        assert bundle.events[0]["label"] == "gunshot"
        assert bundle.events[0]["geometry"]["type"] == "static"
        assert bundle.expectations is None
        channels, sample_rate_hz = bundle.node_audio("node-a")
        assert channels.shape == (4, 1600)
        assert sample_rate_hz == 16_000
        assert np.allclose(channels[0], 0.25, atol=0.01)
        with zipfile.ZipFile(bundle_path) as zf:
            assert "reference_audio/README.txt" in zf.namelist()

    def test_node_sourced_event_and_reference_audio(self, monkeypatch, tmp_path):
        db_path = _configure_env(monkeypatch, tmp_path)
        artifact_dir = tmp_path / "artifacts" / f"{SESSION_ID}_calibration"
        _seed_calibration_session(db_path, artifact_dir)

        with TestClient(app) as client:
            # missing position AND node → 422
            body = _event_body()
            for key in ("lat", "lon"):
                body.pop(key)
            resp = client.post(
                f"/api/v1/calibration/{SESSION_ID}/ground-truth", json=body
            )
            assert resp.status_code == 422

            # unknown node → 422
            resp = client.post(
                f"/api/v1/calibration/{SESSION_ID}/ground-truth",
                json={**body, "source_node_id": "node-missing"},
            )
            assert resp.status_code == 422

            # node-sourced event resolves position from the session manifest
            # (window covers samples 800..1600 of the 16 kHz WAV: 50–100 ms)
            resp = client.post(
                f"/api/v1/calibration/{SESSION_ID}/ground-truth",
                json={
                    "label": "drone",
                    "label_category": "drone",
                    "source_node_id": "node-a",
                    "start_ns": 50_000_000,
                    "end_ns": 100_000_000,
                },
            )
            assert resp.status_code == 200, resp.text
            event = resp.json()
            assert event["source_node_id"] == "node-a"
            assert event["lat"] == 45.0
            assert event["lon"] == -93.0
            assert event["alt_m"] == 250.0
            event_id = event["event_id"]

            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/bundle")
            assert resp.status_code == 200
            bundle_path = tmp_path / "bundle_node.zip"
            bundle_path.write_bytes(resp.content)

        bundle = load_bundle(bundle_path)
        event = bundle.events[0]
        assert event["source"] == "node"
        assert event["source_node_id"] == "node-a"
        assert event["reference_audio"] == f"reference_audio/{event_id}.wav"
        reference = bundle.event_reference_audio(event_id)
        assert reference is not None
        mono, sample_rate_hz = reference
        assert sample_rate_hz == 16_000
        assert mono.shape == (800,)  # 50 ms at 16 kHz
        # channel 0 is 0.25, others 0 → mono mean ≈ 0.0625
        assert np.allclose(mono, 0.0625, atol=0.01)

    def test_validation_report_is_advisory(self, monkeypatch, tmp_path):
        db_path = _configure_env(monkeypatch, tmp_path)
        artifact_dir = tmp_path / "artifacts" / f"{SESSION_ID}_calibration"
        _seed_calibration_session(db_path, artifact_dir)

        with TestClient(app) as client:
            resp = client.post(
                f"/api/v1/calibration/{SESSION_ID}/ground-truth",
                json=_event_body(start_ns=10_000_000, end_ns=50_000_000),
            )
            assert resp.status_code == 200, resp.text

            resp = client.get(f"/api/v1/calibration/{SESSION_ID}/validation")
            assert resp.status_code == 200, resp.text
            report = resp.json()
            # The fake artifact predates the protocol fields: errors are
            # reported, and the bundle still exports.
            codes = {finding["code"] for finding in report["findings"]}
            assert {"node_position_source_missing", "frame_timing_missing", "node_type_missing"} <= codes
            assert report["error_count"] > 0
            assert client.get(f"/api/v1/calibration/{SESSION_ID}/bundle").status_code == 200

            assert client.get("/api/v1/calibration/nope/validation").status_code == 404

    def test_validation_reads_the_artifact_dir_and_concurrent_downloads_stay_whole(self, monkeypatch, tmp_path):
        db_path = _configure_env(monkeypatch, tmp_path)
        artifact_dir = tmp_path / "artifacts" / f"{SESSION_ID}_calibration"
        _seed_calibration_session(db_path, artifact_dir)
        bundle_path = artifact_dir / f"calibration_{SESSION_ID}.zip"
        validation_url = f"/api/v1/calibration/{SESSION_ID}/validation"
        bundle_url = f"/api/v1/calibration/{SESSION_ID}/bundle"

        with TestClient(app) as client:
            first_report = client.get(validation_url).json()
            # Validation never builds the zip (no re-deflating every capture WAV).
            assert not bundle_path.exists()

            def download() -> bytes:
                response = client.get(bundle_url)
                assert response.status_code == 200
                return response.content

            def validate() -> dict:
                response = client.get(validation_url)
                assert response.status_code == 200
                return response.json()

            with ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS_PER_KIND * 2) as pool:
                downloads = [pool.submit(download) for _ in range(CONCURRENT_REQUESTS_PER_KIND)]
                validations = [pool.submit(validate) for _ in range(CONCURRENT_REQUESTS_PER_KIND)]
                for future in downloads:
                    with zipfile.ZipFile(io.BytesIO(future.result())) as zf:
                        assert zf.testzip() is None
                        assert {"manifest.json", "ground_truth.json", "audio/node-a.wav"} <= set(zf.namelist())
                for future in validations:
                    assert future.result()["findings"] == first_report["findings"]


CONCURRENT_REQUESTS_PER_KIND = 4
# Enough capture audio that one zip write takes long enough for a reader to land inside it.
LARGE_CAPTURE_SECONDS = 20
LARGE_CAPTURE_CHANNELS = 4
ATOMIC_WRITE_REPEATS = 4


def test_write_bundle_zip_replaces_the_zip_atomically(tmp_path):
    artifact_dir = tmp_path / "artifact"
    _write_fake_artifact_dir(artifact_dir)
    noise = np.random.default_rng(5).uniform(-0.5, 0.5, size=(LARGE_CAPTURE_CHANNELS, LARGE_CAPTURE_SECONDS * 16_000))
    write_multichannel_wav(artifact_dir / "audio" / "node-a.wav", noise.astype(np.float32), 16_000)
    payload = build_ground_truth_payload([])
    out_path = tmp_path / "bundle.zip"
    write_bundle_zip(artifact_dir, payload, out_path)

    writes_done = threading.Event()
    torn_reads: list[str] = []

    def keep_rewriting() -> None:
        try:
            for _ in range(ATOMIC_WRITE_REPEATS):
                write_bundle_zip(artifact_dir, payload, out_path)
        finally:
            writes_done.set()

    writer = threading.Thread(target=keep_rewriting)
    writer.start()
    reads = 0
    while not writes_done.is_set() or reads == 0:
        try:
            with zipfile.ZipFile(out_path) as zf:
                if zf.testzip() is not None:
                    torn_reads.append("corrupt member")
        except (zipfile.BadZipFile, EOFError) as exc:
            torn_reads.append(repr(exc))
        reads += 1
    writer.join()
    assert torn_reads == []
    # No temporary files are left beside the export.
    assert [path.name for path in tmp_path.iterdir() if path.name.endswith(".partial")] == []


def test_write_and_load_bundle_pure(tmp_path):
    artifact_dir = tmp_path / "artifact"
    _write_fake_artifact_dir(artifact_dir)
    rows = [
        {
            "id": "cgt-1",
            "session_id": SESSION_ID,
            "label": "drone",
            "label_category": "drone",
            "geometry_kind": "static",
            "lat": 45.0,
            "lon": -93.0,
            "alt_m": 260.0,
            "start_ns": 0,
            "end_ns": 100,
            "notes": None,
        }
    ]
    payload = build_ground_truth_payload(rows)
    out = write_bundle_zip(
        artifact_dir,
        payload,
        tmp_path / "b.zip",
        expectations={"schema_version": 1, "classification": {"min_label_accuracy": 0.5}},
    )
    bundle = load_bundle(out)
    assert bundle.expectations["classification"]["min_label_accuracy"] == 0.5
    assert bundle.events[0]["event_id"] == "cgt-1"


def test_load_bundle_rejects_unknown_geometry(tmp_path):
    artifact_dir = tmp_path / "artifact"
    _write_fake_artifact_dir(artifact_dir)
    payload = {
        "schema_version": 1,
        "events": [
            {
                "event_id": "e1",
                "label": "drone",
                "geometry": {"type": "trajectory", "waypoints": []},
                "start_ns": 0,
                "end_ns": 1,
            }
        ],
    }
    out = write_bundle_zip(artifact_dir, payload, tmp_path / "b.zip")
    try:
        load_bundle(out)
        raise AssertionError("expected ValueError for trajectory geometry")
    except ValueError as exc:
        assert "geometry" in str(exc)


class TestSessionUpsertKeepsGroundTruth:
    """Re-saving a capture session must update it in place, never delete+reinsert.

    ``INSERT OR REPLACE`` deletes the parent ``capture_sessions`` row, and the
    ``calibration_ground_truth`` foreign key cascades on that delete, so every
    re-save used to wipe the session's ground-truth events.
    """

    def test_repeated_session_upsert_preserves_ground_truth(self, tmp_path):
        db_path = tmp_path / "gt-upsert.db"
        artifact_dir = tmp_path / "artifacts" / f"{SESSION_ID}_calibration"
        manifest_path = _write_fake_artifact_dir(artifact_dir)
        final_dir = tmp_path / "final"

        def _record(**overrides) -> CaptureSessionRecord:
            fields = dict(
                session_id=SESSION_ID,
                state=CaptureState.RECORDING,
                stream_key="calibration",
                range_lease_id=None,
                start_time_ns=1_000,
                end_time_ns=None,
                first_frame_pts_ns=None,
                work_dir=artifact_dir,
                video_path=None,
                ambix_path=None,
                iamf_path=None,
                youtube_path=None,
                error=None,
                capture_kind="calibration",
                calibration_manifest_path=manifest_path,
            )
            fields.update(overrides)
            return CaptureSessionRecord(**fields)

        # Every persisted column gets a distinct non-default value on the final save,
        # so a wrong SET target or bind index shows up in the full-row comparison.
        final_record = _record(
            state=CaptureState.FAILED,
            stream_key="calibration-final",
            range_lease_id="lease-final",
            start_time_ns=2_000,
            end_time_ns=9_000,
            first_frame_pts_ns=3_000,
            work_dir=final_dir / "work",
            video_path=final_dir / "video.mp4",
            ambix_path=final_dir / "ambix.wav",
            iamf_path=final_dir / "scene.iamf",
            object_path=final_dir / "object.wav",
            visual_path=final_dir / "visual.mp4",
            youtube_path=final_dir / "youtube.mp4",
            error="render boom",
            created_ns=4_000,
            capture_kind="calibration",
            calibration_manifest_path=final_dir / "calibration_manifest.json",
            raw_store_path=final_dir / "raw",
            render_status={"mp4": "failed", "iamf": "ok"},
            manifest_path=final_dir / "session_manifest.json",
            object_count=3,
            render_backend="numpy",
            render_errors={"mp4": "render boom"},
            stop_reason="duration_cap",
            render_audio_source="raw_store",
        )
        expected_row = {
            "session_id": SESSION_ID,
            "state": CaptureState.FAILED.value,
            "stream_key": "calibration-final",
            "range_lease_id": "lease-final",
            "start_time_ns": 2_000,
            "end_time_ns": 9_000,
            "first_frame_pts_ns": 3_000,
            "work_dir": str(final_dir / "work"),
            "video_path": str(final_dir / "video.mp4"),
            "ambix_path": str(final_dir / "ambix.wav"),
            "iamf_path": str(final_dir / "scene.iamf"),
            "object_path": str(final_dir / "object.wav"),
            "visual_path": str(final_dir / "visual.mp4"),
            "youtube_path": str(final_dir / "youtube.mp4"),
            "error": "render boom",
            "created_ns": 4_000,
            "capture_kind": "calibration",
            "calibration_manifest_path": str(final_dir / "calibration_manifest.json"),
            "raw_store_path": str(final_dir / "raw"),
            "render_status_json": json.dumps({"mp4": "failed", "iamf": "ok"}, sort_keys=True),
            "manifest_path": str(final_dir / "session_manifest.json"),
            "object_count": 3,
            "render_backend": "numpy",
            "render_errors_json": json.dumps({"mp4": "render boom"}, sort_keys=True),
            "stop_reason": "duration_cap",
            "render_audio_source": "raw_store",
        }

        async def _exercise() -> None:
            storage = Storage(db_path)
            await storage.initialize()
            try:
                await storage.upsert_capture_session(_record())
                await storage.insert_calibration_ground_truth(
                    session_id=SESSION_ID,
                    label="drone",
                    label_category="drone",
                    lat=45.0005,
                    lon=-93.0004,
                    alt_m=280.0,
                    start_ns=1_000,
                    end_ns=5_000,
                )

                # Changed fields on a second and third save (render/orphan-sweep style).
                await storage.upsert_capture_session(
                    _record(state=CaptureState.PROCESSING, end_time_ns=9_000)
                )
                await storage.upsert_capture_session(final_record)

                events = await storage.list_calibration_ground_truth(SESSION_ID)
                assert [event["label"] for event in events] == ["drone"]

                session_row = await storage.get_capture_session(SESSION_ID)
                assert session_row == expected_row
            finally:
                await storage.close()

        asyncio.run(_exercise())
