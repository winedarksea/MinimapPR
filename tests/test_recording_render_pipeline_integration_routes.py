"""R13: re-render from stored raw audio through the real route, then download every format.

A session is first rendered by ``IamfPipeline.run`` from its raw store (with
the stem export broken, so the re-render has something to fix), seeded into
SQLite, then ``POST /api/v1/recordings/{id}/rerender`` runs the pipeline's
registered handler (``IamfPipeline.rerender``) from the raw store. Afterwards
every format downloads through R12's routes (plan acceptance 5 + 6's re-render).
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import threading
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from minimappr.core.capture_session import CaptureState
from minimappr.recording_render.rerender_seam import register_recording_rerender_handler
from tests.recording_export_test_support import (
    build_recording_test_app,
    read_capture_session_row,
    seed_capture_sessions,
)
from tests.recording_render_integration_support import (
    FakeRecordingStorage,
    SyntheticNode,
    SyntheticSource,
    build_pipeline,
    dry_source_signals,
    raw_store_session_record,
    render_node_capture,
    site_positioned_trajectory,
    write_raw_store,
)

SESSION_ID = "rec-route"
DURATION_S = 3.0
NODE = SyntheticNode("tetra-q", (0.0, 0.0, 1.5), yaw_deg=-15.0)
SOURCES = (SyntheticSource("bird-q", (6.0, 6.0, 2.0), ((0.5, 2.5),), label="thrush"),)
JOB_WAIT_SECONDS = 120.0
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class _CountingHandler:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.finished = threading.Event()
        self.results = []

    async def __call__(self, request):
        try:
            result = await self._handler(request)
            self.results.append(result)
            return result
        finally:
            self.finished.set()


def test_rerender_route_renders_from_raw_audio_and_every_format_downloads(tmp_path: Path) -> None:
    raw_store_path = tmp_path / "raw" / SESSION_ID
    write_raw_store(raw_store_path, {NODE.node_id: render_node_capture(NODE, SOURCES, dry_source_signals(SOURCES, DURATION_S, 3), seed=3)})
    storage = FakeRecordingStorage(node_rows={NODE.node_id: NODE.node_row()})
    trajectories = [site_positioned_trajectory(NODE, source, DURATION_S) for source in SOURCES]
    pipeline = build_pipeline(storage, trajectories=trajectories)
    record = raw_store_session_record(SESSION_ID, NODE.node_id, tmp_path / "captures" / SESSION_ID, raw_store_path, DURATION_S)
    record.capture_kind = "recording"
    first_exports = record.work_dir / "object_exports"
    first_exports.mkdir(parents=True)
    (first_exports / f"{SESSION_ID}_stems").write_text("a file where the stems directory should go")
    asyncio.run(pipeline.run(record))
    assert record.render_status["stems"] == "failed"  # the first render's stem export was broken on purpose
    assert record.render_status["adm"] == "completed"
    record.state = CaptureState.COMPLETED
    db_path = tmp_path / "recordings.sqlite"
    seed_capture_sessions(db_path, record)
    storage.session_rows[SESSION_ID] = {"session_id": SESSION_ID, "manifest_path": str(record.manifest_path)}

    app = build_recording_test_app(db_path)
    handler = _CountingHandler(pipeline.rerender)
    register_recording_rerender_handler(handler, app_state=app.state)
    with TestClient(app) as client:
        response = client.post(f"/api/v1/recordings/{SESSION_ID}/rerender", json={})
        assert response.status_code == 202, response.text
        assert set(response.json()["export_formats"]) >= {"adm", "ambix", "stems", "trajectories"}
        assert handler.finished.wait(JOB_WAIT_SECONDS)
        for _ in range(500):
            status = client.get(f"/api/v1/recordings/{SESSION_ID}/render-status").json()
            if not status["rerender_in_progress"]:
                break
            threading.Event().wait(0.02)
        assert not status["rerender_in_progress"]
        (result,) = handler.results
        row = read_capture_session_row(db_path, SESSION_ID)
        assert Path(row["manifest_path"]).parent.parent.name.startswith("rerender_")
        status = client.get(f"/api/v1/recordings/{SESSION_ID}/render-status").json()
        expected_completed = ["adm", "ambix", "stems", "trajectories", "raw"] + (["iamf"] if HAS_FFMPEG else [])
        for export_format in expected_completed:
            assert status["render_status"][export_format] == "completed", (export_format, status)
        assert status["object_count"] == 1
        manifest = client.get(f"/api/v1/recordings/{SESSION_ID}/manifest").json()
        assert manifest["is_rerender"] is True

        adm = client.get(f"/api/v1/recordings/{SESSION_ID}/download/adm")
        assert adm.status_code == 200 and adm.content[:4] in (b"RIFF", b"RF64", b"BW64")
        ambix = client.get(f"/api/v1/recordings/{SESSION_ID}/download/ambix")
        assert ambix.status_code == 200
        import soundfile

        assert soundfile.info(io.BytesIO(ambix.content)).channels == 16
        if HAS_FFMPEG:
            iamf = client.get(f"/api/v1/recordings/{SESSION_ID}/download/iamf")
            assert iamf.status_code == 200 and len(iamf.content) > 0
        stems = client.get(f"/api/v1/recordings/{SESSION_ID}/download/stems")
        assert stems.status_code == 200
        with zipfile.ZipFile(io.BytesIO(stems.content)) as archive:
            names = archive.namelist()
        assert any(name.endswith("bird-q.stem.wav") for name in names), names
        assert any(name.endswith("_residual_bed_foa.wav") for name in names), names
        trajectories_json = client.get(f"/api/v1/recordings/{SESSION_ID}/download/trajectories").json()
        (document,) = trajectories_json["objects"]
        expected_azimuth, _ = NODE.listener_direction_deg(SOURCES[0].site_position_m)
        assert np.allclose([s["listener_azimuth_deg"] for s in document["direction_samples"]], expected_azimuth, atol=1e-6)
        csv_text = client.get(f"/api/v1/recordings/{SESSION_ID}/download/trajectories", params={"layout": "csv"}).text
        assert csv_text.splitlines()[0].startswith("source_id,")
        raw = client.get(f"/api/v1/recordings/{SESSION_ID}/download/raw")
        assert raw.status_code == 200
        with zipfile.ZipFile(io.BytesIO(raw.content)) as archive:
            assert any(name.endswith("manifest.json") for name in archive.namelist())
    assert json.loads(Path(row["manifest_path"]).read_text())["raw_store"]["path"] == str(raw_store_path)


def test_runtime_registers_the_pipeline_rerender_handler_on_its_own_app_only(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from minimappr.api.live import LiveEventHub
    from minimappr.config import Settings
    from minimappr.recording_render.pipeline import IamfPipeline
    from minimappr.recording_render.rerender_seam import resolve_recording_rerender_handler
    from minimappr.runtime_bootstrap import _build_capture_manager, _register_capture_rerender_handler

    capture_manager = _build_capture_manager(
        Settings(), live_hub=LiveEventHub(), sidecar_url=None, storage=FakeRecordingStorage()
    )
    app = SimpleNamespace(state=SimpleNamespace(capture_manager=capture_manager))
    _register_capture_rerender_handler(app)
    handler = resolve_recording_rerender_handler(app.state)
    assert handler is not None and isinstance(handler.__self__, IamfPipeline) and handler.__name__ == "rerender"
    assert resolve_recording_rerender_handler(SimpleNamespace()) is None  # nothing process-global
