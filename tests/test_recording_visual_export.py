"""The ``visual`` download: rendered lazily from the session's trajectory files, cached, playable."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import minimappr.api.recording_visual_download as visual_download
from minimappr.api.recording_export_routes import _run_rerender_job
from minimappr.object_render.types import ActivityInterval, RecordingRenderResult
from minimappr.recording_render.recording_visual_export import (
    RecordingVisualExportConfig,
    build_recording_visual_inputs,
)
from minimappr.storage.db import Storage
from tests.recording_export_test_support import (
    SESSION_END_NS,
    SESSION_START_NS,
    build_fake_rendered_session,
    build_recording_test_app,
    fake_trajectory,
    read_capture_session_row,
    seed_capture_sessions,
)

SMALL_VISUAL = RecordingVisualExportConfig(frame_rate_hz=10, width_px=320, height_px=240)
SESSION_SECONDS = (SESSION_END_NS - SESSION_START_NS) / 1e9


def _trajectory(source_id: str, azimuth_deg: float, active_s: tuple[float, float]):
    base = fake_trajectory(source_id, azimuth_deg)
    samples = tuple(
        replace(base.samples[0], time_ns=SESSION_START_NS + index * 100_000_000)
        for index in range(int(SESSION_SECONDS * 10) + 1)
    )
    active = ActivityInterval(SESSION_START_NS + int(active_s[0] * 1e9), SESSION_START_NS + int(active_s[1] * 1e9))
    return replace(base, samples=samples, activity_intervals=(active,))


def test_slot_follows_the_active_object_and_trails_hold_listener_positions() -> None:
    inputs = build_recording_visual_inputs(
        [_trajectory("src-1", 30.0, (0.0, 0.4)), _trajectory("src-2", -60.0, (0.6, 1.0))],
        start_time_ns=SESSION_START_NS,
        end_time_ns=SESSION_START_NS + 1_000_000_000,
        config=RecordingVisualExportConfig(waypoint_interval_seconds=0.0),
    )

    assert inputs.samples_per_unit == 100 and inputs.timeline_sample_count == 1_000  # ms timeline
    assert inputs.slot.unit_track_ids == ["src-1"] * 4 + [None, None] + ["src-2"] * 4
    first = inputs.trajectories[0]
    assert first.label == "robin"
    assert [offset for offset, _ in first.waypoints] == [0, 100, 200, 300]
    x_m, y_m, _ = first.waypoints[0][1]
    # 10 m at listener azimuth 30 deg (elevation 5 deg), AmbiX frame: x forward, y left.
    assert np.degrees(np.arctan2(y_m, x_m)) == pytest.approx(30.0, abs=1e-6)
    assert np.hypot(x_m, y_m) == pytest.approx(10.0 * np.cos(np.radians(5.0)), rel=1e-6)


def _ffprobe_video_stream(path: Path) -> dict:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,width,height,nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    (stream,) = json.loads(probe.stdout)["streams"]
    return stream


def test_first_visual_download_renders_a_playable_mp4_and_caches_it(tmp_path: Path, monkeypatch) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    session = build_fake_rendered_session(tmp_path)
    seed_capture_sessions(session.db_path, session.record)
    render_threads: list[int] = []
    real_render = visual_download.render_session_recording_visual_blocking

    def recording_render(*args, **kwargs):
        render_threads.append(threading.get_ident())
        return real_render(*args, **kwargs)

    monkeypatch.setattr(visual_download, "render_session_recording_visual_blocking", recording_render)
    app = build_recording_test_app(session.db_path)
    app.state.recording_visual_config = SMALL_VISUAL
    with TestClient(app) as client:
        listing_before = client.get("/api/v1/recordings")
        first = client.get("/api/v1/recordings/rec-1/download?format=visual")
        second = client.get("/api/v1/recordings/rec-1/download?format=visual")

    # Renderable before it is rendered: the library shows the button, the first click renders.
    assert listing_before.json()[0]["visual_available"] is True
    assert first.status_code == 200, first.text
    assert first.headers["content-type"] == "video/mp4"
    assert second.status_code == 200 and second.content == first.content
    assert len(render_threads) == 1 and render_threads[0] != threading.main_thread().ident
    downloaded = tmp_path / "downloaded.mp4"
    downloaded.write_bytes(first.content)
    stream = _ffprobe_video_stream(downloaded)
    assert stream["codec_name"] == "h264"
    assert (stream["width"], stream["height"]) == (320, 240)
    assert int(stream["nb_read_frames"]) == round(SESSION_SECONDS * SMALL_VISUAL.frame_rate_hz)
    row = read_capture_session_row(session.db_path, "rec-1")
    assert row["visual_path"] and Path(row["visual_path"]).is_file()


def test_concurrent_visual_requests_render_once(tmp_path: Path, monkeypatch) -> None:
    session = build_fake_rendered_session(tmp_path)
    seed_capture_sessions(session.db_path, session.record)
    renders: list[Path] = []

    def slow_render(manifest, manifest_dir, output_path, config) -> Path:
        renders.append(output_path)
        time.sleep(0.2)
        output_path.write_bytes(b"mp4")
        return output_path

    monkeypatch.setattr(visual_download, "render_session_recording_visual_blocking", slow_render)

    async def run() -> list[Path]:
        storage = Storage(session.db_path)
        await storage.initialize()
        try:
            state = SimpleNamespace(storage=storage, capture_manager=None)
            return await asyncio.gather(*(visual_download.ensure_session_visual(state, "rec-1") for _ in range(3)))
        finally:
            await storage.close()

    paths = asyncio.run(run())
    assert len(renders) == 1
    assert paths == [renders[0]] * 3


def test_session_without_trajectory_files_reports_why(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    manifest = json.loads(session.manifest_path.read_text())
    for entry in manifest["objects"]:
        entry["trajectory_file"] = None
    session.manifest_path.write_text(json.dumps(manifest))
    seed_capture_sessions(session.db_path, session.record)
    with TestClient(build_recording_test_app(session.db_path)) as client:
        response = client.get("/api/v1/recordings/rec-1/download?format=visual")
    assert response.status_code == 404
    assert "trajectories export" in response.json()["detail"]


def test_rerender_drops_the_cached_visual(tmp_path: Path) -> None:
    session = build_fake_rendered_session(tmp_path)
    stale_visual = tmp_path / "stale_visual.mp4"
    stale_visual.write_bytes(b"old")
    record = replace(session.record, visual_path=stale_visual)
    seed_capture_sessions(session.db_path, record)
    result = RecordingRenderResult(
        session_id="rec-1", render_backend="python", object_count=2, artifacts=(), manifest_path=session.manifest_path,
        extraction_reports=(), trajectories=(), errors={},
    )

    async def handler(request) -> RecordingRenderResult:
        return result

    async def run() -> None:
        storage = Storage(session.db_path)
        await storage.initialize()
        try:
            state = SimpleNamespace(storage=storage)
            await _run_rerender_job(state, record, SimpleNamespace(session_id="rec-1", export_formats=()), handler)
        finally:
            await storage.close()

    asyncio.run(run())
    assert read_capture_session_row(session.db_path, "rec-1")["visual_path"] is None
