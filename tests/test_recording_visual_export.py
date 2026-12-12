"""The ``visual`` download: the COP-style MP4 is rendered from the object scene and served playable."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from minimappr.recording_render.recording_visual_export import (
    RecordingVisualExportConfig,
    build_scene_visual_inputs,
    export_scene_recording_visual,
)
from tests.recording_export_test_support import (
    BLOCK_SAMPLES,
    SCENE_SECONDS,
    build_fake_rendered_session,
    build_recording_test_app,
    build_test_scene,
    build_test_scene_object,
    seed_capture_sessions,
)

SMALL_VISUAL = RecordingVisualExportConfig(frame_rate_hz=10, width_px=320, height_px=240)


def test_slot_follows_the_active_object_and_trails_hold_listener_positions() -> None:
    scene = build_test_scene(build_test_scene_object("src-1", 30.0, (0.0, 0.4)), build_test_scene_object("src-2", -60.0, (0.6, 1.0)))
    inputs = build_scene_visual_inputs(scene, RecordingVisualExportConfig(waypoint_interval_seconds=0.0))

    assert inputs.samples_per_unit == BLOCK_SAMPLES
    assert inputs.slot.unit_track_ids[:4] == ["src-1"] * 4
    assert inputs.slot.unit_track_ids[4:6] == [None, None]
    assert inputs.slot.unit_track_ids[6:] == ["src-2"] * 4
    first = inputs.trajectories[0]
    assert first.label == "robin"
    assert [offset for offset, _ in first.waypoints] == [0, 4_800, 9_600, 14_400]
    x_m, y_m, _ = first.waypoints[0][1]
    # 10 m at listener azimuth 30 deg (elevation 5 deg), AmbiX frame: x forward, y left.
    assert np.degrees(np.arctan2(y_m, x_m)) == pytest.approx(30.0, abs=1e-6)
    assert np.hypot(x_m, y_m) == pytest.approx(10.0 * np.cos(np.radians(5.0)), rel=1e-6)


def test_scene_without_objects_has_nothing_to_draw() -> None:
    inputs = build_scene_visual_inputs(build_test_scene(), SMALL_VISUAL)
    assert inputs.slot is None and inputs.trajectories == []


def _ffprobe_video_stream(path: Path) -> dict:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,width,height,nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    (stream,) = json.loads(probe.stdout)["streams"]
    return stream


def test_visual_download_returns_a_playable_mp4(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    scene = build_test_scene(build_test_scene_object("src-1", 30.0, (0.0, 0.6)))
    visual_path = asyncio.run(export_scene_recording_visual(scene, tmp_path / "rec-1_recording_visual.mp4", SMALL_VISUAL))
    assert visual_path is not None

    session = build_fake_rendered_session(tmp_path)
    seed_capture_sessions(session.db_path, replace(session.record, visual_path=visual_path))
    with TestClient(build_recording_test_app(session.db_path)) as client:
        listing = client.get("/api/v1/recordings")
        response = client.get("/api/v1/recordings/rec-1/download?format=visual")

    assert listing.json()[0]["visual_available"] is True
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    downloaded = tmp_path / "downloaded.mp4"
    downloaded.write_bytes(response.content)
    stream = _ffprobe_video_stream(downloaded)
    assert stream["codec_name"] == "h264"
    assert (stream["width"], stream["height"]) == (320, 240)
    assert int(stream["nb_read_frames"]) == int(SCENE_SECONDS * SMALL_VISUAL.frame_rate_hz)
