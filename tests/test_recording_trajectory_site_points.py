"""Trajectory export: real site points per linked track, ``distance_observed`` from the solve's range mode."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from dataclasses import replace
from pathlib import Path

from minimappr.config import Settings
from minimappr.core.object_recording_config import EXPORT_FORMAT_TRAJECTORIES
from minimappr.core.range_projection import RANGE_BEARING_PROJECTED, RANGE_REFINED
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.recording_render.object_recording_exports import ObjectRecordingExportConfig, export_rendered_scene
from minimappr.recording_render.object_trajectory_files import (
    load_object_trajectory_document,
    object_trajectory_document,
    trajectory_csv_text,
)
from minimappr.recording_render.recording_visual_export import RecordingVisualExportConfig
from minimappr.recording_render.session_render_inputs import site_points_for_tracks
from minimappr.recording_render.trajectories import _track_from_detections
from tests.recording_export_test_support import (
    NODE_ID,
    SESSION_END_NS,
    SESSION_START_NS,
    build_test_scene,
    build_test_scene_object,
    fake_trajectory,
)


def _point(track_id: str, time_ns: int, range_projection_mode: str | None) -> SourceTrajectoryPoint:
    return SourceTrajectoryPoint(
        track_id=track_id, time_ns=time_ns, x_m=3.0, y_m=4.0, z_m=1.0,
        horizontal_major_std_m=0.5, vertical_std_m=0.5, covariance_m2=None,
        reporting_node_id=NODE_ID, contributing_node_ids=(NODE_ID,), solve_id=f"solve-{time_ns}",
        solve_origin="live", capability_tier="single_node", range_projection_mode=range_projection_mode,
    )


def test_site_rows_take_distance_observed_from_the_range_mode() -> None:
    trajectory = fake_trajectory("src-1", 30.0)
    document = object_trajectory_document(
        trajectory,
        (
            _point(trajectory.track_id, SESSION_START_NS, RANGE_REFINED),
            _point(trajectory.track_id, SESSION_START_NS + 1, RANGE_BEARING_PROJECTED),
            _point(trajectory.track_id, SESSION_START_NS + 2, None),
        ),
    )
    assert [p["distance_observed"] for p in document["site_points"]] == [True, False, True]
    assert document["site_points"][1]["range_projection_mode"] == RANGE_BEARING_PROJECTED
    rows = [row for row in csv.DictReader(io.StringIO(trajectory_csv_text([document]))) if row["frame"] == "site"]
    assert [row["distance_observed"] for row in rows] == ["True", "False", "True"]


def test_detection_waypoints_take_distance_observed_from_the_feature_summary() -> None:
    def detection(time_ns: int, range_mode: str | None) -> dict:
        features = {} if range_mode is None else {"localization_range_projection_mode": range_mode}
        return {"toa_ns": time_ns, "x": 1.0, "y": 2.0, "z": 0.0, "feature_summary_json": json.dumps(features)}

    track = _track_from_detections(
        [detection(1, RANGE_BEARING_PROJECTED), detection(2, RANGE_REFINED), detection(3, None)]
    )
    assert [position.distance_observed for position in track.positions] == [False, True, True]


class _PointStorage:
    def __init__(self, points: list[SourceTrajectoryPoint]) -> None:
        self.points = points
        self.calls: list[dict] = []

    async def query_source_trajectory_points(self, *, start_ns, end_ns, track_ids=None, limit=100_000):
        self.calls.append({"start_ns": start_ns, "end_ns": end_ns, "track_ids": track_ids})
        return [p for p in self.points if track_ids is None or p.track_id in track_ids]


def test_site_points_are_grouped_per_linked_track() -> None:
    linked = fake_trajectory("src-1", 30.0)
    offline_only = replace(fake_trajectory("src-2", -60.0), track_id=None)
    storage = _PointStorage([_point(linked.track_id, SESSION_START_NS, RANGE_REFINED), _point("other", 5, None)])

    grouped = asyncio.run(
        site_points_for_tracks(storage, [linked, offline_only], start_time_ns=SESSION_START_NS, end_time_ns=SESSION_END_NS)
    )

    assert list(grouped) == [linked.track_id]
    assert storage.calls == [{"start_ns": SESSION_START_NS, "end_ns": SESSION_END_NS, "track_ids": [linked.track_id]}]
    assert asyncio.run(site_points_for_tracks(None, [linked], start_time_ns=0, end_time_ns=1)) == {}


def test_trajectory_export_writes_the_linked_tracks_site_points(tmp_path: Path) -> None:
    scene_object = build_test_scene_object("src-1", 30.0, (0.0, 0.5))
    scene = build_test_scene(scene_object)
    points = (_point(scene_object.trajectory.track_id, SESSION_START_NS, RANGE_BEARING_PROJECTED),)

    outcome = asyncio.run(
        export_rendered_scene(
            scene,
            exports_dir=tmp_path / "exports",
            scratch_dir=tmp_path / "scratch",
            export_formats=(EXPORT_FORMAT_TRAJECTORIES,),
            mixdown_config=Settings().object_recording_config().mixdown,
            raw_store_path=None,
            config=ObjectRecordingExportConfig(visual=RecordingVisualExportConfig(enabled=False)),
            site_points_by_track_id={scene_object.trajectory.track_id: points},
        )
    )

    document = load_object_trajectory_document(outcome.trajectory_paths["src-1"])
    assert [(p["x_m"], p["distance_observed"]) for p in document["site_points"]] == [(3.0, False)]
