"""Wave 2 recording review fixes: one distance rule, no fabricated waypoints, single stop, coverage bisect."""

from __future__ import annotations

import asyncio
from pathlib import Path

from minimappr.core.capture_session import CaptureSessionManager, CaptureSessionRecord, CaptureState
from minimappr.core.range_projection import RANGE_BEARING_PROJECTED, RANGE_REFINED
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.object_render.listener_frame_trajectories import NodePose
from minimappr.object_render.nearest_node_selection import NodeCoverage
from minimappr.recording_render.trajectories import LiveTrackSourceTrajectoryProvider, TrajectoryRequest

START_NS = 1_000_000_000_000
END_NS = START_NS + 10_000_000_000


def _point(track_id: str, time_ns: int, *, contributing: tuple[str, ...], mode: str | None) -> SourceTrajectoryPoint:
    return SourceTrajectoryPoint(
        track_id=track_id, time_ns=time_ns, x_m=10.0, y_m=5.0, z_m=1.0, horizontal_major_std_m=1.0,
        vertical_std_m=1.0, covariance_m2=None, reporting_node_id="n1", contributing_node_ids=contributing,
        solve_id=f"{track_id}-{time_ns}", solve_origin="live", capability_tier="t", range_projection_mode=mode,
    )


class _Storage:
    def __init__(self, points=(), detections=()) -> None:
        self._points, self._detections = list(points), list(detections)

    async def query_source_trajectory_points(self, *, start_ns, end_ns, track_ids=None, limit=100_000):
        return self._points

    async def query_track_activity_intervals(self, *, start_ns, end_ns, track_ids=None, limit=100_000):
        return []

    async def query_tracks_in_window(self, start_ns, end_ns):
        return [{"track_id": "trk-waypoints", "label": "robin"}] if self._detections else []

    async def query_detections_for_track(self, track_id, start_ns, end_ns):
        return self._detections


async def _trajectories(storage):
    request = TrajectoryRequest("n1", NodePose("n1", (0.0, 0.0, 0.0), None), START_NS, END_NS)
    return await LiveTrackSourceTrajectoryProvider(storage).source_trajectories(request)


async def test_distance_observed_follows_range_projection_mode_not_node_count() -> None:
    storage = _Storage(points=[
        # Near-field single-tetra solve that refined range: observed.
        _point("single-refined", START_NS + 1, contributing=("n1",), mode=RANGE_REFINED),
        # Multi-node far-field solve projected along bearing: not observed.
        _point("multi-projected", START_NS + 1, contributing=("n1", "n2"), mode=RANGE_BEARING_PROJECTED),
    ])
    result = await _trajectories(storage)
    observed = {t.source_id: [s.distance_observed for s in t.samples] for t in result.trajectories}
    assert observed == {"single-refined": [True], "multi-projected": [False]}


async def test_unlocalized_detection_is_not_placed_at_the_site_origin() -> None:
    storage = _Storage(detections=[
        {"x": None, "y": None, "z": None, "toa_ns": START_NS + 1},
        {"x": 3.0, "y": 4.0, "z": None, "toa_ns": START_NS + 2},
    ])
    result = await _trajectories(storage)
    (trajectory,) = result.trajectories
    assert [s.time_ns for s in trajectory.samples] == [START_NS + 2]
    assert trajectory.samples[0].node_local_distance_m == 5.0


class _SlowVideoCapture:
    async def stop(self):
        await asyncio.sleep(0.05)
        return type("VideoStopResult", (), {"first_frame_pts_ns": None})()


async def test_racing_stops_queue_one_post_processing(tmp_path: Path) -> None:
    manager = CaptureSessionManager()
    post_processed: list[str] = []

    async def _count_post_processing(session_id: str) -> None:
        post_processed.append(session_id)

    manager._run_post_processing = _count_post_processing  # type: ignore[method-assign]
    record = CaptureSessionRecord(
        session_id="s1", state=CaptureState.RECORDING, stream_key="n1", range_lease_id=None,
        start_time_ns=START_NS, end_time_ns=None, first_frame_pts_ns=None, work_dir=tmp_path,
        video_path=None, ambix_path=None, iamf_path=None, youtube_path=None, error=None,
    )
    manager._sessions["s1"] = record
    manager._captures["s1"] = _SlowVideoCapture()
    outcomes = await asyncio.gather(manager.stop("s1"), manager.stop("s1"), return_exceptions=True)
    await asyncio.sleep(0)
    assert sum(isinstance(outcome, ValueError) for outcome in outcomes) == 1
    assert post_processed == ["s1"]


def test_node_coverage_bisect_matches_containment() -> None:
    coverage = NodeCoverage("n1", ((0, 10), (20, 30), (30, 35), (50, 60)))
    assert coverage.covers(0, 10) and coverage.covers(22, 28) and coverage.covers(50, 60)
    assert not coverage.covers(-1, 5)
    assert not coverage.covers(8, 22)  # spans a gap
    assert not coverage.covers(25, 33)  # adjacent spans are not merged here
    assert not coverage.covers(40, 45) and not coverage.covers(55, 61)
