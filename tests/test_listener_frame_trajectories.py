"""R5: site ENU -> node-local -> listener-polar trajectories, resampling and activity fades."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.models import NodeOrientation, NodeSpec, NodeType
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    TimedNodeLocalBearing,
    TimedSiteBearing,
    TimedSitePosition,
    listener_pose_at_site_point,
    listener_pose_for_node,
    node_local_bearings_from_site_bearings,
    node_local_position_of_sample,
    node_local_position_to_site,
    node_pose_from_node_spec,
    site_position_to_node_local,
    source_trajectory_from_node_local_bearings,
    source_trajectory_from_site_positions,
    timed_site_positions_from_trajectory_points,
)
from minimappr.object_render.listener_frame_trajectory_resampling import (
    BlockDirectionProvenance,
    activity_gain_at_times,
    merge_activity_intervals,
    resample_trajectory_to_block_times,
)
from minimappr.object_render.types import ActivityInterval, TrajectoryOrigin

SOUND_SPEED_MPS = 343.0
# 5 cm-edge regular tetrahedron (body frame), the single-node array geometry.
TETRA_EDGE_M = 0.05
TETRA_OFFSETS_M = (TETRA_EDGE_M / np.sqrt(8.0)) * np.array(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
)
NODE_POSITION_M = (10.0, 20.0, 1.5)


def _pose(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, position=NODE_POSITION_M) -> NodePose:
    return NodePose("node-a", position, NodeOrientation(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll))


def _single_position_trajectory(pose: NodePose, source_site_m, listener_pose=None):
    return source_trajectory_from_site_positions(
        source_id="src",
        track_id="trk",
        origin=TrajectoryOrigin.LIVE_TRACK,
        positions=[TimedSitePosition(0, tuple(source_site_m))],
        activity_intervals=[ActivityInterval(0, 1_000_000_000)],
        node_pose=pose,
        listener_pose=listener_pose,
    )


def _object_recording_config():
    return Settings().object_recording_config()


def _bearing_trajectory(bearings, intervals, pose=None, listener_pose=None, config=None):
    return source_trajectory_from_node_local_bearings(
        source_id="bird",
        track_id=None,
        origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
        bearings=bearings,
        activity_intervals=intervals,
        node_pose=pose or _pose(),
        object_recording_config=config or _object_recording_config(),
        listener_pose=listener_pose,
    )


# --- acceptance: a yawed / pitched / rolled node steers correctly ------------------------------


def test_source_due_east_of_north_facing_node_is_hard_right():
    # yaw 90 points body +X north; a source 10 m due east is on the listener's right.
    pose = _pose(yaw=90.0)
    sample = _single_position_trajectory(pose, (20.0, 20.0, 1.5)).samples[0]
    assert sample.listener_azimuth_deg == pytest.approx(-90.0, abs=1e-9)
    assert sample.listener_elevation_deg == pytest.approx(0.0, abs=1e-9)
    assert sample.listener_distance_m == pytest.approx(10.0)
    assert sample.node_local_azimuth_deg == pytest.approx(-90.0, abs=1e-9)
    np.testing.assert_allclose(node_local_position_of_sample(sample), [0.0, -10.0, 0.0], atol=1e-9)
    assert sample.distance_observed is True


def test_unrotated_node_faces_east_and_north_is_left():
    sample = _single_position_trajectory(_pose(), (10.0, 25.0, 1.5)).samples[0]
    assert sample.listener_azimuth_deg == pytest.approx(90.0, abs=1e-9)


def test_compass_heading_listener_matches_yawed_node():
    listener = listener_pose_at_site_point("ref", NODE_POSITION_M, compass_heading_deg=0.0)
    assert listener.orientation.yaw_deg == pytest.approx(90.0)
    sample = _single_position_trajectory(_pose(), (20.0, 20.0, 1.5), listener_pose=listener).samples[0]
    assert sample.listener_azimuth_deg == pytest.approx(-90.0, abs=1e-9)
    # Node-local stays in the unrotated node's frame: east is straight ahead.
    assert sample.node_local_azimuth_deg == pytest.approx(0.0, abs=1e-9)
    south_west = listener_pose_at_site_point("ref", NODE_POSITION_M, compass_heading_deg=225.0)
    sample = _single_position_trajectory(_pose(), (10.0, 10.0, 1.5), listener_pose=south_west).samples[0]
    # Facing SW, a source due south is 45 deg to the left.
    assert sample.listener_azimuth_deg == pytest.approx(45.0, abs=1e-9)


def test_positive_pitch_lifts_a_horizon_source_in_the_node_frame():
    # orientation_rotation_matrix: +pitch tips body +X below the horizon, so a level source reads +30 deg.
    sample = _single_position_trajectory(_pose(pitch=30.0), (20.0, 20.0, 1.5)).samples[0]
    assert sample.node_local_azimuth_deg == pytest.approx(0.0, abs=1e-9)
    assert sample.node_local_elevation_deg == pytest.approx(30.0, abs=1e-9)


def test_roll_ninety_moves_zenith_to_the_left():
    # roll +90 about +X takes body +Y to site +Z, so a source overhead sits at body +Y (az +90).
    sample = _single_position_trajectory(_pose(roll=90.0), (10.0, 20.0, 11.5)).samples[0]
    assert sample.node_local_azimuth_deg == pytest.approx(90.0, abs=1e-9)
    assert sample.node_local_elevation_deg == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("orientation", [(90.0, 0.0, 0.0), (90.0, 20.0, -30.0), (-135.0, -40.0, 170.0)])
def test_node_local_steering_matches_site_frame_propagation(orientation):
    """The extractor builds steering from node-local mic offsets + node-local source position;
    it must reproduce the true site-frame propagation to every physical mic."""
    pose = _pose(*orientation)
    source_site = np.array([37.0, -4.0, 6.0])
    sample = _single_position_trajectory(pose, source_site).samples[0]
    source_local = node_local_position_of_sample(sample)
    mic_world = np.array([sensor_world_position_m(pose.position_site_m, pose.orientation, o) for o in TETRA_OFFSETS_M])

    true_near_field_delays_s = np.linalg.norm(mic_world - source_site, axis=1) / SOUND_SPEED_MPS
    steering_near_field_delays_s = np.linalg.norm(TETRA_OFFSETS_M - source_local, axis=1) / SOUND_SPEED_MPS
    np.testing.assert_allclose(steering_near_field_delays_s, true_near_field_delays_s, rtol=0, atol=1e-12)

    # Far-field: plane-wave TDOAs from the site direction vs from the node-local unit direction.
    unit_site = (source_site - np.asarray(pose.position_site_m)) / np.linalg.norm(source_site - np.asarray(pose.position_site_m))
    unit_local = source_local / np.linalg.norm(source_local)
    true_tdoa_s = -((mic_world - np.asarray(pose.position_site_m)) @ unit_site) / SOUND_SPEED_MPS
    steering_tdoa_s = -(TETRA_OFFSETS_M @ unit_local) / SOUND_SPEED_MPS
    np.testing.assert_allclose(steering_tdoa_s, true_tdoa_s, atol=1e-15)

    # A steering vector at 6 kHz from the trajectory phase-aligns the true arrivals (gain M);
    # one that ignores the node pose does not.
    frequency_hz = 6000.0
    arrivals = np.exp(-2j * np.pi * frequency_hz * true_near_field_delays_s)
    steering = np.exp(-2j * np.pi * frequency_hz * steering_near_field_delays_s)
    assert abs(np.vdot(steering, arrivals)) == pytest.approx(len(TETRA_OFFSETS_M), rel=1e-9)
    pose_ignored_local = source_site - np.asarray(pose.position_site_m)
    pose_ignored = np.exp(-2j * np.pi * frequency_hz * np.linalg.norm(TETRA_OFFSETS_M - pose_ignored_local, axis=1) / SOUND_SPEED_MPS)
    assert abs(np.vdot(pose_ignored, arrivals)) < 0.99 * len(TETRA_OFFSETS_M)


# --- round trip and adapters -------------------------------------------------------------------


def test_site_local_site_round_trip_for_random_poses():
    rng = np.random.default_rng(5)
    for _ in range(50):
        pose = _pose(rng.uniform(-180, 180), rng.uniform(-90, 90), rng.uniform(-180, 180), tuple(rng.normal(0, 50, 3)))
        source_site = rng.normal(0, 200, 3)
        local = site_position_to_node_local(source_site, pose)
        np.testing.assert_allclose(node_local_position_to_site(local, pose), source_site, atol=1e-9)
        assert np.linalg.norm(local) == pytest.approx(np.linalg.norm(source_site - np.asarray(pose.position_site_m)))
        sample = _single_position_trajectory(pose, source_site).samples[0]
        np.testing.assert_allclose(
            node_local_position_to_site(node_local_position_of_sample(sample), pose), source_site, atol=1e-9
        )


def test_node_pose_from_spec_and_trajectory_point_adapter():
    spec = NodeSpec(
        id="tetra-1",
        node_type=NodeType.POINT,
        position_m=(1.0, 2.0, 3.0),
        orientation=NodeOrientation(yaw_deg=45.0),
    )
    pose = node_pose_from_node_spec(spec)
    assert pose == NodePose("tetra-1", (1.0, 2.0, 3.0), NodeOrientation(yaw_deg=45.0))
    point = SourceTrajectoryPoint("trk", 123, 4.0, 5.0, 6.0, None, None, None, "tetra-1", ("tetra-1",), None, None, None)
    (position,) = timed_site_positions_from_trajectory_points([point], distance_observed=True)
    assert position == TimedSitePosition(123, (4.0, 5.0, 6.0), True)


def test_site_bearing_rotates_into_node_frame():
    (bearing,) = node_local_bearings_from_site_bearings([TimedSiteBearing(7, (5.0, 0.0, 0.0))], _pose(yaw=90.0))
    assert (bearing.time_ns, bearing.azimuth_deg, bearing.elevation_deg) == (7, pytest.approx(-90.0), pytest.approx(0.0, abs=1e-9))


def test_source_at_the_node_raises():
    with pytest.raises(ValueError, match="origin"):
        _single_position_trajectory(_pose(), NODE_POSITION_M)


def test_duplicate_sample_times_raise():
    with pytest.raises(ValueError, match="duplicate"):
        _bearing_trajectory([TimedNodeLocalBearing(5, 0.0, 0.0), TimedNodeLocalBearing(5, 10.0, 0.0)], [ActivityInterval(0, 10)])


# --- bearing-only (single tetra) nominal distance ----------------------------------------------


def test_bearing_only_uses_configured_nominal_distance_and_flags_it():
    config = dataclasses.replace(_object_recording_config(), single_node_nominal_distance_m=25.0)
    trajectory = _bearing_trajectory(
        [TimedNodeLocalBearing(0, 30.0, 10.0)], [ActivityInterval(0, 10)], pose=_pose(yaw=90.0), config=config
    )
    (sample,) = trajectory.samples
    assert sample.distance_observed is False
    assert sample.node_local_distance_m == pytest.approx(25.0)
    # Listener == node: identical polar angles in both frames.
    assert sample.listener_azimuth_deg == pytest.approx(30.0)
    assert sample.listener_elevation_deg == pytest.approx(10.0)
    assert sample.listener_distance_m == pytest.approx(25.0)


def test_bearing_only_with_offset_listener_places_source_at_nominal_distance():
    # Node faces north (yaw 90); bearing az 0 = due north, 10 m nominal -> site (10, 30, 1.5).
    # A level listener 10 m east of the node facing north hears it front-left at 45 deg.
    listener = listener_pose_at_site_point("ref", (20.0, 20.0, 1.5), compass_heading_deg=0.0)
    config = dataclasses.replace(_object_recording_config(), single_node_nominal_distance_m=10.0)
    (sample,) = _bearing_trajectory(
        [TimedNodeLocalBearing(0, 0.0, 0.0)], [ActivityInterval(0, 10)], pose=_pose(yaw=90.0), listener_pose=listener, config=config
    ).samples
    assert sample.listener_azimuth_deg == pytest.approx(45.0)
    assert sample.listener_distance_m == pytest.approx(np.hypot(10.0, 10.0))
    assert sample.distance_observed is False


def test_default_listener_is_the_node():
    pose = _pose(yaw=33.0, pitch=5.0)
    assert listener_pose_for_node(pose).orientation == pose.orientation
    sample = _single_position_trajectory(pose, (-3.0, 40.0, 9.0)).samples[0]
    assert sample.listener_azimuth_deg == pytest.approx(sample.node_local_azimuth_deg)
    assert sample.listener_elevation_deg == pytest.approx(sample.node_local_elevation_deg)


# --- resampling, wrap, activity edges ----------------------------------------------------------


def test_interpolation_across_azimuth_wrap_takes_the_short_way():
    trajectory = _bearing_trajectory(
        [TimedNodeLocalBearing(0, 170.0, 0.0), TimedNodeLocalBearing(1000, -170.0, 0.0)], [ActivityInterval(0, 2000)]
    )
    resampled = resample_trajectory_to_block_times(trajectory, [0, 250, 500, 750, 1000], activity_fade_ms=0.0)
    azimuths = resampled.listener_azimuth_deg
    assert abs(azimuths[2]) == pytest.approx(180.0, abs=1e-9)
    assert azimuths[1] == pytest.approx(175.0, abs=0.1)
    assert azimuths[3] == pytest.approx(-175.0, abs=0.1)
    assert np.all(np.abs(azimuths) >= 170.0 - 1e-9)
    assert np.all(resampled.direction_provenance == BlockDirectionProvenance.INTERPOLATED)


def test_interpolation_midpoint_and_distance():
    pose = _pose()
    trajectory = source_trajectory_from_site_positions(
        source_id="s", track_id=None, origin=TrajectoryOrigin.LIVE_TRACK,
        positions=[TimedSitePosition(0, (20.0, 20.0, 1.5)), TimedSitePosition(100, (10.0, 40.0, 1.5), distance_observed=False)],
        activity_intervals=[ActivityInterval(0, 200)], node_pose=pose,
    )
    resampled = resample_trajectory_to_block_times(trajectory, [0, 50, 100], activity_fade_ms=0.0)
    assert resampled.listener_azimuth_deg[1] == pytest.approx(45.0)
    assert resampled.listener_distance_m[1] == pytest.approx(15.0)
    assert resampled.distance_observed.tolist() == [True, False, False]
    sample = resampled.direction_sample(1)
    assert sample.node_local_azimuth_deg == pytest.approx(45.0)
    np.testing.assert_allclose(resampled.node_local_position_m[0], [10.0, 0.0, 0.0], atol=1e-9)


def test_direction_holds_inside_interval_and_never_sweeps_across_a_silent_gap():
    # Call 1 at az 0 (t 0..100 ms), silence, call 2 at az 90 (t 1000..1100 ms).
    ms = 1_000_000
    trajectory = _bearing_trajectory(
        [TimedNodeLocalBearing(20 * ms, 0.0, 0.0), TimedNodeLocalBearing(1020 * ms, 90.0, 0.0)],
        [ActivityInterval(0, 100 * ms), ActivityInterval(1000 * ms, 1100 * ms)],
    )
    blocks = np.array([0, 50, 500, 1000, 1001, 1090], dtype=np.int64) * ms
    resampled = resample_trajectory_to_block_times(trajectory, blocks, activity_fade_ms=0.0)
    np.testing.assert_allclose(resampled.listener_azimuth_deg[[0, 1]], [0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(resampled.listener_azimuth_deg[[3, 4, 5]], [90.0, 90.0, 90.0], atol=1e-9)
    p = BlockDirectionProvenance
    assert resampled.direction_provenance.tolist() == [
        p.HELD_AT_ACTIVITY_EDGE, p.HELD_AT_ACTIVITY_EDGE, p.INACTIVE, p.HELD_AT_ACTIVITY_EDGE, p.HELD_AT_ACTIVITY_EDGE, p.HELD_AT_ACTIVITY_EDGE,
    ]
    assert resampled.activity_gain.tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    # Inactive blocks keep a deterministic pan between the two calls (gain 0).
    assert 0.0 < resampled.listener_azimuth_deg[2] < 90.0


def test_activity_interval_without_samples_is_flagged():
    trajectory = _bearing_trajectory(
        [TimedNodeLocalBearing(0, 10.0, 0.0)], [ActivityInterval(0, 100), ActivityInterval(500, 600)]
    )
    resampled = resample_trajectory_to_block_times(trajectory, [50, 550], activity_fade_ms=0.0)
    assert resampled.direction_provenance[1] == BlockDirectionProvenance.NO_SAMPLE_IN_ACTIVITY_INTERVAL
    assert resampled.provenance_counts()["no_sample_in_activity_interval"] == 1
    assert resampled.listener_azimuth_deg[1] == pytest.approx(10.0)


def test_raised_cosine_fade_at_activity_edges():
    ms = 1_000_000
    interval = ActivityInterval(0, 100 * ms)
    times = np.array([-5, 0, 10, 20, 50, 90, 95, 99, 100], dtype=np.int64) * ms
    gain = activity_gain_at_times(times, [interval], activity_fade_ms=20.0)
    expected = [0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 0.5 - 0.5 * np.cos(np.pi * 0.25), 0.5 - 0.5 * np.cos(np.pi * 0.05), 0.0]
    np.testing.assert_allclose(gain, expected, atol=1e-12)


def test_short_interval_fade_peaks_below_unity():
    ms = 1_000_000
    gain = activity_gain_at_times(np.array([10 * ms]), [ActivityInterval(0, 20 * ms)], activity_fade_ms=40.0)
    # Midpoint is 10 ms from either edge of a 40 ms ramp: ramp 0.25, never reaching unity.
    assert gain[0] == pytest.approx(0.5 - 0.5 * np.cos(np.pi * 0.25))


def test_overlapping_intervals_merge():
    merged = merge_activity_intervals([ActivityInterval(50, 80), ActivityInterval(0, 60), ActivityInterval(80, 90), ActivityInterval(200, 200)])
    assert merged == (ActivityInterval(0, 90),)


def test_resampling_rejects_missing_activity_and_opposite_samples():
    no_activity = _bearing_trajectory([TimedNodeLocalBearing(0, 0.0, 0.0)], [])
    with pytest.raises(ValueError, match="activity"):
        resample_trajectory_to_block_times(no_activity, [0], activity_fade_ms=0.0)
    opposite = _bearing_trajectory(
        [TimedNodeLocalBearing(0, 0.0, 0.0), TimedNodeLocalBearing(100, 180.0, 0.0)], [ActivityInterval(0, 200)]
    )
    with pytest.raises(ValueError, match="opposite"):
        resample_trajectory_to_block_times(opposite, [50], activity_fade_ms=0.0)
