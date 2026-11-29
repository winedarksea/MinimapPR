"""Waypoint interpolation, sample-domain rescaling and listener polar coordinates."""

from __future__ import annotations

import math

from minimappr.recording_render.render_types import TrackTrajectory


def _scale_trajectory_waypoints(
    trajectories: list[TrackTrajectory],
    from_hz: int,
    to_hz: int,
) -> list[TrackTrajectory]:
    """Scale sample_offset waypoints from one sample rate domain to another."""
    if from_hz == to_hz:
        return trajectories
    scale = to_hz / from_hz
    return [
        TrackTrajectory(
            track_id=t.track_id,
            waypoints=[(int(s * scale), pos) for s, pos in t.waypoints],
            label=t.label,
            tqi=t.tqi,
            label_confidence=t.label_confidence,
            localization_confidence=t.localization_confidence,
        )
        for t in trajectories
    ]


def _scale_trajectory_sample_offsets(
    trajectories: list[TrackTrajectory],
    from_samples: int,
    to_samples: int,
) -> list[TrackTrajectory]:
    if from_samples <= 0 or from_samples == to_samples:
        return trajectories
    scale = to_samples / from_samples
    return [
        TrackTrajectory(
            track_id=t.track_id,
            waypoints=[(max(0, min(to_samples - 1, int(round(s * scale)))), pos) for s, pos in t.waypoints],
            label=t.label,
            tqi=t.tqi,
            label_confidence=t.label_confidence,
            localization_confidence=t.localization_confidence,
        )
        for t in trajectories
    ]


def _build_positions_per_unit(
    trajectories: list[TrackTrajectory],
    n_samples: int,
    samples_per_frame: int,
) -> list[dict[int, dict]]:
    """Build per-temporal-unit object position dictionaries (in OUTPUT_RATE_HZ domain)."""
    n_frames = (n_samples + samples_per_frame - 1) // samples_per_frame
    positions_per_unit: list[dict[int, dict]] = [{} for _ in range(n_frames)]

    for obj_idx, traj in enumerate(trajectories):
        if not traj.waypoints:
            continue
        for fi in range(n_frames):
            sample_start = fi * samples_per_frame
            sample_end = min(n_samples - 1, sample_start + samples_per_frame - 1)
            start_xyz = _interpolate_waypoints(traj.waypoints, sample_start)
            end_xyz = _interpolate_waypoints(traj.waypoints, sample_end)
            az, el, dist = _xyz_to_spherical(start_xyz)
            end_az, end_el, end_dist = _xyz_to_spherical(end_xyz)
            positions_per_unit[fi][obj_idx] = {
                "azimuth_deg": az,
                "elevation_deg": el,
                "distance_norm": min(1.0, max(0.0, dist / 30.0)),
                "end_azimuth_deg": end_az,
                "end_elevation_deg": end_el,
                "end_distance_norm": min(1.0, max(0.0, end_dist / 30.0)),
            }

    return positions_per_unit


def _interpolate_waypoints(
    waypoints: list[tuple[int, tuple[float, float, float]]], sample: int
) -> tuple[float, float, float]:
    if not waypoints:
        return (1.0, 0.0, 0.0)
    if len(waypoints) == 1 or sample <= waypoints[0][0]:
        return waypoints[0][1]
    if sample >= waypoints[-1][0]:
        return waypoints[-1][1]
    for i in range(len(waypoints) - 1):
        s0, p0 = waypoints[i]
        s1, p1 = waypoints[i + 1]
        if s0 <= sample <= s1:
            t = (sample - s0) / max(s1 - s0, 1)
            return (
                p0[0] + t * (p1[0] - p0[0]),
                p0[1] + t * (p1[1] - p0[1]),
                p0[2] + t * (p1[2] - p0[2]),
            )
    return waypoints[-1][1]


def _xyz_to_spherical(
    pos: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Convert Cartesian room coords to (azimuth_deg, elevation_deg, distance_m)."""
    x, y, z = pos
    dist = math.sqrt(x * x + y * y + z * z)
    if dist < 1e-9:
        return 0.0, 0.0, 0.0
    az = math.degrees(math.atan2(y, x))
    el = math.degrees(math.asin(z / dist))
    return az, el, dist
