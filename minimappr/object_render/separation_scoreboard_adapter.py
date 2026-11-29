"""Runs the R4 LCMV extractor as a separation-scoreboard ``SceneSeparator`` (M5 contract).

Inputs a blind separator may use (``oracle_reference_separators`` docstring): the array
geometry and the ground-truth trajectories, standing in for what the offline localizer
(M7) will hand the recording pipeline. Stems are never read for the estimate.

- Node pose: positioned at the capsule centroid, unrotated (scenes are unrotated, enforced
  by ``separation_scene_rendering``), so node-local = site - centroid; trajectories go
  through R5's ``source_trajectory_from_site_positions`` like the production path will.
- Sources: only ``scored_source_ids`` get trajectories (the catalog's "tracked" sources);
  ambience segments are point emitters in the sim but would never be localized as tracks,
  so they are interference the covariance must absorb, not targets or explicit nulls.
- Activity: each emission interval shifted by its propagation delay to the centroid.
- Alignment: the extractor outputs the source as heard at the capsule centroid; the
  scoreboard scores against the reference capsule's image (scale- but not delay-invariant),
  so each estimate is re-delayed per STFT frame by ``(r_ref - r_centroid) / c``.
- Config: ``default_object_extraction_config()`` (the Settings defaults), speed of sound
  from the scene.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy import signal as scipy_signal

from minimappr.object_render.extractor_tuning import LcmvExtractorTuning, default_object_extraction_config
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    TimedSitePosition,
    source_trajectory_from_site_positions,
)
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.steering_vectors import frame_center_times_ns, source_positions_at_times
from minimappr.object_render.types import ActivityInterval, SourceTrajectory, TrajectoryOrigin

NANOSECONDS_PER_SECOND = 1_000_000_000
# Sample 0 of the scene mixture is extractor time 0.
EXTRACTOR_START_TIME_NS = 0
STFT_WINDOW = "hann"


def _session_seconds_to_extractor_ns(session_seconds: float, ground_truth) -> int:
    return int(round((session_seconds - ground_truth.audio_start_session_seconds) * NANOSECONDS_PER_SECOND))


def ground_truth_source_trajectory(source_id: str, ground_truth, node_pose: NodePose) -> SourceTrajectory:
    source = ground_truth.stem_bundle.source(source_id)
    rows = source.trajectory_rows_seconds()
    centroid = np.asarray(node_pose.position_site_m, dtype=np.float64)
    positions = [
        TimedSitePosition(
            time_ns=_session_seconds_to_extractor_ns(float(row[0]), ground_truth),
            position_site_m=(float(row[1]), float(row[2]), float(row[3])),
        )
        for row in rows
    ]
    activity = []
    for start_s, end_s in source.emission_intervals_seconds():
        start_position = np.array([np.interp(start_s, rows[:, 0], rows[:, axis]) for axis in (1, 2, 3)])
        end_position = np.array([np.interp(end_s, rows[:, 0], rows[:, axis]) for axis in (1, 2, 3)])
        start_lag_s = float(np.linalg.norm(start_position - centroid)) / ground_truth.speed_of_sound_mps
        end_lag_s = float(np.linalg.norm(end_position - centroid)) / ground_truth.speed_of_sound_mps
        activity.append(
            ActivityInterval(
                _session_seconds_to_extractor_ns(start_s + start_lag_s, ground_truth),
                _session_seconds_to_extractor_ns(end_s + end_lag_s, ground_truth),
            )
        )
    return source_trajectory_from_site_positions(
        source_id=source_id,
        track_id=None,
        # Ground truth stands in for the offline localizer's output (M7).
        origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
        positions=positions,
        activity_intervals=activity,
        node_pose=node_pose,
    )


def _align_centroid_estimate_to_reference_capsule(
    estimate: NDArray[np.float32],
    trajectory: SourceTrajectory,
    reference_capsule_node_local_m: NDArray[np.float64],
    speed_of_sound_mps: float,
    sample_rate_hz: int,
    stft_size: int,
    stft_hop: int,
) -> NDArray[np.float64]:
    frequencies_hz, frame_times_s, spectra = scipy_signal.stft(
        np.asarray(estimate, dtype=np.float64), fs=sample_rate_hz, window=STFT_WINDOW,
        nperseg=stft_size, noverlap=stft_size - stft_hop, boundary="zeros", padded=True,
    )
    frame_times_ns = frame_center_times_ns(frame_times_s * sample_rate_hz, EXTRACTOR_START_TIME_NS, sample_rate_hz)
    positions = source_positions_at_times(trajectory, frame_times_ns)
    centroid_distance_m = np.linalg.norm(positions, axis=1)
    reference_distance_m = np.linalg.norm(positions - reference_capsule_node_local_m[None, :], axis=1)
    delay_s = (reference_distance_m - centroid_distance_m) / speed_of_sound_mps
    gain = centroid_distance_m / reference_distance_m
    aligned = spectra * gain[None, :] * np.exp(-2j * np.pi * frequencies_hz[:, None] * delay_s[None, :])
    _, audio = scipy_signal.istft(
        aligned, fs=sample_rate_hz, window=STFT_WINDOW, nperseg=stft_size, noverlap=stft_size - stft_hop, boundary=True
    )
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size < estimate.size:
        audio = np.pad(audio, (0, estimate.size - audio.size))
    return audio[: estimate.size]


def lcmv_scoreboard_separation(mixture: np.ndarray, ground_truth) -> dict[str, np.ndarray]:
    sensor_positions_m = np.asarray(ground_truth.sensor_positions_m, dtype=np.float64)
    centroid = sensor_positions_m.mean(axis=0)
    node_pose = NodePose(
        node_id=ground_truth.node_id,
        position_site_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
        orientation=None,
    )
    microphone_positions_node_local_m = sensor_positions_m - centroid
    trajectories = tuple(
        ground_truth_source_trajectory(source_id, ground_truth, node_pose) for source_id in ground_truth.scored_source_ids
    )
    config = default_object_extraction_config()
    extractor = LcmvMultiSourceExtractor(
        config, replace(LcmvExtractorTuning(), speed_of_sound_mps=float(ground_truth.speed_of_sound_mps))
    )
    result = extractor.extract(
        node_id=ground_truth.node_id,
        microphone_signals=np.asarray(mixture, dtype=np.float32),
        sample_rate_hz=int(ground_truth.sample_rate_hz),
        start_time_ns=EXTRACTOR_START_TIME_NS,
        microphone_positions_node_local_m=microphone_positions_node_local_m,
        trajectories=trajectories,
    )
    stems = {stem.source_id: stem for stem in result.stems}
    trajectory_by_source = {trajectory.source_id: trajectory for trajectory in trajectories}
    reference_capsule = microphone_positions_node_local_m[ground_truth.reference_channel]
    return {
        source_id: _align_centroid_estimate_to_reference_capsule(
            stems[source_id].samples,
            trajectory_by_source[source_id],
            reference_capsule,
            float(ground_truth.speed_of_sound_mps),
            int(ground_truth.sample_rate_hz),
            config.stft_size,
            config.stft_hop,
        )
        for source_id in ground_truth.scored_source_ids
    }
