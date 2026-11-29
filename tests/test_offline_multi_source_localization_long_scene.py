"""Short versions of R13's long two-bird session through the offline localizer + linking.

R13's 30-minute run (``test_recording_render_pipeline_integration_long.py``) found ~98 offline
tracks for two birds: the 1.5-6 kHz synthetic songs' narrowband 6.0-6.6 kHz onset frames
localized to the 5 cm tetra's grating twin of the north-east bird (~130 deg az, -36 deg el).
The same scene (same builder constants, in memory, no raw store) is rendered here for a few
minutes: periodic callers (every 5 s, R13's schedule) and sparse callers (10-60 s gaps, which
outlive the 8 s link gap and need re-identification) must each give exactly two tracks.
"""

from __future__ import annotations

import numpy as np

from minimappr.config import Settings
from minimappr.core.offline_multi_source_localization import (
    REJECTION_SPATIAL_ALIAS_AMBIGUOUS,
    OfflineMultiSourceLocalizationConfig,
    in_memory_audio_blocks,
    localize_offline_node_sources,
)
from minimappr.core.offline_source_track_linking import link_offline_source_tracks
from minimappr.core.offline_source_track_stitching import STITCH_KIND_REIDENTIFICATION
from tests.object_render_simulation import CENTRED_POSITIONS_M, band_limited_noise, render_source_to_microphones
from tests.recording_render_integration_support import SAMPLE_RATE_HZ, SENSOR_NOISE_RMS, SOURCE_RMS, SyntheticNode

NODE = SyntheticNode("tetra-long", (0.0, 0.0, 1.5))
# R13's long-session birds, call length, schedule and band.
BIRD_POSITIONS_M = {"long-a": (8.0, 6.0, 2.5), "long-b": (-5.0, -9.0, 1.0)}
CALL_OFFSETS_SECONDS = {"long-a": 1.0, "long-b": 3.5}
CALL_SECONDS = 1.2
CALL_PERIOD_SECONDS = 5.0
SONG_BAND_HZ = (1500.0, 6000.0)
SPARSE_GAP_RANGE_SECONDS = (10.0, 60.0)
PERIODIC_SCENE_SECONDS = 120.0
SPARSE_SCENE_SECONDS = 300.0
ALIAS_PROBE_SCENE_SECONDS = 60.0
SPEED_OF_SOUND_MPS = 343.0
BLOCK_SAMPLE_COUNT = 48_000
AZIMUTH_TOLERANCE_DEG = 5.0
PHANTOM_DIRECTION_DEG = (130.0, -36.0)
PHANTOM_MATCH_DEG = 10.0


def build_two_bird_session(duration_s: float, *, sparse: bool, seed: int = 1800) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample_count = int(duration_s * SAMPLE_RATE_HZ)
    capture = rng.standard_normal((4, sample_count)) * SENSOR_NOISE_RMS
    call_samples = int(CALL_SECONDS * SAMPLE_RATE_HZ)
    for source_id, position in BIRD_POSITIONS_M.items():
        relative = NODE.centroid_relative_position(position)
        call_start_s = CALL_OFFSETS_SECONDS[source_id]
        while int(call_start_s * SAMPLE_RATE_HZ) + call_samples <= sample_count:
            first = int(call_start_s * SAMPLE_RATE_HZ)
            song = band_limited_noise(rng, call_samples, *SONG_BAND_HZ) * SOURCE_RMS * np.hanning(call_samples)
            capture[:, first : first + call_samples] += render_source_to_microphones(song, relative, CENTRED_POSITIONS_M)
            call_start_s += float(rng.uniform(*SPARSE_GAP_RANGE_SECONDS)) if sparse else CALL_PERIOD_SECONDS
    return capture


def localize_session(capture: np.ndarray, config: OfflineMultiSourceLocalizationConfig = OfflineMultiSourceLocalizationConfig()):
    return localize_offline_node_sources(
        node_id=NODE.node_id,
        audio_blocks=in_memory_audio_blocks(capture, start_time_ns=0, sample_rate_hz=SAMPLE_RATE_HZ,
                                            block_sample_count=BLOCK_SAMPLE_COUNT),
        microphone_positions_node_local_m=CENTRED_POSITIONS_M,
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=SPEED_OF_SOUND_MPS,
        base_onset_clustering_config=Settings().onset_srp_clustering_config(),
        config=config,
    )


def _angular_distance_deg(azimuth_a: float, azimuth_b: float) -> float:
    return abs((azimuth_a - azimuth_b + 180.0) % 360.0 - 180.0)


def _total_rejections(localization, reason: str) -> int:
    return sum(report.rejection_counts.get(reason, 0) for report in localization.span_reports)


def _is_phantom(detection) -> bool:
    return (_angular_distance_deg(detection.azimuth_deg, PHANTOM_DIRECTION_DEG[0]) <= PHANTOM_MATCH_DEG
            and abs(detection.elevation_deg - PHANTOM_DIRECTION_DEG[1]) <= PHANTOM_MATCH_DEG)


def assert_one_track_per_bird(linking) -> None:
    truths = {source_id: NODE.listener_direction_deg(position)[0] for source_id, position in BIRD_POSITIONS_M.items()}
    assert len(linking.confirmed_tracks) == len(truths), [
        (track.track_id, round(track.mean_azimuth_deg), len(track.detection_ids)) for track in linking.confirmed_tracks
    ]
    matched = {
        min(truths, key=lambda source_id: _angular_distance_deg(track.mean_azimuth_deg, truths[source_id])): track
        for track in linking.confirmed_tracks
    }
    assert set(matched) == set(truths)
    for source_id, track in matched.items():
        azimuth_errors = [_angular_distance_deg(bearing.azimuth_deg, truths[source_id]) for bearing in track.bearings]
        assert float(np.median(azimuth_errors)) <= AZIMUTH_TOLERANCE_DEG, (source_id, track.mean_azimuth_deg)


def test_periodic_callers_give_two_tracks_and_alias_frames_are_rejected_and_counted():
    localization = localize_session(build_two_bird_session(PERIODIC_SCENE_SECONDS, sparse=False))
    assert_one_track_per_bird(link_offline_source_tracks(localization))
    assert _total_rejections(localization, REJECTION_SPATIAL_ALIAS_AMBIGUOUS) > 0
    assert not any(_is_phantom(detection) for detection in localization.detections)


def test_without_the_alias_check_the_phantom_direction_returns():
    """Reproduces R13's failure on a minute of the scene: the check is what removes the phantom."""
    capture = build_two_bird_session(ALIAS_PROBE_SCENE_SECONDS, sparse=False)
    unchecked = localize_session(capture, OfflineMultiSourceLocalizationConfig(reject_spatially_aliased_detections=False))
    assert sum(_is_phantom(detection) for detection in unchecked.detections) >= 2
    assert _total_rejections(unchecked, REJECTION_SPATIAL_ALIAS_AMBIGUOUS) == 0


def test_sparse_callers_are_re_identified_across_long_gaps():
    localization = localize_session(build_two_bird_session(SPARSE_SCENE_SECONDS, sparse=True))
    linking = link_offline_source_tracks(localization)
    assert_one_track_per_bird(linking)
    assert any(stitch.kind == STITCH_KIND_REIDENTIFICATION for stitch in linking.fragment_stitches)
    assert all(len(track.fragment_track_ids) > 1 for track in linking.confirmed_tracks)

