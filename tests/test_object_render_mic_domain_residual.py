"""Microphone-domain residual: bed + re-projected stems reproduce the capture (R4)."""

from __future__ import annotations

import numpy as np

from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.mic_domain_residual import StemReprojectionInput, reprojected_stem_microphone_signals
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.steering_vectors import ArraySteeringGeometry, frame_center_times_ns, source_positions_at_times
from minimappr.object_render.stft_block_processing import StftFrameGrid
from tests.object_render_simulation import (
    MICROPHONE_POSITIONS_M,
    NODE_ID,
    SAMPLE_RATE_HZ,
    START_TIME_NS,
    band_limited_noise,
    energy_db,
    extraction_config,
    gated_signal,
    render_source_to_microphones,
    source_position,
    static_trajectory,
)

FLOAT32_RECONSTRUCTION_ATOL = 1e-5
BED_DROP_GATE_DB = 20.0


def _extract(mixture, trajectories):
    return LcmvMultiSourceExtractor(extraction_config()).extract(
        node_id=NODE_ID,
        microphone_signals=mixture,
        sample_rate_hz=SAMPLE_RATE_HZ,
        start_time_ns=START_TIME_NS,
        microphone_positions_node_local_m=MICROPHONE_POSITIONS_M,
        trajectories=trajectories,
    )


def _two_source_scene():
    rng = np.random.default_rng(2)
    sample_count = 2 * SAMPLE_RATE_HZ
    spans = {"a": [(0.2, 1.3)], "b": [(0.8, 1.9)]}
    directions = {"a": (30.0, 10.0), "b": (-70.0, 25.0)}
    dry = {key: gated_signal(band_limited_noise(rng, sample_count, 1000.0, 9000.0), spans[key]) for key in spans}
    images = {key: render_source_to_microphones(dry[key], source_position(*directions[key], 4.0)) for key in spans}
    noise = 1e-3 * rng.standard_normal((4, sample_count))
    mixture = (images["a"] + images["b"] + noise).astype(np.float32)
    trajectories = tuple(static_trajectory(key, *directions[key], 4.0, spans[key]) for key in spans)
    return mixture, trajectories, images, noise


def test_residual_plus_reprojected_stems_equals_input() -> None:
    mixture, trajectories, _, _ = _two_source_scene()
    result = _extract(mixture, trajectories)
    config, tuning = extraction_config(), LcmvExtractorTuning()
    grid = StftFrameGrid(config.stft_size, config.stft_hop, mixture.shape[1])
    geometry = ArraySteeringGeometry(MICROPHONE_POSITIONS_M, grid.bin_frequencies_hz(SAMPLE_RATE_HZ), tuning.speed_of_sound_mps)
    frame_times = frame_center_times_ns(grid.frame_center_samples(np.arange(grid.frame_count)), START_TIME_NS, SAMPLE_RATE_HZ)
    reprojected = sum(
        reprojected_stem_microphone_signals(
            StemReprojectionInput(stem.samples, source_positions_at_times(trajectory, frame_times)),
            grid,
            geometry,
            tuning.frames_per_block,
        )
        for stem, trajectory in zip(result.stems, trajectories)
    )
    assert result.report.residual_bed_mic_domain is True
    assert result.residual_microphone_signals.dtype == np.float32
    np.testing.assert_allclose(result.residual_microphone_signals + reprojected, mixture, atol=FLOAT32_RECONSTRUCTION_ATOL)


def test_zero_sources_residual_is_the_input() -> None:
    mixture, _, _, _ = _two_source_scene()
    result = _extract(mixture, ())
    assert result.stems == () and result.report.stems == ()
    np.testing.assert_array_equal(result.residual_microphone_signals, mixture)
    assert result.report.notes == ("no sources: residual equals the input",)


def test_residual_removes_the_sources_in_their_band() -> None:
    mixture, trajectories, images, noise = _two_source_scene()
    residual = _extract(mixture, trajectories).residual_microphone_signals
    both_active = slice(int(0.9 * SAMPLE_RATE_HZ), int(1.2 * SAMPLE_RATE_HZ))
    bed_drop = energy_db(mixture[:, both_active]) - energy_db(residual[:, both_active])
    assert bed_drop >= BED_DROP_GATE_DB, bed_drop
    # What is left is the background, not a distorted copy of the sources.
    assert energy_db(residual[:, both_active] - noise[:, both_active]) < energy_db(noise[:, both_active]) + 3.0
