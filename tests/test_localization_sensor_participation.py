"""Per-channel solve participation (core/localization_sensor_participation.py).

A channel joins a solve on the array-wide ``trigger_rms x multiplier`` bar OR
on its own event SNR over the floor it showed at ingest, so a mic that reads
consistently quieter but still carries the event (the 2026-12-07 tetra's apex
mic) keeps single-node solves in the full_3d tier. Dead and faulty-clipping
channels stay out; faint far events are never newly blocked.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.core.localization_sensor_participation import (
    FrameChannelLevels,
    SensorLevelTracker,
    SensorParticipationConfig,
    measure_frame_channel_levels,
    peak_block_rms,
    select_participating_sensors,
)
from minimappr.core.sensor_participation_settings import (
    SENSOR_PARTICIPATION_SETTING_KEYS,
    sensor_participation_config_from_settings,
    sensor_participation_setting_errors,
)
from minimappr.config import Settings

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
FRAME_NS = int(FRAME_SECONDS * 1_000_000_000)
NOISE_RMS = 0.002
EVENT_RMS = 0.05
WEAK_CHANNEL_ATTENUATION_DB = 15.0
SENSOR_IDS = ("tetra:0", "tetra:1", "tetra:2", "tetra:3")
NODE_IDS = {sensor_id: "tetra" for sensor_id in SENSOR_IDS}
# trigger_rms 0.03 x the shipped 0.45 multiplier.
ABSOLUTE_THRESHOLD_RMS = 0.03 * 0.45


def _config(**overrides) -> SensorParticipationConfig:
    return dataclasses.replace(sensor_participation_config_from_settings(Settings()), **overrides)


def _warmed_tracker(config: SensorParticipationConfig, seconds: float = 3.0, *, seed: int = 1) -> SensorLevelTracker:
    tracker = SensorLevelTracker(config)
    rng = np.random.default_rng(seed)
    frame_end_ns = 1_000_000_000
    for _ in range(int(seconds / FRAME_SECONDS)):
        noise = rng.normal(0.0, NOISE_RMS, size=(len(SENSOR_IDS), FRAME_SAMPLES))
        tracker.observe_frame(
            sensor_ids=SENSOR_IDS,
            channel_levels=measure_frame_channel_levels(noise, noise, config.clipping_full_scale_fraction),
            frame_seconds=FRAME_SECONDS,
            frame_end_ns=frame_end_ns,
        )
        frame_end_ns += FRAME_NS
    return tracker


def _event_windows(channel_gains: dict[str, float], *, event_rms: float = EVENT_RMS, seed: int = 2) -> dict[str, np.ndarray]:
    """A 40 ms window: one noise frame, then a coherent broadband event frame
    scaled per channel (gain 0 = the channel carries noise only)."""
    rng = np.random.default_rng(seed)
    source = rng.normal(0.0, event_rms, size=FRAME_SAMPLES)
    windows: dict[str, np.ndarray] = {}
    for sensor_id in SENSOR_IDS:
        noise = rng.normal(0.0, NOISE_RMS, size=2 * FRAME_SAMPLES)
        noise[FRAME_SAMPLES:] += channel_gains[sensor_id] * source
        windows[sensor_id] = noise.astype(np.float32)
    return windows


def _select(windows, tracker, *, window_start_ns: int = 0, window_end_ns: int = 1):
    energies = {sensor_id: float(np.sqrt(np.mean(np.square(window)))) for sensor_id, window in windows.items()}
    return select_participating_sensors(
        energies=energies,
        windows=windows,
        sample_rate_hz=SAMPLE_RATE_HZ,
        absolute_threshold_rms=ABSOLUTE_THRESHOLD_RMS,
        level_tracker=tracker,
        sensor_node_ids=NODE_IDS,
        window_start_ns=window_start_ns,
        window_end_ns=window_end_ns,
    )


WEAK_GAIN = 10.0 ** (-WEAK_CHANNEL_ATTENUATION_DB / 20.0)


def test_floor_tracks_each_channel_noise_level() -> None:
    tracker = _warmed_tracker(_config())
    for sensor_id in SENSOR_IDS:
        floor_rms = tracker.floor_rms(sensor_id)
        assert floor_rms is not None
        # Lower-envelope floor: just under the steady noise RMS.
        assert 0.7 * NOISE_RMS < floor_rms <= 1.05 * NOISE_RMS


def test_quiet_but_coherent_channel_is_kept_where_the_array_bar_dropped_it() -> None:
    windows = _event_windows({"tetra:0": 1.0, "tetra:1": 1.0, "tetra:2": WEAK_GAIN, "tetra:3": 1.0})
    legacy = _select(windows, None)
    assert "tetra:2" not in legacy.selected_ids, "precondition: the array-wide bar drops the weak mic"

    decision = _select(windows, _warmed_tracker(_config()))

    assert decision.selected_ids == list(SENSOR_IDS)
    assert decision.own_floor_admitted_ids == ("tetra:2",)
    assert decision.event_snr_db_by_sensor["tetra:2"] >= _config().event_snr_db


def test_dead_channel_carrying_only_its_noise_floor_stays_excluded() -> None:
    windows = _event_windows({"tetra:0": 1.0, "tetra:1": 1.0, "tetra:2": 0.0, "tetra:3": 1.0})

    decision = _select(windows, _warmed_tracker(_config()))

    assert decision.selected_ids == ["tetra:0", "tetra:1", "tetra:3"]
    assert decision.event_snr_db_by_sensor["tetra:2"] < _config().event_snr_db


def test_digitally_silent_channel_stays_excluded() -> None:
    config = _config()
    tracker = SensorLevelTracker(config)
    rng = np.random.default_rng(3)
    for frame_index in range(int(3.0 / FRAME_SECONDS)):
        frame = rng.normal(0.0, NOISE_RMS, size=(len(SENSOR_IDS), FRAME_SAMPLES))
        frame[2] = 0.0
        tracker.observe_frame(
            sensor_ids=SENSOR_IDS,
            channel_levels=measure_frame_channel_levels(frame, frame, config.clipping_full_scale_fraction),
            frame_seconds=FRAME_SECONDS,
            frame_end_ns=(frame_index + 1) * FRAME_NS,
        )
    windows = _event_windows({"tetra:0": 1.0, "tetra:1": 1.0, "tetra:2": 0.0, "tetra:3": 1.0})
    windows["tetra:2"] = np.zeros_like(windows["tetra:2"])

    decision = _select(windows, tracker)

    assert tracker.floor_rms("tetra:2") is None
    assert "tetra:2" not in decision.selected_ids


def test_faint_far_event_under_the_array_bar_keeps_every_live_channel() -> None:
    # Every channel under the absolute bar but well over its own floor.
    faint_event_rms = 0.012
    windows = _event_windows({sensor_id: 1.0 for sensor_id in SENSOR_IDS}, event_rms=faint_event_rms)
    assert _select(windows, None).selected_ids == [], "precondition: the array bar admits none"

    decision = _select(windows, _warmed_tracker(_config()))

    assert decision.selected_ids == list(SENSOR_IDS)


def test_every_channel_the_array_bar_keeps_is_still_kept() -> None:
    """OR, never replace: a loud source that has lifted every floor (a hovering
    drone past the rise time) keeps its channels on the absolute bar."""
    config = _config()
    tracker = SensorLevelTracker(config)
    rng = np.random.default_rng(4)
    for frame_index in range(int(3.0 / FRAME_SECONDS)):
        loud = rng.normal(0.0, EVENT_RMS, size=(len(SENSOR_IDS), FRAME_SAMPLES))
        tracker.observe_frame(
            sensor_ids=SENSOR_IDS,
            channel_levels=measure_frame_channel_levels(loud, loud, config.clipping_full_scale_fraction),
            frame_seconds=FRAME_SECONDS,
            frame_end_ns=(frame_index + 1) * FRAME_NS,
        )
    windows = {sensor_id: rng.normal(0.0, EVENT_RMS, size=2 * FRAME_SAMPLES) for sensor_id in SENSOR_IDS}

    decision = _select(windows, tracker)

    assert decision.selected_ids == list(SENSOR_IDS)
    assert decision.own_floor_admitted_ids == ()


def test_without_a_warmed_floor_only_the_array_bar_applies() -> None:
    windows = _event_windows({"tetra:0": 1.0, "tetra:1": 1.0, "tetra:2": WEAK_GAIN, "tetra:3": 1.0})
    cold = _warmed_tracker(_config(), seconds=0.5)

    assert cold.floor_rms("tetra:2") is None
    assert _select(windows, cold).selected_ids == _select(windows, None).selected_ids


def _tracker_with_clipping(clipped_sensor_ids: set[str]) -> SensorLevelTracker:
    config = _config()
    tracker = _warmed_tracker(config)
    clipped_fraction = tuple(1.0 if sensor_id in clipped_sensor_ids else 0.0 for sensor_id in SENSOR_IDS)
    tracker.observe_frame(
        sensor_ids=SENSOR_IDS,
        channel_levels=FrameChannelLevels(processed_rms=(EVENT_RMS,) * len(SENSOR_IDS), raw_clipped_sample_fraction=clipped_fraction),
        frame_seconds=FRAME_SECONDS,
        frame_end_ns=10_000_000_000,
    )
    return tracker


def test_a_channel_clipping_while_its_siblings_do_not_is_excluded() -> None:
    windows = _event_windows({sensor_id: 1.0 for sensor_id in SENSOR_IDS})
    tracker = _tracker_with_clipping({"tetra:1"})

    decision = _select(windows, tracker, window_start_ns=9_990_000_000, window_end_ns=10_000_000_000)

    assert decision.selected_ids == ["tetra:0", "tetra:2", "tetra:3"]
    assert decision.clipping_excluded_ids == ("tetra:1",)
    # Outside the clipped run the channel is back.
    later = _select(windows, tracker, window_start_ns=20_000_000_000, window_end_ns=20_040_000_000)
    assert later.selected_ids == list(SENSOR_IDS)


def test_array_wide_clipping_from_a_close_loud_source_keeps_every_channel() -> None:
    windows = _event_windows({sensor_id: 1.0 for sensor_id in SENSOR_IDS})
    tracker = _tracker_with_clipping(set(SENSOR_IDS))

    decision = _select(windows, tracker, window_start_ns=9_990_000_000, window_end_ns=10_000_000_000)

    assert decision.selected_ids == list(SENSOR_IDS)
    assert decision.clipping_excluded_ids == ()


def test_clipping_is_measured_on_raw_samples_not_processed() -> None:
    raw = np.zeros((2, FRAME_SAMPLES), dtype=np.float32)
    raw[0, :10] = 1.0
    processed = raw * 0.1  # preprocessing gain moved full scale
    levels = measure_frame_channel_levels(raw, processed, 0.999)
    assert levels.raw_clipped_sample_fraction == pytest.approx((10 / FRAME_SAMPLES, 0.0))
    assert levels.processed_rms[0] == pytest.approx(float(np.sqrt(np.mean(np.square(processed[0], dtype=np.float64)))))


def test_digital_silence_frames_do_not_pull_the_floor_down() -> None:
    config = _config()
    tracker = _warmed_tracker(config)
    floor_before = tracker.floor_rms("tetra:0")
    silence = np.zeros((len(SENSOR_IDS), FRAME_SAMPLES))
    for _ in range(50):
        tracker.observe_frame(
            sensor_ids=SENSOR_IDS,
            channel_levels=measure_frame_channel_levels(silence, silence, config.clipping_full_scale_fraction),
            frame_seconds=FRAME_SECONDS,
            frame_end_ns=None,
        )
    assert tracker.floor_rms("tetra:0") == pytest.approx(floor_before)


def test_forget_sensors_drops_their_floor() -> None:
    tracker = _warmed_tracker(_config())
    tracker.forget_sensors(["tetra:0"])
    assert tracker.floor_rms("tetra:0") is None
    assert tracker.floor_rms("tetra:1") is not None


def test_peak_block_rms_reads_the_loudest_block() -> None:
    samples = np.zeros(3 * FRAME_SAMPLES + 17)
    samples[FRAME_SAMPLES : 2 * FRAME_SAMPLES] = 0.5
    assert peak_block_rms(samples, SAMPLE_RATE_HZ, FRAME_SECONDS) == pytest.approx(0.5)
    assert peak_block_rms(np.full(10, 0.25), SAMPLE_RATE_HZ, FRAME_SECONDS) == pytest.approx(0.25)


def test_settings_validation_rejects_bad_values() -> None:
    settings = Settings()
    assert sensor_participation_setting_errors(settings) == []
    for key in SENSOR_PARTICIPATION_SETTING_KEYS:
        assert hasattr(settings, key)
    with pytest.raises(ValueError, match="localization_sensor_clipping_sample_fraction"):
        Settings(localization_sensor_clipping_sample_fraction=0.0)
    with pytest.raises(ValueError, match="localization_sensor_noise_floor_rise_seconds"):
        Settings(localization_sensor_noise_floor_rise_seconds=-1.0)
