"""Per-channel solve participation (core/localization_sensor_participation.py,
core/sensor_level_tracker.py).

A channel joins a solve on the array-wide ``trigger_rms x multiplier`` bar OR
on its own event SNR at its node siblings' event blocks, so a mic that reads
consistently quieter but still carries the event (the 2026-12-07 tetra's apex
mic) keeps single-node solves in the full_3d tier. Dead and faulty-clipping
channels stay out; faint far events are never newly blocked; noise-only
admission does not grow with the window length.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.api.binary_ingest_sections import AudioSampleFormat, decoded_full_scale_of
from minimappr.config import Settings
from minimappr.core.localization_sensor_participation import (
    SensorParticipationDecision,
    finalize_solve_sensor_selection,
    select_participating_sensors,
    window_block_mean_squares,
)
from minimappr.core.sensor_level_tracker import (
    FrameChannelLevels,
    SensorLevelTracker,
    SensorParticipationConfig,
    measure_frame_channel_levels,
)
from minimappr.core.sensor_participation_settings import (
    SENSOR_PARTICIPATION_SETTING_KEYS,
    sensor_participation_config_from_settings,
    sensor_participation_setting_errors,
)

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
FRAME_NS = int(FRAME_SECONDS * 1_000_000_000)
NOISE_RMS = 0.002
EVENT_RMS = 0.05
WEAK_GAIN = 10.0 ** (-15.0 / 20.0)
SENSOR_IDS = ("tetra:0", "tetra:1", "tetra:2", "tetra:3")
NODE_IDS = {sensor_id: "tetra" for sensor_id in SENSOR_IDS}
# trigger_rms 0.03 x the shipped 0.45 multiplier.
ABSOLUTE_THRESHOLD_RMS = 0.03 * 0.45
FULL_SCALE_CLIP_LEVEL = 0.999


def _config(**overrides) -> SensorParticipationConfig:
    return dataclasses.replace(sensor_participation_config_from_settings(Settings()), **overrides)


def _levels(frame: np.ndarray, config: SensorParticipationConfig) -> FrameChannelLevels:
    return measure_frame_channel_levels(
        frame, frame, sample_rate_hz=SAMPLE_RATE_HZ, block_seconds=config.event_block_seconds,
        clipping_level=FULL_SCALE_CLIP_LEVEL,
    )


def _noise(rng, block_count: int, fluctuation_db: float = 0.0) -> np.ndarray:
    """Noise with an independent per-channel, per-20 ms-block level (dB normal)."""
    gains = 10.0 ** (fluctuation_db * rng.standard_normal((len(SENSOR_IDS), block_count)) / 20.0)
    samples = rng.standard_normal((len(SENSOR_IDS), block_count, FRAME_SAMPLES)) * NOISE_RMS * gains[:, :, None]
    return samples.reshape(len(SENSOR_IDS), block_count * FRAME_SAMPLES)


def _warmed_tracker(
    config: SensorParticipationConfig, seconds: float = 3.0, *, fluctuation_db: float = 0.0, seed: int = 1
) -> SensorLevelTracker:
    tracker = SensorLevelTracker(config)
    rng = np.random.default_rng(seed)
    for frame_index in range(int(seconds / FRAME_SECONDS)):
        tracker.observe_frame(
            sensor_ids=SENSOR_IDS,
            channel_levels=_levels(_noise(rng, 1, fluctuation_db), config),
            frame_end_ns=(frame_index + 1) * FRAME_NS,
        )
    return tracker


def _event_windows(
    channel_gains: dict[str, float], *, event_rms: float = EVENT_RMS, block_count: int = 2,
    fluctuation_db: float = 0.0, rng=None,
) -> dict[str, np.ndarray]:
    """Noise blocks, the last one carrying a coherent broadband event scaled per
    channel (gain 0 = the channel carries noise only)."""
    rng = rng if rng is not None else np.random.default_rng(2)
    windows = _noise(rng, block_count, fluctuation_db)
    source = rng.normal(0.0, event_rms, size=FRAME_SAMPLES)
    for channel_index, sensor_id in enumerate(SENSOR_IDS):
        windows[channel_index, -FRAME_SAMPLES:] += channel_gains[sensor_id] * source
    return {sensor_id: windows[channel_index].astype(np.float32) for channel_index, sensor_id in enumerate(SENSOR_IDS)}


def _select(windows, tracker, *, window_start_ns: int = 0, window_end_ns: int = 1, threshold=ABSOLUTE_THRESHOLD_RMS):
    energies = {sensor_id: float(np.sqrt(np.mean(np.square(window)))) for sensor_id, window in windows.items()}
    return select_participating_sensors(
        energies=energies,
        windows=windows,
        sample_rate_hz=SAMPLE_RATE_HZ,
        absolute_threshold_rms=threshold,
        level_snapshot=None if tracker is None else tracker.snapshot(energies, window_start_ns, window_end_ns),
        sensor_node_ids=NODE_IDS,
    )


ALL_LIVE = {sensor_id: 1.0 for sensor_id in SENSOR_IDS}
WEAK_APEX = {"tetra:0": 1.0, "tetra:1": 1.0, "tetra:2": WEAK_GAIN, "tetra:3": 1.0}
DEAD_APEX = {"tetra:0": 1.0, "tetra:1": 1.0, "tetra:2": 0.0, "tetra:3": 1.0}


def test_floor_tracks_each_channel_noise_level() -> None:
    tracker = _warmed_tracker(_config())
    for sensor_id in SENSOR_IDS:
        reference = tracker.noise_reference(sensor_id)
        assert reference is not None
        # Lower-envelope floor: just under the steady noise RMS.
        assert 20 * np.log10(0.7 * NOISE_RMS) < reference.floor_db <= 20 * np.log10(1.05 * NOISE_RMS)
        # Steady noise: the bar is the bare SNR plus a small allowance.
        assert _config().event_snr_db <= reference.admission_excess_db < _config().event_snr_db + 3.0


def test_quiet_but_coherent_channel_is_kept_where_the_array_bar_dropped_it() -> None:
    windows = _event_windows(WEAK_APEX)
    assert "tetra:2" not in _select(windows, None).selected_ids, "precondition: the array bar drops the weak mic"

    decision = _select(windows, _warmed_tracker(_config()))

    assert decision.selected_ids == list(SENSOR_IDS)
    assert decision.own_floor_admitted_ids == ("tetra:2",)


def test_dead_channel_carrying_only_its_noise_floor_stays_excluded() -> None:
    decision = _select(_event_windows(DEAD_APEX), _warmed_tracker(_config()))

    assert decision.selected_ids == ["tetra:0", "tetra:1", "tetra:3"]
    assert decision.anchored_excess_db_by_sensor["tetra:2"] < _config().event_snr_db


def test_digitally_silent_channel_stays_excluded() -> None:
    config = _config()
    tracker = SensorLevelTracker(config)
    rng = np.random.default_rng(3)
    for frame_index in range(int(3.0 / FRAME_SECONDS)):
        frame = _noise(rng, 1)
        frame[2] = 0.0
        tracker.observe_frame(sensor_ids=SENSOR_IDS, channel_levels=_levels(frame, config), frame_end_ns=(frame_index + 1) * FRAME_NS)
    windows = _event_windows(DEAD_APEX)
    windows["tetra:2"] = np.zeros_like(windows["tetra:2"])

    assert tracker.noise_reference("tetra:2") is None
    assert "tetra:2" not in _select(windows, tracker).selected_ids


def test_faint_far_event_under_the_array_bar_keeps_every_live_channel() -> None:
    windows = _event_windows(ALL_LIVE, event_rms=0.012)
    assert _select(windows, None).selected_ids == [], "precondition: the array bar admits none"

    assert _select(windows, _warmed_tracker(_config())).selected_ids == list(SENSOR_IDS)


def test_every_channel_the_array_bar_keeps_is_still_kept() -> None:
    """OR for admission: a loud source that has lifted every floor (a hovering
    drone past the rise time) keeps its channels on the absolute bar."""
    config = _config()
    tracker = SensorLevelTracker(config)
    rng = np.random.default_rng(4)
    for frame_index in range(int(3.0 / FRAME_SECONDS)):
        loud = rng.normal(0.0, EVENT_RMS, size=(len(SENSOR_IDS), FRAME_SAMPLES))
        tracker.observe_frame(sensor_ids=SENSOR_IDS, channel_levels=_levels(loud, config), frame_end_ns=(frame_index + 1) * FRAME_NS)
    windows = {sensor_id: rng.normal(0.0, EVENT_RMS, size=2 * FRAME_SAMPLES) for sensor_id in SENSOR_IDS}

    decision = _select(windows, tracker)

    assert decision.selected_ids == list(SENSOR_IDS)
    assert decision.own_floor_admitted_ids == ()


def test_without_a_warmed_floor_only_the_array_bar_admits() -> None:
    windows = _event_windows(WEAK_APEX)
    cold = _warmed_tracker(_config(), seconds=0.5)

    assert cold.noise_reference("tetra:2") is None
    assert _select(windows, cold).selected_ids == _select(windows, None).selected_ids


@pytest.fixture(scope="module")
def fluctuating_tracker() -> SensorLevelTracker:
    # 3 dB per-block level std: gusty wind / rain-like ambience.
    return _warmed_tracker(_config(), seconds=30.0, fluctuation_db=3.0, seed=11)


@pytest.mark.parametrize("window_seconds", [0.04, 0.5, 2.0])
def test_noise_only_admission_does_not_grow_with_window_length(fluctuating_tracker, window_seconds) -> None:
    """A window-wide peak test admitted noise-only channels more the longer the
    window (max of N blocks). Anchored on the siblings' event blocks, a channel
    is read on a fixed handful of blocks whatever the window."""
    rng = np.random.default_rng(int(window_seconds * 1000))
    block_count = int(round(window_seconds / FRAME_SECONDS))
    trials = 100
    admitted = 0
    for _ in range(trials):
        windows = _noise(rng, block_count, 3.0)
        admitted += len(
            _select({sensor_id: windows[index] for index, sensor_id in enumerate(SENSOR_IDS)}, fluctuating_tracker).own_floor_admitted_ids
        )
    assert admitted / (trials * len(SENSOR_IDS)) <= 0.02


@pytest.mark.parametrize("window_seconds", [0.04, 0.5, 2.0])
def test_weak_channel_and_faint_event_still_admitted_in_fluctuating_noise(fluctuating_tracker, window_seconds) -> None:
    rng = np.random.default_rng(int(window_seconds * 1000) + 1)
    block_count = int(round(window_seconds / FRAME_SECONDS))
    weak = _event_windows(WEAK_APEX, block_count=block_count, fluctuation_db=3.0, rng=rng)
    dead = _event_windows(DEAD_APEX, block_count=block_count, fluctuation_db=3.0, rng=rng)
    faint = _event_windows(ALL_LIVE, event_rms=0.012, block_count=block_count, fluctuation_db=3.0, rng=rng)

    assert _select(weak, fluctuating_tracker).selected_ids == list(SENSOR_IDS)
    assert "tetra:2" not in _select(dead, fluctuating_tracker).selected_ids
    assert _select(faint, fluctuating_tracker).selected_ids == list(SENSOR_IDS)


def test_fluctuating_ambience_raises_the_channel_bar() -> None:
    steady = _warmed_tracker(_config(), seconds=10.0).noise_reference("tetra:0")
    gusty = _warmed_tracker(_config(), seconds=10.0, fluctuation_db=3.0).noise_reference("tetra:0")
    assert gusty.admission_excess_db > steady.admission_excess_db + 3.0


CLIP_END_NS = 10_000_000_000


def _tracker_with_clipping(clipped_sensor_ids: set[str], *, clip_end_ns: int = CLIP_END_NS, tracker=None) -> SensorLevelTracker:
    tracker = tracker if tracker is not None else _warmed_tracker(_config(clipped_run_retention_seconds=60.0))
    tracker.observe_frame(
        sensor_ids=SENSOR_IDS,
        channel_levels=FrameChannelLevels(
            block_rms=np.full((len(SENSOR_IDS), 1), EVENT_RMS),
            block_seconds=(FRAME_SECONDS,),
            raw_clipped_sample_fraction=tuple(1.0 if sensor_id in clipped_sensor_ids else 0.0 for sensor_id in SENSOR_IDS),
        ),
        frame_end_ns=clip_end_ns,
    )
    return tracker


def test_a_channel_clipping_while_its_siblings_do_not_is_excluded() -> None:
    windows = _event_windows(ALL_LIVE)
    tracker = _tracker_with_clipping({"tetra:1"})

    decision = _select(windows, tracker, window_start_ns=CLIP_END_NS - 10_000_000, window_end_ns=CLIP_END_NS)

    assert decision.selected_ids == ["tetra:0", "tetra:2", "tetra:3"]
    assert decision.clipping_fault_ids == frozenset({"tetra:1"})
    later = _select(windows, tracker, window_start_ns=20_000_000_000, window_end_ns=20_040_000_000)
    assert later.selected_ids == list(SENSOR_IDS)


def test_array_wide_clipping_from_a_close_loud_source_keeps_every_channel() -> None:
    decision = _select(
        _event_windows(ALL_LIVE), _tracker_with_clipping(set(SENSOR_IDS)),
        window_start_ns=CLIP_END_NS - 10_000_000, window_end_ns=CLIP_END_NS,
    )
    assert decision.selected_ids == list(SENSOR_IDS)
    assert decision.clipping_fault_ids == frozenset()


def test_a_later_clip_does_not_hide_an_earlier_one_a_lagged_solve_reads() -> None:
    tracker = _tracker_with_clipping({"tetra:1"}, clip_end_ns=CLIP_END_NS)
    _tracker_with_clipping({"tetra:1"}, clip_end_ns=CLIP_END_NS + 2_000_000_000, tracker=tracker)

    assert tracker.clipped_within("tetra:1", CLIP_END_NS - 100_000_000, CLIP_END_NS)
    assert tracker.clipped_within("tetra:1", CLIP_END_NS + 1_990_000_000, CLIP_END_NS + 2_000_000_000)
    assert not tracker.clipped_within("tetra:1", CLIP_END_NS + 500_000_000, CLIP_END_NS + 600_000_000)


def test_clipped_runs_older_than_the_buffer_span_are_pruned() -> None:
    tracker = _warmed_tracker(_config(clipped_run_retention_seconds=4.0))
    _tracker_with_clipping({"tetra:1"}, clip_end_ns=CLIP_END_NS, tracker=tracker)
    _tracker_with_clipping(set(), clip_end_ns=CLIP_END_NS + 5_000_000_000, tracker=tracker)
    assert not tracker.clipped_within("tetra:1", CLIP_END_NS - 10_000_000, CLIP_END_NS)


def test_clipping_is_measured_on_raw_samples_against_the_decoded_full_scale() -> None:
    raw = np.zeros((2, FRAME_SAMPLES), dtype=np.float32)
    shifted_format = AudioSampleFormat(bits_per_sample=16, gain_shift_bits=4, flags=0)
    full_scale = decoded_full_scale_of(shifted_format)
    assert full_scale == pytest.approx(1.0 / 16.0)
    assert decoded_full_scale_of(None) == 1.0
    raw[0, :10] = full_scale  # a gain-shifted full-scale sample decodes to 1/16, not 1
    processed = raw * 0.1  # preprocessing gain must not matter
    levels = measure_frame_channel_levels(
        raw, processed, sample_rate_hz=SAMPLE_RATE_HZ, block_seconds=FRAME_SECONDS,
        clipping_level=FULL_SCALE_CLIP_LEVEL * full_scale,
    )
    assert levels.raw_clipped_sample_fraction == pytest.approx((10 / FRAME_SAMPLES, 0.0))
    unscaled = measure_frame_channel_levels(
        raw, processed, sample_rate_hz=SAMPLE_RATE_HZ, block_seconds=FRAME_SECONDS, clipping_level=FULL_SCALE_CLIP_LEVEL
    )
    assert unscaled.raw_clipped_sample_fraction == (0.0, 0.0)


def test_frame_levels_are_measured_per_block_with_a_short_remainder() -> None:
    frame = np.ones((1, 2 * FRAME_SAMPLES + 32)) * 0.5
    frame[0, :FRAME_SAMPLES] = 0.25
    levels = measure_frame_channel_levels(
        frame, frame, sample_rate_hz=SAMPLE_RATE_HZ, block_seconds=FRAME_SECONDS, clipping_level=FULL_SCALE_CLIP_LEVEL
    )
    assert levels.block_rms[0] == pytest.approx([0.25, 0.5, 0.5])
    assert levels.block_seconds == pytest.approx((FRAME_SECONDS, FRAME_SECONDS, 32 / SAMPLE_RATE_HZ))


def test_digital_silence_frames_do_not_move_the_floor() -> None:
    config = _config()
    tracker = _warmed_tracker(config)
    before = tracker.noise_reference("tetra:0")
    silence = np.zeros((len(SENSOR_IDS), FRAME_SAMPLES))
    for _ in range(50):
        tracker.observe_frame(sensor_ids=SENSOR_IDS, channel_levels=_levels(silence, config), frame_end_ns=None)
    assert tracker.noise_reference("tetra:0") == before


def test_forget_sensors_drops_their_floor() -> None:
    tracker = _warmed_tracker(_config())
    tracker.forget_sensors(["tetra:0"])
    assert tracker.noise_reference("tetra:0") is None
    assert tracker.noise_reference("tetra:1") is not None


def test_window_block_mean_squares_tiles_with_a_tail_block() -> None:
    samples = np.zeros(3 * FRAME_SAMPLES + 17)
    samples[FRAME_SAMPLES : 2 * FRAME_SAMPLES] = 0.5
    assert window_block_mean_squares(samples, FRAME_SAMPLES) == pytest.approx([0.0, 0.25, 0.0, 0.0])
    assert window_block_mean_squares(np.full(10, 0.5), FRAME_SAMPLES) == pytest.approx([0.25])


def _decision(selected, eligible, faults) -> SensorParticipationDecision:
    return SensorParticipationDecision(
        selected_ids=list(selected), gate_eligible_ids=tuple(eligible), own_floor_admitted_ids=(),
        clipping_fault_ids=frozenset(faults), anchored_excess_db_by_sensor={},
    )


ENERGIES = {"tetra:0": 0.05, "tetra:1": 0.9, "tetra:2": 0.002, "tetra:3": 0.05}


def test_under_selection_fallback_never_readmits_a_clipping_fault() -> None:
    # ch1 clips (and is the loudest), ch2 is dead: only ch0/ch3 pass the gate.
    decision = _decision(["tetra:0", "tetra:3"], ["tetra:0", "tetra:1", "tetra:3"], {"tetra:1"})

    selected, excluded = finalize_solve_sensor_selection(
        decision=decision, energies=ENERGIES, reads_every_covered_sensor=False, minimum_sensor_count=3
    )

    assert selected == ["tetra:0", "tetra:3", "tetra:2"]
    assert excluded == 1


def test_every_covered_sensor_override_never_readmits_a_clipping_fault() -> None:
    decision = _decision(["tetra:0", "tetra:3"], ["tetra:0", "tetra:1", "tetra:3"], {"tetra:1"})

    selected, excluded = finalize_solve_sensor_selection(
        decision=decision, energies=ENERGIES, reads_every_covered_sensor=True, minimum_sensor_count=3
    )

    assert selected == ["tetra:0", "tetra:2", "tetra:3"]
    assert excluded == 1


def test_a_fault_no_rule_would_have_chosen_is_not_counted() -> None:
    quiet_fault = dict(ENERGIES, **{"tetra:1": 0.001})
    decision = _decision(["tetra:0", "tetra:2", "tetra:3"], ["tetra:0", "tetra:2", "tetra:3"], {"tetra:1"})

    selected, excluded = finalize_solve_sensor_selection(
        decision=decision, energies=quiet_fault, reads_every_covered_sensor=False, minimum_sensor_count=3
    )

    assert selected == ["tetra:0", "tetra:2", "tetra:3"]
    assert excluded == 0


def test_settings_validation_rejects_bad_values() -> None:
    settings = Settings()
    assert sensor_participation_setting_errors(settings) == []
    for key in SENSOR_PARTICIPATION_SETTING_KEYS:
        assert hasattr(settings, key)
    with pytest.raises(ValueError, match="localization_sensor_clipping_sample_fraction"):
        Settings(localization_sensor_clipping_sample_fraction=0.0)
    with pytest.raises(ValueError, match="localization_sensor_noise_floor_rise_seconds"):
        Settings(localization_sensor_noise_floor_rise_seconds=-1.0)
    with pytest.raises(ValueError, match="localization_sensor_event_anchor_radius_blocks"):
        Settings(localization_sensor_event_anchor_radius_blocks=-1)
