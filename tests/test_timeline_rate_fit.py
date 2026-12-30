"""Fitted-rate buffer timeline (use-case plan 4F) on the Python ingest path.

Nanosecond parity with ``minimappr-core`` (``sample_timeline_mapping.rs``,
``timeline_rate_fit.rs``) through the shared fixture, then the closed loop on
a real ``SensorStreamBuffer``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import SensorStreamBuffer
from minimappr.core.sample_timeline_mapping import SampleTimelineMapping, elapsed_ns_for_sample_delta
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from minimappr.core.timeline_rate_fit import TimelineRateFitOutcomeKind, TimelineRateFitPolicy, TimelineRateFitter

pytestmark = pytest.mark.parity

PARITY_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "timeline_rate_fit_parity_cases.json"
START_NS = 1_764_000_000_000_000_000
RATE_HZ = 16_000
FRAME_SAMPLES = 512
FRAME_NS = 32_000_000
BUFFER_SECONDS = 20.0
DRIFT_PPB = 20_000
STEP_NS = 21_000_000


def _generated_frames(spec: dict):
    lost = set(spec.get("lost_frames", []))
    late = {entry["frame"]: entry["extra_ns"] for entry in spec.get("late_frames", [])}
    jitter = spec["jitter_ns_cycle"]
    for frame in range(spec["frame_count"]):
        if frame in lost:
            continue
        delta = frame * spec["frame_samples"]
        yield frame, spec["start_sample_index"] + delta, (
            spec["start_time_ns"]
            + elapsed_ns_for_sample_delta(delta, spec["sample_rate_hz"], spec["true_rate_offset_ppb"])
            + jitter[frame % len(jitter)]
            + late.get(frame, 0)
        )


def _outcome_json(frame: int, outcome) -> dict:
    entry: dict = {"frame": frame, "outcome": outcome.kind.value}
    if outcome.kind is TimelineRateFitOutcomeKind.FITTED:
        entry.update(
            rate_offset_ppb=outcome.mapping.rate_offset_ppb,
            origin_sample_index=outcome.mapping.origin_sample_index,
            origin_time_ns=outcome.mapping.origin_time_ns,
        )
    elif outcome.kind is TimelineRateFitOutcomeKind.REJECTED_RATE_OFFSET:
        entry["rate_offset_ppb"] = outcome.rejected_rate_offset_ppb
    return entry


def test_fits_match_the_shared_parity_fixture() -> None:
    fixture = json.loads(PARITY_FIXTURE_PATH.read_text())
    for case in fixture["fit_cases"]:
        policy = TimelineRateFitPolicy(**case["policy"]) if "policy" in case else TimelineRateFitPolicy()
        fitter = TimelineRateFitter(policy, case["frames"]["sample_rate_hz"])
        resets = set(case.get("reset_before_frames", []))
        outcomes = []
        for frame, sample_index, packet_timestamp_ns in _generated_frames(case["frames"]):
            if frame in resets:
                fitter.reset()
            outcome = fitter.observe_frame(sample_index, packet_timestamp_ns)
            if outcome is not None:
                outcomes.append(_outcome_json(frame, outcome))
        assert outcomes == case["expect"], case["name"]


def test_mappings_match_the_shared_parity_fixture() -> None:
    fixture = json.loads(PARITY_FIXTURE_PATH.read_text())
    for case in fixture["mapping_cases"]:
        mapping = SampleTimelineMapping(
            case["origin_time_ns"], case["origin_sample_index"], case["sample_rate_hz"], case["rate_offset_ppb"]
        )
        assert mapping.time_at_sample_index_ns(case["sample_index"]) == case["expect_time_ns"], case
        assert mapping.sample_index_at_time_ns(case["time_ns"]) == case["expect_sample_index"], case


def test_zero_rate_offset_is_the_legacy_buffer_arithmetic() -> None:
    def legacy_round_divide(numerator: int, denominator: int) -> int:
        if numerator >= 0:
            return (numerator + denominator // 2) // denominator
        return -((-numerator + denominator // 2) // denominator)

    origin_ns = START_NS + 123_456_789
    for rate in (7, 8_000, 11_025, 16_000, 44_100, 48_000):
        mapping = SampleTimelineMapping(origin_ns, 1_000, rate)
        for index in range(-50_000, 50_000, 37):
            assert mapping.time_at_sample_index_ns(index) == origin_ns + legacy_round_divide(
                (index - 1_000) * 1_000_000_000, rate
            )
        for delta_ns in range(-3_000_000_017, 3_000_000_017, 1_234_567):
            assert mapping.sample_index_at_time_ns(origin_ns + delta_ns) == 1_000 + legacy_round_divide(
                delta_ns * rate, 1_000_000_000
            )


def test_policy_from_settings_follows_the_rate_fit_flag() -> None:
    # On by default since the 4K drift gate; off restores the nominal-rate timeline.
    assert TimelineDisciplinePolicy.from_settings(Settings()).rate_fit == TimelineRateFitPolicy()
    assert TimelineDisciplinePolicy.from_settings(Settings(localization_timeline_rate_fit_enabled=False)).rate_fit is None
    settings = Settings()
    timeline_keys = (
        "localization_cross_node_max_timeline_residual_seconds",
        "localization_timeline_step_reanchor_enabled",
        "localization_timestamp_step_threshold_seconds",
        "localization_timestamp_step_confirm_frames",
        "localization_timeline_drift_slew_fraction",
        "localization_timeline_residual_window_frames",
        "localization_timeline_residual_percentile",
        # C3 step penalty and residual gate (core/node_clock_trust.py).
        "localization_timestamp_step_recovery_holdoff_seconds",
        "localization_timeline_residual_over_limit_clear_ratio",
    )
    enabled = SimpleNamespace(
        **{key: getattr(settings, key) for key in timeline_keys}, localization_timeline_rate_fit_enabled=True
    )
    assert TimelineDisciplinePolicy.from_settings(enabled).rate_fit == TimelineRateFitPolicy()


def _rate_fit_buffer() -> SensorStreamBuffer:
    policy = replace(TimelineDisciplinePolicy.from_settings(Settings()), rate_fit=TimelineRateFitPolicy())
    return SensorStreamBuffer(RATE_HZ, BUFFER_SECONDS, policy)


def _packet_ns(frame: int, extra_ns: int = 0) -> int:
    return START_NS + elapsed_ns_for_sample_delta(frame * FRAME_SAMPLES, RATE_HZ, DRIFT_PPB) + extra_ns


def _append(buffer: SensorStreamBuffer, frames, extra_ns=lambda frame: 0) -> None:
    for frame in frames:
        start = frame * FRAME_SAMPLES
        buffer.append(
            _packet_ns(frame, extra_ns(frame)),
            np.full(FRAME_SAMPLES, 0.25, dtype=np.float32),
            start_sample_index=start,
            end_sample_index=start + FRAME_SAMPLES,
        )


def _residual_ns(buffer: SensorStreamBuffer, frame: int, extra_ns: int = 0) -> int:
    return _packet_ns(frame, extra_ns) - buffer.timeline_mapping.time_at_sample_index_ns(frame * FRAME_SAMPLES)


def test_20_ppm_for_15_minutes_is_fitted_and_never_slewed() -> None:
    buffer = _rate_fit_buffer()
    frames = 15 * 60 * RATE_HZ // FRAME_SAMPLES
    max_abs_residual_after_fit_ns = 0
    for frame in range(frames):
        _append(buffer, [frame])
        if buffer.timeline_mapping.rate_offset_ppb != 0:
            max_abs_residual_after_fit_ns = max(max_abs_residual_after_fit_ns, abs(_residual_ns(buffer, frame)))
    assert buffer.timeline_drift_slew_count == 0, "the slew is only a safety net"
    assert buffer.timeline_step_reanchor_count == 0
    assert abs(buffer.timeline_mapping.rate_offset_ppb - DRIFT_PPB) <= 2
    assert max_abs_residual_after_fit_ns < 2_000
    assert buffer.reanchor_count == 0 and bool(buffer.coverage.all())


def test_a_step_after_a_fit_reanchors_and_keeps_the_rate() -> None:
    step_frame = 90 * RATE_HZ // FRAME_SAMPLES
    stepped = lambda frame: STEP_NS if frame >= step_frame else 0  # noqa: E731
    buffer = _rate_fit_buffer()
    _append(buffer, range(step_frame + 40), stepped)
    assert buffer.timeline_step_reanchor_count == 1
    # The fitter restarted, but the line keeps the crystal's rate meanwhile.
    assert abs(buffer.timeline_mapping.rate_offset_ppb - DRIFT_PPB) <= 2
    assert abs(_residual_ns(buffer, step_frame + 39, STEP_NS)) < 2_000
    _append(buffer, range(step_frame + 40, step_frame + 40 + 60 * RATE_HZ // FRAME_SAMPLES), stepped)
    assert buffer.timeline_drift_slew_count == 0


def _frames_for_seconds(seconds: float) -> int:
    return int(seconds * RATE_HZ) // FRAME_SAMPLES


def test_a_reboot_restarts_the_fit_and_keeps_the_crystal_rate() -> None:
    # Mirror of the sidecar's dsp_node_timeline_rate_lifecycle_tests.rs.
    buffer = _rate_fit_buffer()
    first_session_frames = _frames_for_seconds(90.0)
    _append(buffer, range(first_session_frames))
    fits_before_reboot = buffer.timeline_rate_fit_count
    assert fits_before_reboot > 0

    # Reboot: sample indices restart at 0, packet time carries on 7 s later.
    second_start_ns = _packet_ns(first_session_frames) + 7 * 10**9

    def second_session(frames) -> None:
        for frame in frames:
            start = frame * FRAME_SAMPLES
            buffer.append(
                second_start_ns + elapsed_ns_for_sample_delta(start, RATE_HZ, DRIFT_PPB),
                np.full(FRAME_SAMPLES, 0.25, dtype=np.float32),
                start_sample_index=start,
                end_sample_index=start + FRAME_SAMPLES,
            )

    second_session(range(_frames_for_seconds(25.0)))
    assert buffer.reanchor_count == 1
    assert buffer.timeline_rate_fit_count == fits_before_reboot, "no fit may straddle the reboot"
    assert abs(buffer.timeline_mapping.rate_offset_ppb - DRIFT_PPB) <= 2, "the crystal's rate is kept"
    second_session(range(_frames_for_seconds(25.0), _frames_for_seconds(90.0)))
    assert buffer.timeline_rate_fit_count > fits_before_reboot
    assert buffer.timeline_drift_slew_count == 0


def test_receipt_time_frames_never_fit_and_break_the_fitted_span() -> None:
    buffer = _rate_fit_buffer()
    segment = _frames_for_seconds(20.0)
    gap = _frames_for_seconds(2.0)

    def append_frames(frames, *, on_packet_time: bool) -> None:
        for frame in frames:
            start = frame * FRAME_SAMPLES
            buffer.append(
                _packet_ns(frame),
                np.full(FRAME_SAMPLES, 0.25, dtype=np.float32),
                start_sample_index=start,
                end_sample_index=start + FRAME_SAMPLES,
                timeline_on_packet_time=on_packet_time,
            )

    append_frames(range(_frames_for_seconds(40.0)), on_packet_time=False)
    assert buffer.timeline_rate_fit_count == 0
    start = _frames_for_seconds(40.0)
    append_frames(range(start, start + segment), on_packet_time=True)
    append_frames(range(start + segment, start + segment + gap), on_packet_time=False)
    resumed = start + segment + gap
    append_frames(range(resumed, resumed + segment), on_packet_time=True)
    assert buffer.timeline_rate_fit_count == 0, "the receipt-time frames reset the span"
    append_frames(range(resumed + segment, resumed + _frames_for_seconds(40.0)), on_packet_time=True)
    assert buffer.timeline_rate_fit_count > 0
    assert abs(buffer.timeline_mapping.rate_offset_ppb - DRIFT_PPB) <= 2


def test_apply_timeline_mapping_retimes_in_place_and_survives_a_reset() -> None:
    buffer = SensorStreamBuffer(RATE_HZ, BUFFER_SECONDS)
    fitted = SampleTimelineMapping(START_NS + 64_000_500, 2 * FRAME_SAMPLES, RATE_HZ, DRIFT_PPB)
    buffer.apply_timeline_mapping(fitted)
    assert buffer.timeline_mapping is None
    _append(buffer, range(4))
    samples_before = buffer.samples.copy()
    buffer.apply_timeline_mapping(replace(fitted, sample_rate_hz=48_000))
    assert buffer.timeline_mapping.rate_offset_ppb == 0
    buffer.apply_timeline_mapping(fitted)
    np.testing.assert_array_equal(buffer.samples, samples_before)
    assert buffer.timeline_mapping == fitted
    assert buffer.start_time_ns == fitted.time_at_sample_index_ns(0)
    assert buffer._sample_index_to_time_ns(buffer._state, 3 * FRAME_SAMPLES) == START_NS + 96_001_140
    buffer.append(START_NS + 3_600 * 10**9, np.zeros(FRAME_SAMPLES, dtype=np.float32), start_sample_index=4 * FRAME_SAMPLES)
    assert buffer.reanchor_count == 1
    assert buffer.timeline_mapping.rate_offset_ppb == DRIFT_PPB


@pytest.mark.asyncio
async def test_extract_range_reads_on_the_fitted_timeline() -> None:
    from minimappr.core.audio_buffer import MultiSensorBuffer

    buffer = MultiSensorBuffer(BUFFER_SECONDS)
    for frame in range(10):
        start = frame * FRAME_SAMPLES
        await buffer.append(
            "node:ch0", RATE_HZ, START_NS + frame * FRAME_NS, np.full(FRAME_SAMPLES, float(frame), dtype=np.float32),
            start_sample_index=start, end_sample_index=start + FRAME_SAMPLES,
        )
    buffer._buffers["node:ch0"].apply_timeline_mapping(SampleTimelineMapping(START_NS, 0, RATE_HZ, 200_000))
    # At 200 ppm each 32 ms frame lasts 6.4 us longer: frame 5 starts 5 x 6.4 us late.
    channels, _, _ = await buffer.extract_range(
        ["node:ch0"], START_NS + 5 * FRAME_NS + 5 * 6_400, START_NS + 6 * FRAME_NS + 6 * 6_400
    )
    assert channels.shape == (1, FRAME_SAMPLES)
    assert float(channels[0, 0]) == 5.0 and float(channels[0, -1]) == 5.0
