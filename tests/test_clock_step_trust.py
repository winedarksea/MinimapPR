"""C3 clock-step trust on the Python path: the step penalty and residual gate
mirror the sidecar's node clock tracker (``dsp_node_clock_quality.rs``), and
the clock pair weight matches the Rust SRP's (parity fixture)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.config_groups import settings_field_group_placements
from minimappr.core.localization_overhaul_config import RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
from minimappr.core.pair_timing_uncertainty import (
    ClockUncertaintyPolicy,
    NodeClockEvidence,
    node_timing_uncertainty_seconds,
)
from minimappr.core.cross_node_timing_trust import CrossNodeExcludedSensorIds
from minimappr.core.tdoa_measurements import PairMeasurementStats, measure_pair_tdoas
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from minimappr.models import TimeQuality
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST
from tests.clock_pair_weight_parity_cases import FIXTURE_PATH, build_fixture
from tests.clock_trust_parity_cases import FIXTURE_PATH as CLOCK_TRUST_FIXTURE_PATH
from tests.clock_trust_parity_cases import build_fixture as build_clock_trust_fixture

pytestmark = pytest.mark.parity

START_NS = 1_764_000_000_000_000_000
RATE_HZ = 16_000
FRAME_SAMPLES = 512
FRAME_NS = 32_000_000
STEP_NS = 21_000_000
SENSOR = "node-b:ch0"
FLAG_KEY = "localization_clock_pair_weighting_enabled"


def _frames_for_seconds(seconds: float) -> int:
    return int(np.ceil(seconds * RATE_HZ / FRAME_SAMPLES))


async def _append_frames(buffer: MultiSensorBuffer, first_frame: int, frame_count: int, extra_ns) -> None:
    for frame in range(first_frame, first_frame + frame_count):
        start = frame * FRAME_SAMPLES
        await buffer.append(
            SENSOR,
            RATE_HZ,
            START_NS + frame * FRAME_NS + extra_ns(frame),
            np.zeros(FRAME_SAMPLES, dtype=np.float32),
            start_sample_index=start,
            end_sample_index=start + FRAME_SAMPLES,
        )


def test_clock_pair_weight_fixture_matches_python() -> None:
    stored = json.loads(FIXTURE_PATH.read_text())
    regenerated = build_fixture()
    assert [case["name"] for case in stored["cases"]] == [case["name"] for case in regenerated["cases"]]
    for stored_case, fresh_case in zip(stored["cases"], regenerated["cases"]):
        assert fresh_case["expected_weight"] == pytest.approx(stored_case["expected_weight"], rel=1e-12)
        assert fresh_case["expected_reference_time_std_seconds"] == pytest.approx(
            stored_case["expected_reference_time_std_seconds"], rel=1e-12
        )


def test_clock_trust_state_machine_fixture_matches_python() -> None:
    """The stored per-frame penalty, gate, residual and sigma the Rust tracker
    is checked against are what the Python discipline produces now."""
    stored = json.loads(CLOCK_TRUST_FIXTURE_PATH.read_text())
    assert build_clock_trust_fixture() == stored


@pytest.mark.asyncio
async def test_a_receipt_time_frame_holds_the_penalty_without_reporting_it() -> None:
    """Rust's choice on both paths: off packet time the node is timed as a
    free-running clock, so the held step penalty is not reported until packet
    time returns."""
    settings = Settings()
    buffer = MultiSensorBuffer(4.0, TimelineDisciplinePolicy.from_settings(settings))
    await _append_frames(buffer, 0, 10, lambda frame: 0)
    await _append_frames(buffer, 10, 4, lambda frame: STEP_NS)
    assert (await buffer.sensor_clock_trust(SENSOR)).step_penalty_seconds == pytest.approx(0.021)
    await buffer.append(
        SENSOR,
        RATE_HZ,
        START_NS + 14 * FRAME_NS + STEP_NS,
        np.zeros(FRAME_SAMPLES, dtype=np.float32),
        start_sample_index=14 * FRAME_SAMPLES,
        end_sample_index=15 * FRAME_SAMPLES,
        timeline_on_packet_time=False,
    )
    assert (await buffer.sensor_clock_trust(SENSOR)).step_penalty_seconds is None
    await _append_frames(buffer, 15, 2, lambda frame: STEP_NS)
    assert (await buffer.sensor_clock_trust(SENSOR)).step_penalty_seconds == pytest.approx(0.021)


@pytest.mark.asyncio
async def test_step_penalty_holds_until_the_residual_settles_for_the_holdoff() -> None:
    """Mirror of the sidecar's ``step_penalty_holds_until_the_residual_settles_for_the_holdoff``."""
    settings = Settings()
    holdoff_frames = _frames_for_seconds(settings.localization_timestamp_step_recovery_holdoff_seconds)
    buffer = MultiSensorBuffer(4.0, TimelineDisciplinePolicy.from_settings(settings))
    await _append_frames(buffer, 0, 10, lambda frame: 0)
    trust = await buffer.sensor_clock_trust(SENSOR)
    assert trust is not None and trust.step_penalty_seconds is None

    # A persistent 21 ms offset from frame 10 on (a step onto a wrong time):
    # the re-anchor follows it, so only the penalty covers the bias.
    await _append_frames(buffer, 10, holdoff_frames - 1, lambda frame: STEP_NS)
    held = await buffer.sensor_clock_trust(SENSOR)
    assert held.step_penalty_seconds == pytest.approx(0.021)
    assert not held.timeline_residual_over_hard_limit
    policy = ClockUncertaintyPolicy.from_settings(settings)
    held_evidence = NodeClockEvidence(TimeQuality.GPS_LOCKED.value, step_penalty_seconds=held.step_penalty_seconds)
    assert node_timing_uncertainty_seconds(held_evidence, policy) == pytest.approx(0.021)

    # The re-anchor needs the confirm frames before the residual settles, so
    # the holdoff ends a few frames after `holdoff_frames` past the step.
    await _append_frames(buffer, 10 + holdoff_frames - 1, settings.localization_timestamp_step_confirm_frames + 2,
                         lambda frame: STEP_NS)
    recovered = await buffer.sensor_clock_trust(SENSOR)
    assert recovered.step_penalty_seconds is None
    recovered_evidence = NodeClockEvidence(TimeQuality.GPS_LOCKED.value, step_penalty_seconds=None)
    assert node_timing_uncertainty_seconds(recovered_evidence, policy) == pytest.approx(1.0e-6)


@pytest.mark.asyncio
async def test_a_residual_excursion_restarts_the_holdoff() -> None:
    settings = Settings()
    holdoff_frames = _frames_for_seconds(settings.localization_timestamp_step_recovery_holdoff_seconds)
    ramp_frames = 30
    ramp_step_ns = 100_000
    ramp_start = 2 + holdoff_frames // 2

    def excursion_ns(frame: int) -> int:
        if frame < 2:
            return 0
        into_ramp = frame - ramp_start
        ramp_ns = (ramp_frames - abs(into_ramp - ramp_frames)) * ramp_step_ns if 0 <= into_ramp <= 2 * ramp_frames else 0
        return STEP_NS + ramp_ns

    # Slew and rate fit off: they would absorb the slow ramp (the sidecar
    # test feeds a fixed timeline for the same reason).
    buffer = MultiSensorBuffer(
        4.0,
        TimelineDisciplinePolicy.from_settings(
            replace(settings, localization_timeline_drift_slew_fraction=0.0, localization_timeline_rate_fit_enabled=False)
        ),
    )
    await _append_frames(buffer, 0, holdoff_frames + 2 * ramp_frames + 12, excursion_ns)
    trust = await buffer.sensor_clock_trust(SENSOR)
    assert trust.step_penalty_seconds == pytest.approx(0.021)


@pytest.mark.asyncio
async def test_a_residual_over_the_hard_limit_is_flagged_with_hysteresis() -> None:
    """With step re-anchor and slew off, a 21 ms step stays as residual."""
    settings = replace(
        Settings(),
        localization_timeline_step_reanchor_enabled=False,
        localization_timeline_drift_slew_fraction=0.0,
        localization_timeline_rate_fit_enabled=False,
    )
    buffer = MultiSensorBuffer(4.0, TimelineDisciplinePolicy.from_settings(settings))
    window = settings.localization_timeline_residual_window_frames
    await _append_frames(buffer, 0, 2, lambda frame: 0)
    await _append_frames(buffer, 2, window, lambda frame: STEP_NS)
    trust = await buffer.sensor_clock_trust(SENSOR)
    assert trust.timeline_residual_over_hard_limit
    assert trust.windowed_timeline_residual_seconds == pytest.approx(0.021)
    # 9 ms: under the 10 ms limit but over the 8 ms clear level, still flagged.
    await _append_frames(buffer, 2 + window, window, lambda frame: 9_000_000)
    assert (await buffer.sensor_clock_trust(SENSOR)).timeline_residual_over_hard_limit
    await _append_frames(buffer, 2 + 2 * window, window, lambda frame: 1_000_000)
    assert not (await buffer.sensor_clock_trust(SENSOR)).timeline_residual_over_hard_limit


def _stub_gcc_phat(**_kwargs) -> tuple[float, float]:
    return 0.0, 0.8


def _measured_pairs(sensor_timing_uncertainty_seconds, cross_node_untrusted_sensor_ids, stats=None):
    sensor_ids = ["a:ch0", "a:ch1", "b:ch0", "b:ch1"]
    positions = {
        "a:ch0": np.array([0.0, 0.0, 0.0]),
        "a:ch1": np.array([0.05, 0.0, 0.0]),
        "b:ch0": np.array([8.0, 0.0, 0.0]),
        "b:ch1": np.array([8.05, 0.0, 0.0]),
    }
    measurements = measure_pair_tdoas(
        sensor_positions=positions,
        sensor_windows={sensor_id: np.zeros(256, dtype=np.float32) for sensor_id in sensor_ids},
        sensor_ids=sensor_ids,
        sample_rate_hz=RATE_HZ,
        sound_speed_mps=343.0,
        max_tau_s=0.02,
        interpolation_factor=4,
        sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
        gcc_phat_function=_stub_gcc_phat,
        sensor_node_ids={sensor_id: sensor_id.split(":")[0] for sensor_id in sensor_ids},
        cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        stats=stats,
    )
    return {(m.sensor_a, m.sensor_b): m.weight for m in measurements}


def test_pairs_and_weights_before_and_after_the_holdoff() -> None:
    policy = ClockUncertaintyPolicy.from_settings(Settings())
    gps = NodeClockEvidence(TimeQuality.GPS_LOCKED.value)
    penalized = NodeClockEvidence(TimeQuality.GPS_LOCKED.value, step_penalty_seconds=0.021)

    def sigmas(node_b_evidence):
        return {
            "a:ch0": node_timing_uncertainty_seconds(gps, policy),
            "a:ch1": node_timing_uncertainty_seconds(gps, policy),
            "b:ch0": node_timing_uncertainty_seconds(node_b_evidence, policy),
            "b:ch1": node_timing_uncertainty_seconds(node_b_evidence, policy),
        }

    during = _measured_pairs(sigmas(penalized), None)
    after = _measured_pairs(sigmas(gps), None)
    # Every pair contributes; the suspect's intra-array pair keeps its weight.
    assert set(during) == set(after) and len(during) == 6
    assert during[("b:ch0", "b:ch1")] == after[("b:ch0", "b:ch1")]
    assert during[("a:ch0", "b:ch0")] < 1e-4 * after[("a:ch0", "b:ch0")]

    # Residual-gated (weighting off): node b's cross-node pairs leave, its own pair stays.
    gated = _measured_pairs(sigmas(gps), frozenset({"b:ch0", "b:ch1"}))
    assert set(gated) == {("a:ch0", "a:ch1"), ("b:ch0", "b:ch1")}


def test_the_flag_is_registered_forwarded_and_patchable() -> None:
    assert Settings().localization_clock_pair_weighting_enabled is False
    assert FLAG_KEY in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
    assert FLAG_KEY in CONFIG_PATCH_ALLOWLIST
    assert len(settings_field_group_placements([FLAG_KEY])[FLAG_KEY]) == 1


def test_the_flag_is_a_restart_key_for_both_ingest_paths() -> None:
    from minimappr.api import config_patch_restart_keys as restart_keys

    assert FLAG_KEY in restart_keys.rust_ingest_restart_required_keys()
    assert FLAG_KEY in restart_keys.python_ingest_restart_required_keys()


def test_refused_pairs_are_counted_under_their_own_reason() -> None:
    policy = ClockUncertaintyPolicy.from_settings(Settings())
    sigma = node_timing_uncertainty_seconds(NodeClockEvidence(TimeQuality.GPS_LOCKED.value), policy)
    sigmas = {sensor_id: sigma for sensor_id in ("a:ch0", "a:ch1", "b:ch0", "b:ch1")}
    residual_stats = PairMeasurementStats()
    _measured_pairs(sigmas, CrossNodeExcludedSensorIds((), ("b:ch0", "b:ch1")), residual_stats)
    assert (residual_stats.cross_node_pairs_residual_gated_excluded, residual_stats.cross_node_pairs_untrusted_clock_excluded) == (4, 0)
    skew_stats = PairMeasurementStats()
    _measured_pairs(sigmas, CrossNodeExcludedSensorIds(("b:ch0", "b:ch1"), ()), skew_stats)
    assert (skew_stats.cross_node_pairs_residual_gated_excluded, skew_stats.cross_node_pairs_untrusted_clock_excluded) == (0, 4)
    restricted = CrossNodeExcludedSensorIds(("a:ch0",), ("b:ch0", "b:ch1")).restricted_to({"a:ch0", "b:ch0"})
    assert restricted == {"a:ch0", "b:ch0"} and restricted.residual_gated_sensor_ids == {"b:ch0"}
