"""Swept-sine heading calibration: arrival model convention, synthetic fit, rejection, real r7 bundles."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.heading_calibration import (
    REJECTED_FIT_RMS_ABOVE_LIMIT,
    REJECTED_YAW_DISAGREES_WITH_OTHER_SOURCES,
    HeadingSourceInput,
    calibrate_heading,
)
from minimappr.calibration.heading_calibration_config import HeadingFitConfig, SweepImpulseResponseConfig
from minimappr.calibration.heading_fit import ArrivalModel, wrap_signed_deg
from minimappr.calibration.sweep_direct_path_arrivals import bench_reference_sweep, measure_direct_path_arrivals
from minimappr.calibration.heading_calibration_bundle import load_bundle_node_recording
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.models import NodeOrientation
from tests.heading_sweep_bundle_fixtures import (
    SYNTHETIC_TRUE_YAW_DEG,
    synthetic_reference_sweep,
    true_arrival_delays_s,
    write_synthetic_bundle,
)
from tests.tetra_geometry_fixtures import TETRA_SENSOR_OFFSETS_M

SOURCE_NORTH_M = (0.063, 1.449, 0.05)
SOURCE_NORTH_EAST_M = (0.964, 0.530, -0.10)
SOURCE_WEST_M = (-1.958, -0.085, 0.0)
# A blocked port / weak direct path: the apex mic's direct arrival 120 µs late fits no direction.
BAD_SOURCE_CHANNEL_ERRORS_S = np.array([0.0, 0.0, 120e-6, 0.0])


def test_arrival_model_places_mics_exactly_as_the_server_does() -> None:
    model = ArrivalModel(np.asarray(TETRA_SENSOR_OFFSETS_M), pitch_deg=7.0, roll_deg=-4.0, config=HeadingFitConfig())
    for yaw_deg in (0.0, 104.0, -250.0):
        expected = np.array(
            [
                sensor_world_position_m((0.0, 0.0, 0.0), NodeOrientation(yaw_deg=yaw_deg, pitch_deg=7.0, roll_deg=-4.0), offset)
                for offset in TETRA_SENSOR_OFFSETS_M
            ]
        )
        np.testing.assert_allclose(model._mic_positions_m(np.array([yaw_deg]))[0], expected, atol=1e-12)


def test_first_arrival_is_timed_not_the_louder_reflection(tmp_path: Path) -> None:
    bundle = write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M)
    recording = load_bundle_node_recording(bundle)
    measurement = measure_direct_path_arrivals(
        recording.audio, recording.sample_rate_hz, synthetic_reference_sweep(), SweepImpulseResponseConfig()
    )
    truth = true_arrival_delays_s(SOURCE_NORTH_M)
    assert measurement.sweep_count == 3
    np.testing.assert_allclose(measurement.median_arrival_s, truth - truth[0], atol=1e-6)


@pytest.mark.parametrize("reflection_gain", [2.5, 4.0, 4.5])
def test_the_direct_path_is_timed_under_a_reflection_up_to_13_db_louder(tmp_path: Path, reflection_gain: float) -> None:
    """The bench 7a case: its wall reflection was 5-13 dB over the direct path."""
    bundle = write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M, reflection_gain=reflection_gain)
    recording = load_bundle_node_recording(bundle)
    measurement = measure_direct_path_arrivals(
        recording.audio, recording.sample_rate_hz, synthetic_reference_sweep(), SweepImpulseResponseConfig()
    )
    truth = true_arrival_delays_s(SOURCE_NORTH_M)
    np.testing.assert_allclose(measurement.median_arrival_s, truth - truth[0], atol=1e-6)


@pytest.mark.parametrize("reflection_gain", [3.0, -3.0])
def test_the_direct_path_is_timed_under_a_late_loud_reflection_of_either_polarity(
    tmp_path: Path, reflection_gain: float
) -> None:
    """A wall 5 m beyond the north source: the 3x reflection lags the direct path by ~25 ms."""
    bundle = write_synthetic_bundle(
        tmp_path / "north", SOURCE_NORTH_M, reflection_gain=reflection_gain, wall_beyond_source_m=5.0
    )
    recording = load_bundle_node_recording(bundle)
    measurement = measure_direct_path_arrivals(
        recording.audio, recording.sample_rate_hz, synthetic_reference_sweep(), SweepImpulseResponseConfig()
    )
    truth = true_arrival_delays_s(SOURCE_NORTH_M)
    assert measurement.sweep_count == 3
    np.testing.assert_allclose(measurement.median_arrival_s, truth - truth[0], atol=1e-6)


def test_a_single_source_yaw_is_never_consistent(tmp_path: Path) -> None:
    """One source fits itself at some yaw whatever it timed, so it cannot verify itself."""
    bundle = write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M)

    result = calibrate_heading(
        [HeadingSourceInput("north", bundle, SOURCE_NORTH_M)],
        reference_sweep=synthetic_reference_sweep(),
        node_position_m=(0.0, 0.0, 0.0),
    )

    assert result.yaw_deg is not None
    assert not result.verified and not result.consistent


# Reproduces the old picker (threshold = half the channel's global peak), which
# times a reflection 2.5x+ the direct path: a source mistimed that way still fits
# itself, so only the other sources' yaw can expose it.
REFLECTION_TIMING_CONFIG = replace(
    SweepImpulseResponseConfig(), first_arrival_noise_floor_factor=0.0, first_arrival_minimum_fraction_of_peak=0.5
)


def _sources_with_one_mistimed(tmp_path: Path, labels: tuple[str, ...]) -> list[HeadingSourceInput]:
    # The north source's wall image sits ~50 deg off its bearing, so timing it moves the own-fit yaw.
    positions = {"north_reflected": SOURCE_NORTH_M, "north_east": SOURCE_NORTH_EAST_M, "west": SOURCE_WEST_M}
    return [
        HeadingSourceInput(
            label,
            write_synthetic_bundle(
                tmp_path / label, positions[label], seed=index, reflection_gain=3.0 if label == "north_reflected" else 1.0
            ),
            positions[label],
        )
        for index, label in enumerate(labels)
    ]


def test_a_mistimed_source_is_outvoted_by_the_others(tmp_path: Path) -> None:
    sources = _sources_with_one_mistimed(tmp_path, ("north_reflected", "north_east", "west"))

    result = calibrate_heading(
        sources,
        reference_sweep=synthetic_reference_sweep(),
        node_position_m=(0.0, 0.0, 0.0),
        impulse_config=REFLECTION_TIMING_CONFIG,
    )

    reports = {report.label: report for report in result.sources}
    assert reports["north_reflected"].own_best_rms_us < 1.0  # the RMS gate alone would keep it
    assert reports["north_reflected"].rejection_reason == REJECTED_YAW_DISAGREES_WITH_OTHER_SOURCES
    assert result.consistent
    assert abs(wrap_signed_deg(result.yaw_deg - SYNTHETIC_TRUE_YAW_DEG)) < 0.5


def test_two_disagreeing_sources_are_inconsistent(tmp_path: Path) -> None:
    sources = _sources_with_one_mistimed(tmp_path, ("north_reflected", "west"))

    result = calibrate_heading(
        sources,
        reference_sweep=synthetic_reference_sweep(),
        node_position_m=(0.0, 0.0, 0.0),
        impulse_config=REFLECTION_TIMING_CONFIG,
    )

    assert len(result.accepted_sources) == 2
    assert not result.consistent


def test_bundles_captured_at_different_pitch_need_an_explicit_pitch(tmp_path: Path) -> None:
    sources = [
        HeadingSourceInput("north", write_synthetic_bundle(tmp_path / "n", SOURCE_NORTH_M), SOURCE_NORTH_M),
        HeadingSourceInput(
            "north_east", write_synthetic_bundle(tmp_path / "ne", SOURCE_NORTH_EAST_M, pitch_deg=5.0), SOURCE_NORTH_EAST_M
        ),
    ]

    with pytest.raises(ValueError, match="pitch/roll"):
        calibrate_heading(sources, reference_sweep=synthetic_reference_sweep(), node_position_m=(0.0, 0.0, 0.0))
    # Only the angle that differs needs to be given; the rolls agree.
    result = calibrate_heading(
        sources, reference_sweep=synthetic_reference_sweep(), node_position_m=(0.0, 0.0, 0.0), pitch_deg=0.0
    )
    assert (result.pitch_deg, result.roll_deg) == (0.0, 0.0)


def test_a_consistency_minimum_below_two_is_refused(tmp_path: Path) -> None:
    bundle = write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M)
    with pytest.raises(ValueError, match=">= 2"):
        calibrate_heading(
            [HeadingSourceInput("north", bundle, SOURCE_NORTH_M)],
            reference_sweep=synthetic_reference_sweep(),
            node_position_m=(0.0, 0.0, 0.0),
            fit_config=replace(HeadingFitConfig(), minimum_sources_for_consistency=1),
        )


def test_joint_yaw_is_recovered_and_a_bad_source_is_rejected(tmp_path: Path) -> None:
    sources = [
        HeadingSourceInput("north", write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M), SOURCE_NORTH_M),
        HeadingSourceInput(
            "north_east", write_synthetic_bundle(tmp_path / "ne", SOURCE_NORTH_EAST_M, seed=1), SOURCE_NORTH_EAST_M
        ),
        HeadingSourceInput(
            "west_blocked",
            write_synthetic_bundle(
                tmp_path / "west", SOURCE_WEST_M, channel_timing_error_s=BAD_SOURCE_CHANNEL_ERRORS_S, seed=2
            ),
            SOURCE_WEST_M,
        ),
    ]

    result = calibrate_heading(sources, reference_sweep=synthetic_reference_sweep(), node_position_m=(0.0, 0.0, 0.0))

    assert result.yaw_deg is not None
    assert abs(wrap_signed_deg(result.yaw_deg - SYNTHETIC_TRUE_YAW_DEG)) < 0.5
    assert result.consistent
    reports = {report.label: report for report in result.sources}
    assert reports["west_blocked"].rejection_reason == REJECTED_FIT_RMS_ABOVE_LIMIT
    assert reports["west_blocked"].own_best_rms_us > 10.0
    for label in ("north", "north_east"):
        assert reports[label].accepted
        assert reports[label].rms_at_yaw_us < 1.0
        assert abs(reports[label].bearing_error_deg) < 1.0
    assert [report.label for report in result.accepted_sources] == ["north", "north_east"]


def test_the_rejection_threshold_is_configurable(tmp_path: Path) -> None:
    bundle = write_synthetic_bundle(tmp_path / "west", SOURCE_WEST_M, channel_timing_error_s=BAD_SOURCE_CHANNEL_ERRORS_S)
    sources = [HeadingSourceInput("west_blocked", bundle, SOURCE_WEST_M)]
    lenient = replace(HeadingFitConfig(), maximum_source_fit_rms_microseconds=100.0)

    strict_result = calibrate_heading(sources, reference_sweep=synthetic_reference_sweep(), node_position_m=(0.0, 0.0, 0.0))
    lenient_result = calibrate_heading(
        sources, reference_sweep=synthetic_reference_sweep(), node_position_m=(0.0, 0.0, 0.0), fit_config=lenient
    )

    assert strict_result.yaw_deg is None and not strict_result.consistent
    assert lenient_result.yaw_deg is not None and lenient_result.sources[0].accepted


def test_source_positions_are_taken_relative_to_the_node(tmp_path: Path) -> None:
    node_m = (10.0, -3.0, 1.0)
    bundle = write_synthetic_bundle(tmp_path / "north", SOURCE_NORTH_M)
    shifted_source = tuple(n + s for n, s in zip(node_m, SOURCE_NORTH_M))

    result = calibrate_heading(
        [HeadingSourceInput("north", bundle, shifted_source)],
        reference_sweep=synthetic_reference_sweep(),
        node_position_m=node_m,
    )

    assert abs(wrap_signed_deg(result.yaw_deg - SYNTHETIC_TRUE_YAW_DEG)) < 0.5


# Real bench data (gitignored; skipped where absent): 2026-12-07 round 7.
# The worktree has no data/ checkout, so fall back to the main checkout's copy.
LIVE_BUNDLE_SUBDIRECTORY = Path("data") / "live_test" / "2026-12-07_tetra_phones"
LIVE_BUNDLE_DIRECTORY = next(
    (
        root / LIVE_BUNDLE_SUBDIRECTORY
        for root in Path(__file__).resolve().parents
        if (root / LIVE_BUNDLE_SUBDIRECTORY / "s3a_r7_bundle").is_dir()
    ),
    Path(__file__).resolve().parents[1] / LIVE_BUNDLE_SUBDIRECTORY,
)


@pytest.mark.skipif(
    not (LIVE_BUNDLE_DIRECTORY / "s3a_r7_bundle").is_dir(),
    reason="2026-12-07 tetra bench bundles (gitignored) not present",
)
def test_round_seven_bench_bundles_agree_on_yaw_104() -> None:
    """All three phones, the 7a included: its old misfit was the picker timing its louder wall reflection."""
    sources = [
        HeadingSourceInput("3a", LIVE_BUNDLE_DIRECTORY / "s3a_r7_bundle", (0.063, 1.449, 0.0)),
        HeadingSourceInput("a03s", LIVE_BUNDLE_DIRECTORY / "sa03s_r7_bundle", (0.964, 0.530, 0.0)),
        HeadingSourceInput("7a", LIVE_BUNDLE_DIRECTORY / "s7a_r7_bundle", (-1.958, -0.085, 0.0)),
    ]

    result = calibrate_heading(sources, reference_sweep=bench_reference_sweep(), node_position_m=(0.0, 0.0, 0.0))

    assert 103.0 <= result.yaw_deg <= 105.0
    assert result.consistent
    for report in result.sources:
        assert report.accepted
        assert report.own_best_rms_us < 2.0
        assert abs(report.bearing_error_deg) < 2.0
