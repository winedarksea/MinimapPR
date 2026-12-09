"""Node heading (yaw) calibration from swept-sine bundles of sources at known positions.

Pipeline per source: sweep impulse responses -> first direct arrival per mic
(``sweep_direct_path_arrivals``) -> that source's own best yaw fit. Sources
whose own fit is bad (blocked port, weak direct path) are rejected; the yaw is
fitted jointly over the rest (``heading_fit``). Every measured source is then
reported at the joint yaw: its RMS residual and the bearing error the array
would read.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.heading_calibration_bundle import load_bundle_node_recording
from minimappr.calibration.heading_calibration_config import HeadingFitConfig, SweepImpulseResponseConfig
from minimappr.calibration.heading_fit import (
    MICROSECONDS_PER_SECOND,
    ArrivalModel,
    CalibrationSource,
    fit_direction_at_yaw,
    fit_elevation_at_yaw,
    fit_yaw,
    wrap_signed_deg,
)
from minimappr.calibration.sweep_direct_path_arrivals import SweepArrivalMeasurement, measure_direct_path_arrivals

REJECTED_TOO_FEW_SWEEPS = "too_few_sweeps"
REJECTED_FIT_RMS_ABOVE_LIMIT = "fit_rms_above_limit"
REJECTED_YAW_DISAGREES_WITH_OTHER_SOURCES = "yaw_disagrees_with_other_sources"


@dataclass(frozen=True, slots=True)
class HeadingSourceInput:
    label: str
    bundle_path: Path
    position_m: tuple[float, float, float]  # ENU, same frame as the node position


@dataclass(frozen=True, slots=True)
class HeadingSourceReport:
    label: str
    truth_azimuth_deg: float
    sweep_count: int
    arrival_rel_ch0_us: tuple[float, ...]
    arrival_spread_us: tuple[float, ...]
    direct_level_db: tuple[float, ...]
    own_best_yaw_deg: float | None
    own_best_rms_us: float | None
    rejection_reason: str | None
    # At the joint yaw (None when no yaw was fitted).
    rms_at_yaw_us: float | None = None
    elevation_at_yaw_deg: float | None = None
    bearing_at_yaw_deg: float | None = None
    bearing_error_deg: float | None = None
    bearing_elevation_at_yaw_deg: float | None = None
    # |own-fit yaw - joint yaw of the other accepted sources| (accepted sources),
    # or |own-fit yaw - joint yaw| (rejected ones). None without a comparison.
    yaw_disagreement_deg: float | None = None

    @property
    def accepted(self) -> bool:
        return self.rejection_reason is None


@dataclass(frozen=True, slots=True)
class HeadingCalibrationResult:
    node_id: str
    yaw_deg: float | None
    pitch_deg: float
    roll_deg: float
    maximum_source_fit_rms_us: float
    minimum_sources_for_consistency: int
    maximum_yaw_disagreement_deg: float
    # The body-frame offsets the yaw was fitted against: the yaw is only valid with them.
    sensor_offsets_m: tuple[tuple[float, float, float], ...]
    sources: tuple[HeadingSourceReport, ...] = field(default_factory=tuple)

    @property
    def accepted_sources(self) -> tuple[HeadingSourceReport, ...]:
        return tuple(source for source in self.sources if source.accepted)

    @property
    def verified(self) -> bool:
        """Enough accepted sources to cross-check each other (one source always fits itself)."""
        return len(self.accepted_sources) >= self.minimum_sources_for_consistency

    @property
    def consistent(self) -> bool:
        """A cross-checked yaw: enough sources, each fitting it and agreeing with the others."""
        return (
            self.yaw_deg is not None
            and self.verified
            and all(
                source.rms_at_yaw_us is not None
                and source.rms_at_yaw_us <= self.maximum_source_fit_rms_us
                and source.yaw_disagreement_deg is not None
                and source.yaw_disagreement_deg <= self.maximum_yaw_disagreement_deg
                for source in self.accepted_sources
            )
        )


def _microseconds(values: NDArray[np.float64]) -> tuple[float, ...]:
    return tuple(float(value) for value in np.asarray(values) * MICROSECONDS_PER_SECOND)


def calibrate_heading(
    source_inputs: list[HeadingSourceInput],
    *,
    reference_sweep: NDArray[np.float64],
    node_position_m: tuple[float, float, float],
    node_id: str | None = None,
    sensor_offsets_m: NDArray[np.float64] | None = None,
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
    impulse_config: SweepImpulseResponseConfig = SweepImpulseResponseConfig(),
    fit_config: HeadingFitConfig = HeadingFitConfig(),
) -> HeadingCalibrationResult:
    """Fit the yaw; offsets, pitch and roll default to what the bundles captured."""
    if not source_inputs:
        raise ValueError("calibrate_heading needs at least one source bundle")
    if len({item.label for item in source_inputs}) != len(source_inputs):
        raise ValueError("source labels must be unique")
    if fit_config.minimum_sources_for_consistency < 2:
        raise ValueError("minimum_sources_for_consistency must be >= 2: one source cannot verify its own yaw")
    recordings = [load_bundle_node_recording(item.bundle_path, node_id) for item in source_inputs]
    if sensor_offsets_m is None:
        sensor_offsets_m = recordings[0].sensor_offsets_m
        for item, recording in zip(source_inputs, recordings):
            if not np.allclose(recording.sensor_offsets_m, sensor_offsets_m):
                raise ValueError(
                    f"{item.bundle_path} captured different sensor offsets; pass the offsets to fit against"
                )
    for item, recording in zip(source_inputs, recordings):
        if np.asarray(sensor_offsets_m).shape[0] != recording.audio.shape[1]:
            raise ValueError(f"{item.bundle_path}: sensor offsets do not match its {recording.audio.shape[1]} channels")
    for item, recording in zip(source_inputs, recordings):
        if pitch_deg is None and recording.pitch_deg != recordings[0].pitch_deg:
            raise ValueError(f"{item.bundle_path} captured a different pitch/roll (pitch); pass the pitch to fit at")
        if roll_deg is None and recording.roll_deg != recordings[0].roll_deg:
            raise ValueError(f"{item.bundle_path} captured a different pitch/roll (roll); pass the roll to fit at")
    pitch = recordings[0].pitch_deg if pitch_deg is None else float(pitch_deg)
    roll = recordings[0].roll_deg if roll_deg is None else float(roll_deg)
    model = ArrivalModel(np.asarray(sensor_offsets_m), pitch_deg=pitch, roll_deg=roll, config=fit_config)
    node = np.asarray(node_position_m, dtype=np.float64)

    measured_sources: list[CalibrationSource] = []
    reports: list[HeadingSourceReport] = []
    for item, recording in zip(source_inputs, recordings):
        measurement = measure_direct_path_arrivals(
            recording.audio, recording.sample_rate_hz, reference_sweep, impulse_config
        )
        offset = np.asarray(item.position_m, dtype=np.float64) - node
        truth = CalibrationSource(
            label=item.label,
            measured_arrival_s=measurement.median_arrival_s,
            offset_from_node_m=(float(offset[0]), float(offset[1]), float(offset[2])),
        )
        reports.append(_measurement_report(truth, measurement, model, fit_config))
        if measurement.sweep_count:
            measured_sources.append(truth)

    reports = _reject_disagreeing_sources(reports, measured_sources, model, fit_config)
    accepted_labels = {report.label for report in reports if report.accepted}
    accepted_sources = [source for source in measured_sources if source.label in accepted_labels]
    yaw_deg = fit_yaw(accepted_sources, model, fit_config).yaw_deg if accepted_sources else None
    if yaw_deg is not None:
        sources_by_label = {source.label: source for source in measured_sources}
        disagreements = _yaw_disagreements_deg(reports, accepted_sources, model, yaw_deg, fit_config)
        reports = [
            replace(
                _with_yaw_diagnostics(report, sources_by_label.get(report.label), model, yaw_deg, fit_config),
                yaw_disagreement_deg=disagreements.get(report.label),
            )
            for report in reports
        ]
    return HeadingCalibrationResult(
        node_id=recordings[0].node_id,
        yaw_deg=yaw_deg,
        pitch_deg=pitch,
        roll_deg=roll,
        maximum_source_fit_rms_us=fit_config.maximum_source_fit_rms_microseconds,
        minimum_sources_for_consistency=fit_config.minimum_sources_for_consistency,
        maximum_yaw_disagreement_deg=fit_config.maximum_yaw_disagreement_deg,
        sensor_offsets_m=tuple(
            (float(row[0]), float(row[1]), float(row[2])) for row in np.asarray(sensor_offsets_m, dtype=np.float64)
        ),
        sources=tuple(reports),
    )


def _leave_one_out_disagreements_deg(
    reports: list[HeadingSourceReport],
    accepted_sources: list[CalibrationSource],
    model: ArrivalModel,
    fit_config: HeadingFitConfig,
) -> dict[str, float]:
    """Each accepted source's own-fit yaw against the joint yaw of the other accepted sources."""
    own_yaw_by_label = {report.label: report.own_best_yaw_deg for report in reports}
    disagreements: dict[str, float] = {}
    for source in accepted_sources:
        others = [other for other in accepted_sources if other.label != source.label]
        if not others or own_yaw_by_label[source.label] is None:
            continue
        others_yaw_deg = fit_yaw(others, model, fit_config).yaw_deg
        disagreements[source.label] = abs(wrap_signed_deg(own_yaw_by_label[source.label] - others_yaw_deg))
    return disagreements


def _reject_disagreeing_sources(
    reports: list[HeadingSourceReport],
    measured_sources: list[CalibrationSource],
    model: ArrivalModel,
    fit_config: HeadingFitConfig,
) -> list[HeadingSourceReport]:
    """Drop the worst-disagreeing source while a majority can still outvote it.

    A source timed off a reflection fits itself well (yaw and elevation free),
    so the RMS gate passes it; only the other sources' yaw exposes it. With
    the minimum count left, a disagreement can't say which source is wrong, so
    nothing more is dropped and ``consistent`` reports the conflict instead.
    """
    reports = list(reports)
    while True:
        accepted_labels = {report.label for report in reports if report.accepted}
        accepted = [source for source in measured_sources if source.label in accepted_labels]
        if len(accepted) <= fit_config.minimum_sources_for_consistency:
            return reports
        disagreements = _leave_one_out_disagreements_deg(reports, accepted, model, fit_config)
        worst_label = max(disagreements, key=disagreements.__getitem__)
        if disagreements[worst_label] <= fit_config.maximum_yaw_disagreement_deg:
            return reports
        reports = [
            replace(report, rejection_reason=REJECTED_YAW_DISAGREES_WITH_OTHER_SOURCES)
            if report.label == worst_label
            else report
            for report in reports
        ]


def _yaw_disagreements_deg(
    reports: list[HeadingSourceReport],
    accepted_sources: list[CalibrationSource],
    model: ArrivalModel,
    joint_yaw_deg: float,
    fit_config: HeadingFitConfig,
) -> dict[str, float]:
    disagreements = _leave_one_out_disagreements_deg(reports, accepted_sources, model, fit_config)
    for report in reports:
        if not report.accepted and report.own_best_yaw_deg is not None:
            disagreements[report.label] = abs(wrap_signed_deg(report.own_best_yaw_deg - joint_yaw_deg))
    return disagreements


def _measurement_report(
    source: CalibrationSource,
    measurement: SweepArrivalMeasurement,
    model: ArrivalModel,
    fit_config: HeadingFitConfig,
) -> HeadingSourceReport:
    """The source's own measurement, own best yaw, and whether it may join the joint fit."""
    if measurement.sweep_count == 0:
        return HeadingSourceReport(
            label=source.label,
            truth_azimuth_deg=source.truth_azimuth_deg,
            sweep_count=0,
            arrival_rel_ch0_us=(),
            arrival_spread_us=(),
            direct_level_db=(),
            own_best_yaw_deg=None,
            own_best_rms_us=None,
            rejection_reason=REJECTED_TOO_FEW_SWEEPS,
        )
    own_fit = fit_yaw([source], model, fit_config)
    own_rms_us = own_fit.rms_residual_us[0]
    rejection_reason = None
    if measurement.sweep_count < fit_config.minimum_sweeps_per_source:
        rejection_reason = REJECTED_TOO_FEW_SWEEPS
    elif own_rms_us > fit_config.maximum_source_fit_rms_microseconds:
        rejection_reason = REJECTED_FIT_RMS_ABOVE_LIMIT
    return HeadingSourceReport(
        label=source.label,
        truth_azimuth_deg=source.truth_azimuth_deg,
        sweep_count=measurement.sweep_count,
        arrival_rel_ch0_us=_microseconds(measurement.median_arrival_s),
        arrival_spread_us=_microseconds(measurement.arrival_spread_s),
        direct_level_db=tuple(float(value) for value in measurement.mean_direct_level_db),
        own_best_yaw_deg=own_fit.yaw_deg,
        own_best_rms_us=own_rms_us,
        rejection_reason=rejection_reason,
    )


def _with_yaw_diagnostics(
    report: HeadingSourceReport,
    source: CalibrationSource | None,
    model: ArrivalModel,
    yaw_deg: float,
    fit_config: HeadingFitConfig,
) -> HeadingSourceReport:
    if source is None:
        return report
    elevation_deg, rms_us = fit_elevation_at_yaw(source, model, yaw_deg, fit_config)
    direction = fit_direction_at_yaw(source, model, yaw_deg, fit_config)
    return replace(
        report,
        rms_at_yaw_us=rms_us,
        elevation_at_yaw_deg=elevation_deg,
        bearing_at_yaw_deg=direction.azimuth_deg,
        bearing_error_deg=wrap_signed_deg(direction.azimuth_deg - source.truth_azimuth_deg),
        bearing_elevation_at_yaw_deg=direction.elevation_deg,
    )
