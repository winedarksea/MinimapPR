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
    # The body-frame offsets the yaw was fitted against: the yaw is only valid with them.
    sensor_offsets_m: tuple[tuple[float, float, float], ...]
    sources: tuple[HeadingSourceReport, ...] = field(default_factory=tuple)

    @property
    def accepted_sources(self) -> tuple[HeadingSourceReport, ...]:
        return tuple(source for source in self.sources if source.accepted)

    @property
    def consistent(self) -> bool:
        """A yaw exists and every accepted source fits it within the RMS limit."""
        return self.yaw_deg is not None and all(
            source.rms_at_yaw_us is not None and source.rms_at_yaw_us <= self.maximum_source_fit_rms_us
            for source in self.accepted_sources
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

    accepted_labels = {report.label for report in reports if report.accepted}
    accepted_sources = [source for source in measured_sources if source.label in accepted_labels]
    yaw_deg = fit_yaw(accepted_sources, model, fit_config).yaw_deg if accepted_sources else None
    if yaw_deg is not None:
        sources_by_label = {source.label: source for source in measured_sources}
        reports = [
            _with_yaw_diagnostics(report, sources_by_label.get(report.label), model, yaw_deg, fit_config)
            for report in reports
        ]
    return HeadingCalibrationResult(
        node_id=recordings[0].node_id,
        yaw_deg=yaw_deg,
        pitch_deg=pitch,
        roll_deg=roll,
        maximum_source_fit_rms_us=fit_config.maximum_source_fit_rms_microseconds,
        sensor_offsets_m=tuple(
            (float(row[0]), float(row[1]), float(row[2])) for row in np.asarray(sensor_offsets_m, dtype=np.float64)
        ),
        sources=tuple(reports),
    )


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
