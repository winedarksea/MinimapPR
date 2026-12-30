"""How well the tetras place each phone's sweeps, alone and with the other phones' help.

The phone that played a sweep never helps to locate it, and the clocks used for
the others are solved again without it; otherwise the answer would be fed back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from minimappr.calibration.heading_calibration_config import HeadingFitConfig
from minimappr.calibration.heading_fit import ArrivalModel, CalibrationSource, fit_direction_at_yaw, fit_yaw, wrap_signed_deg
from minimappr.calibration.phone_alignment.alignment_config import PhoneAlignmentConfig
from minimappr.calibration.phone_alignment.arrival_table import SweepArrival
from minimappr.calibration.phone_alignment.clock_position_solve import (
    ContradictoryArrivalsError,
    SessionPriors,
    SessionSolution,
    UnconnectedSessionError,
    solve_session,
)
from minimappr.calibration.phone_alignment.session_alignment import SessionAlignment
from minimappr.calibration.phone_alignment.tetra_receivers import BundleReceiver
from minimappr.spatial_audio.geometry import orientation_rotation_matrix

MINIMUM_BEARING_CHANNELS = 3
# What a phone's place is compared with. Only a taped position is independent of the sound.
TAPED_REFERENCE = "taped_position"
SOLVER_REFERENCE = "solver_position"
_START_RANGES_M = (0.5, 1.5, 5.0, 15.0, 50.0, 150.0, 500.0)
_START_AZIMUTH_COUNT = 24
_POLISHED_START_COUNT = 6
_MAXIMUM_POLISH_EVALUATIONS = 200
_UNKNOWN_HEIGHT_STD_M = 5.0


@dataclass(frozen=True, slots=True)
class _Reception:
    """One microphone's mean arrival, relative to the play time it is solved with."""

    node_id: str
    position_m: NDArray[np.float64]
    time_s: float
    common_std_s: float  # clock, node position, path: shared by the node's microphones


def _is_array(node: BundleReceiver) -> bool:
    return node.sensor_offsets_m.shape[0] >= MINIMUM_BEARING_CHANNELS


def _is_taped(alignment: SessionAlignment, phone_id: str) -> bool:
    return alignment.phones[phone_id].placement.source == "taped"


def _reference_position(alignment: SessionAlignment, phone_id: str) -> NDArray[np.float64]:
    """The taped position, else the solver's own: comparing with that one is no test of accuracy."""
    if _is_taped(alignment, phone_id):
        return alignment.phones[phone_id].placement.position_m
    return alignment.solution.phones[phone_id].position_m


def _channel_times(alignment: SessionAlignment, phone_id: str, node_id: str) -> NDArray[np.float64] | None:
    """Median over sweeps of each microphone's arrival relative to the array mean."""
    rows = [
        np.asarray(item.channel_times_s) - item.time_s
        for item in alignment.solution.arrivals_used
        if item.emitter_id == phone_id and item.receiver_id == node_id
    ]
    return np.median(rows, axis=0) if rows else None


def _heading_sources(alignment: SessionAlignment, node: BundleReceiver, without: str | None = None) -> list[CalibrationSource]:
    sources = []
    for phone_id, solution in alignment.solution.phones.items():
        times = _channel_times(alignment, phone_id, node.node_id)
        if phone_id == without or times is None or not (_is_taped(alignment, phone_id) or solution.position_is_determined):
            continue
        offset = _reference_position(alignment, phone_id) - node.position_m
        if math.hypot(offset[0], offset[1]) > 1e-3:
            sources.append(CalibrationSource(phone_id, times, tuple(float(axis) for axis in offset)))
    return sources


def _arrival_model(node: BundleReceiver, config: HeadingFitConfig) -> ArrivalModel:
    return ArrivalModel(
        node.sensor_offsets_m,
        pitch_deg=float(node.orientation.get("pitch_deg") or 0.0),
        roll_deg=float(node.orientation.get("roll_deg") or 0.0),
        config=config,
    )


def _heading_report(alignment: SessionAlignment, node: BundleReceiver) -> dict[str, Any]:
    config = HeadingFitConfig(speed_of_sound_mps=alignment.solution.speed_of_sound_mps)
    model = _arrival_model(node, config)
    sources = _heading_sources(alignment, node)
    recorded_yaw = node.orientation.get("yaw_deg")
    report: dict[str, Any] = {"node_id": node.node_id, "recorded_yaw_deg": recorded_yaw, "source_count": len(sources)}
    if not sources:
        return report | {"fitted_yaw_deg": None, "reason": "no phone of known position was heard"}
    fit = fit_yaw(sources, model, config)
    report["fitted_yaw_deg"] = wrap_signed_deg(fit.yaw_deg)
    report["yaw_error_deg"] = None if recorded_yaw is None else wrap_signed_deg(recorded_yaw - fit.yaw_deg)
    report["untaped_phone_ids"] = [source.label for source in sources if not _is_taped(alignment, source.label)]
    # One source always fits itself at some yaw, so it proves nothing.
    report["yaw_is_cross_checked"] = len(sources) >= config.minimum_sources_for_consistency
    report["fit_rms_us"] = dict(zip((source.label for source in sources), fit.rms_residual_us))
    report["microphone_geometry_fits"] = max(fit.rms_residual_us) <= config.maximum_source_fit_rms_microseconds
    bearings = {}
    for source in sources:
        is_taped = _is_taped(alignment, source.label)
        comparison = "bearing_error" if is_taped else "bearing_difference_from_solver"
        entry = {
            "reference": TAPED_REFERENCE if is_taped else SOLVER_REFERENCE,
            "reference_azimuth_deg": source.truth_azimuth_deg,
        }
        for name, yaw in (("recorded_yaw", recorded_yaw), ("fitted_yaw", fit.yaw_deg)):
            if yaw is None:
                continue
            measured = fit_direction_at_yaw(source, model, float(yaw), config).azimuth_deg
            entry[f"{comparison}_at_{name}_deg"] = wrap_signed_deg(measured - source.truth_azimuth_deg)
        bearings[source.label] = entry
    return report | {"bearings": bearings}


def _node_receptions(
    alignment: SessionAlignment, node: BundleReceiver, phone_id: str, yaw_deg: float, play_zero: Mapping[int, float], config
) -> list[_Reception]:
    heard = [
        item
        for item in alignment.solution.arrivals_used
        if item.emitter_id == phone_id and item.receiver_id == node.node_id and item.emission_index in play_zero
    ]
    if not heard:
        return []
    rows = [np.asarray(item.channel_times_s) - play_zero[item.emission_index] for item in heard]
    node_clock_std_s = max(node.clock_std_seconds_by_segment[item.segment] for item in heard)
    orientation = SimpleNamespace(
        yaw_deg=yaw_deg,
        pitch_deg=float(node.orientation.get("pitch_deg") or 0.0),
        roll_deg=float(node.orientation.get("roll_deg") or 0.0),
    )
    microphones = node.position_m + node.sensor_offsets_m @ orientation_rotation_matrix(orientation).T
    speed = alignment.solution.speed_of_sound_mps
    common = math.sqrt(
        node_clock_std_s**2 + (node.position_std_m / speed) ** 2 + config.solve.path_bias_std_seconds**2
    )
    return [
        _Reception(node.node_id, position, float(time), common)
        for position, time in zip(microphones, np.median(rows, axis=0))
    ]


def _phone_receptions(
    alignment: SessionAlignment, helpers: SessionSolution, phone_id: str, play_zero: Mapping[int, float], config
) -> list[_Reception]:
    receptions = []
    for helper_id, helper in helpers.phones.items():
        if not helper.clock_is_determined:
            continue
        times = [
            float(helper.clock.time_at_sample(item.time_s * helper.clock.sample_rate_hz, item.segment))
            - play_zero[item.emission_index]
            for item in alignment.solution.arrivals_used
            if item.emitter_id == phone_id
            and item.receiver_id == helper_id
            and item.emission_index in play_zero
            and item.segment in helper.clock.offset_s_by_segment
        ]
        if times:
            common = math.sqrt(
                helper.clock_std_s**2
                + (helper.position_std_m / alignment.solution.speed_of_sound_mps) ** 2
                + config.solve.path_bias_std_seconds**2
            )
            receptions.append(_Reception(helper_id, helper.position_m, float(np.median(times)), common))
    return receptions


def _locate(receptions: list[_Reception], speed_mps: float, height_m: float, channel_std_s: float) -> NDArray[np.float64] | None:
    """Source position from arrival times; the play time is unknown, each node shares one error."""
    if len(receptions) < 4:
        return None
    node_ids = sorted({item.node_id for item in receptions})
    node_index = np.asarray([node_ids.index(item.node_id) for item in receptions])
    positions = np.asarray([item.position_m for item in receptions])
    times = np.asarray([item.time_s for item in receptions])
    common = np.asarray([next(i.common_std_s for i in receptions if i.node_id == node_id) for node_id in node_ids])

    def residual(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        flight = np.linalg.norm(positions - parameters[:3], axis=1) / speed_mps
        misfit = times - parameters[3] - flight - parameters[4:][node_index] * common[node_index]
        return np.concatenate(
            [misfit / channel_std_s, parameters[4:], [(parameters[2] - height_m) / _UNKNOWN_HEIGHT_STD_M]]
        )

    centre = np.mean(positions, axis=0)
    starts = []
    for range_m in _START_RANGES_M:
        for azimuth in np.arange(_START_AZIMUTH_COUNT) * 2.0 * math.pi / _START_AZIMUTH_COUNT:
            start = centre + range_m * np.asarray([math.cos(azimuth), math.sin(azimuth), 0.0])
            play = float(np.mean(times - np.linalg.norm(positions - start, axis=1) / speed_mps))
            parameters = np.concatenate([start, [play], np.zeros(len(node_ids))])
            starts.append((float(np.sum(residual(parameters) ** 2)), tuple(parameters)))
    best = None
    for _, start in sorted(starts)[:_POLISHED_START_COUNT]:
        solution = least_squares(residual, np.asarray(start), x_scale="jac", max_nfev=_MAXIMUM_POLISH_EVALUATIONS)
        if best is None or solution.cost < best.cost:
            best = solution
    return best.x[:3]


def _place(
    estimate: NDArray[np.float64] | None, truth: NDArray[np.float64], node: BundleReceiver, is_taped: bool
) -> dict[str, Any] | None:
    if estimate is None:
        return None
    to_truth, to_estimate = truth - node.position_m, estimate - node.position_m
    azimuth_error = math.degrees(math.atan2(to_estimate[0], to_estimate[1]) - math.atan2(to_truth[0], to_truth[1]))
    comparison = "error" if is_taped else "difference_from_solver"
    return {
        f"range_{comparison}_m": float(np.linalg.norm(to_estimate) - np.linalg.norm(to_truth)),
        f"bearing_{comparison}_deg": wrap_signed_deg(azimuth_error),
        f"position_{comparison}_m": float(np.linalg.norm(estimate - truth)),
    }


def _solution_without(alignment: SessionAlignment, phone_id: str, config: PhoneAlignmentConfig) -> tuple[SessionSolution | None, str | None]:
    arrivals = [item for item in alignment.solution.arrivals_used if phone_id not in (item.emitter_id, item.receiver_id)]
    phones = {key: value for key, value in alignment.priors.phones.items() if key != phone_id}
    if not phones:
        return None, "there is no other phone"
    priors: SessionPriors = replace(alignment.priors, phones=phones)
    rates = {key: alignment.phones[key].run.sample_rate_hz for key in phones}
    try:
        return solve_session(arrivals, priors, rates, config.solve), None
    except (ContradictoryArrivalsError, UnconnectedSessionError) as exc:
        return None, str(exc)


def tetra_accuracy_report(alignment: SessionAlignment, config: PhoneAlignmentConfig) -> dict[str, Any]:
    arrays = [node for node in alignment.nodes if _is_array(node) and node.carries_gps_time]
    headings = [_heading_report(alignment, node) for node in arrays]
    fit_config = HeadingFitConfig(speed_of_sound_mps=alignment.solution.speed_of_sound_mps)
    sources = []
    for phone_id in alignment.solution.phones:
        truth, is_taped = _reference_position(alignment, phone_id), _is_taped(alignment, phone_id)
        heard: list[SweepArrival] = [
            item for item in alignment.solution.arrivals_used if item.emitter_id == phone_id and item.channel_times_s
        ]
        if not heard:
            continue
        play_zero = {item.emission_index: alignment.solution.play_time_s[(phone_id, item.emission_index)] for item in heard}
        helpers, helper_reason = _solution_without(alignment, phone_id, config)
        alone: list[_Reception] = []
        helped: list[_Reception] = []
        heard_by = {item.receiver_id for item in heard}
        hearing_arrays = [node for node in arrays if node.node_id in heard_by]
        without_recorded_yaw = [node.node_id for node in hearing_arrays if node.orientation.get("yaw_deg") is None]
        for node in hearing_arrays:
            yaw = node.orientation.get("yaw_deg")
            if yaw is not None:
                alone += _node_receptions(alignment, node, phone_id, float(yaw), play_zero, config)
            others = _heading_sources(alignment, node, without=phone_id)
            if len(others) >= 2:
                yaw = fit_yaw(others, _arrival_model(node, fit_config), fit_config).yaw_deg
            if yaw is not None:
                helped += _node_receptions(alignment, node, phone_id, float(yaw), play_zero, config)
        extra = _phone_receptions(alignment, helpers, phone_id, play_zero, config) if helpers is not None else []
        nearest = min(
            hearing_arrays,
            key=lambda node: float(np.linalg.norm(truth - node.position_m)),
            default=None,
        )
        if nearest is None:
            continue
        speed = alignment.solution.speed_of_sound_mps
        floor = config.timing.arrival_std_floor_seconds
        sources.append(
            {
                "phone_id": phone_id,
                "nearest_node_id": nearest.node_id,
                "reference": TAPED_REFERENCE if is_taped else SOLVER_REFERENCE,
                "reference_range_m": float(np.linalg.norm(truth - nearest.position_m)),
                "tetras_only": _place(_locate(alone, speed, nearest.position_m[2], floor), truth, nearest, is_taped),
                "tetras_and_other_phones": _place(_locate(helped + extra, speed, nearest.position_m[2], floor), truth, nearest, is_taped)
                if extra and helped
                else None,
                "helping_phone_ids": sorted({item.node_id for item in extra}),
                "nodes_without_recorded_yaw": without_recorded_yaw,
                "no_help_reason": None if extra else (helper_reason or "no other phone heard this one"),
            }
        )
    return {"headings": headings, "sources": sources}
