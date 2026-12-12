"""Sidecar pair TDOAs of three point nodes -> a height-constrained ``LocalizationResult``.

Adapter between the render handoff (``rust_tdoa_solve.py``) and
``height_constrained_horizontal_solve.py``: builds the per-node noise inputs
(surveyed position error, node clock variance, correlation std) and maps the
outcome onto the shared result model and the stored-detection record.

``heard`` maps to ``None``: the detection stays at its node, but the record
still says why (``height_constrained_feature_record``).

A missing surveyed position std or node clock 1-sigma raises ``ValueError``
instead of reading as zero: a zero error would make the outcome optimistic.

Rust port: ``minimappr-core/src/height_constrained/localization.rs``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from minimappr.core.height_constrained_horizontal_geometry import (
    HeightConstrainedSolverConfig,
    PointNodePairTdoa,
    PointNodeSensor,
)
from minimappr.core.height_constrained_horizontal_solve import (
    HeightConstrainedHorizontalOutcome,
    HorizontalOutcomeKind,
    solve_height_constrained_horizontal,
)
from minimappr.core.pair_timing_uncertainty import MINIMUM_PAIR_MEASUREMENT_QUALITY
from minimappr.core.range_projection import (
    RANGE_BEARING_PROJECTED,
    RANGE_REFINED,
    apply_unobservable_range_haircut,
)
from minimappr.core.tdoa_measurements import normalized_pair_quality
from minimappr.models import (
    LOCALIZATION_HEIGHT_CONSTRAINT_FEATURE_KEY,
    LocalizationHeightAssumption,
    LocalizationResult,
)

HEIGHT_CONSTRAINED_ALGORITHM = "height_constrained_tdoa"
HEIGHT_CONSTRAINED_FEATURE_KEY = LOCALIZATION_HEIGHT_CONSTRAINT_FEATURE_KEY
TRIANGLE_PAIR_COUNT = 3
# Pair clock sigmas arrive as f32 on the sidecar wire; a node variance this
# far below zero (relative to the largest pair variance) is rounding, not an
# inconsistent statement.
PAIR_CLOCK_VARIANCE_RELATIVE_TOLERANCE = 1.0e-5

_RANGE_MODE_BY_OUTCOME = {
    HorizontalOutcomeKind.HORIZONTAL_POSITION: RANGE_REFINED,
    HorizontalOutcomeKind.BEARING: RANGE_BEARING_PROJECTED,
}


@dataclass(frozen=True, slots=True)
class HeightConstrainedSolveRequest:
    """What the handoff knows beyond the pairs: node identity and stated errors."""

    config: HeightConstrainedSolverConfig
    sensor_node_ids: Mapping[str, str]
    # Surveyed node position 1-sigma per sensor (m); a missing entry raises.
    sensor_position_std_m: Mapping[str, float | None]
    # Node clock 1-sigma per sensor (s); any missing -> derive every node's
    # from the pairs' clock uncertainties (missing there too raises).
    sensor_clock_offset_std_s: Mapping[str, float | None] | None = None


def three_distinct_point_nodes(ordered_sensor_ids: list[str], sensor_node_ids: Mapping[str, str]) -> bool:
    node_ids = [sensor_node_ids.get(sensor_id) for sensor_id in ordered_sensor_ids]
    return len(ordered_sensor_ids) == 3 and None not in node_ids and len(set(node_ids)) == 3


def clock_variances_from_pair_uncertainties(pair_clock_std_s: Mapping[tuple[int, int], float]) -> list[float]:
    """Per-node clock variance from pair-level ``hypot(sigma_a, sigma_b)`` values.

    All three pairs determine it (``v_a = (s_ab^2 + s_ac^2 - s_bc^2) / 2``); a
    clearly negative ``v`` means the pair statements contradict each other and
    raises. With two pairs the split is not identifiable, so each node takes
    the conservative bound: the full variance of its largest pair.
    """
    pair_variance = {tuple(sorted(pair)): std_s * std_s for pair, std_s in pair_clock_std_s.items()}
    if len(pair_variance) == TRIANGLE_PAIR_COUNT:
        tolerance_s2 = PAIR_CLOCK_VARIANCE_RELATIVE_TOLERANCE * max(pair_variance.values())
        variances = []
        for node in range(3):
            first, second = (other for other in range(3) if other != node)
            own_pairs = pair_variance[tuple(sorted((node, first)))] + pair_variance[tuple(sorted((node, second)))]
            variance = 0.5 * (own_pairs - pair_variance[(first, second)])
            if variance < -tolerance_s2:
                raise ValueError(
                    f"pair clock uncertainties are inconsistent: node {node} variance {variance:.3e} s^2 < 0"
                )
            variances.append(max(variance, 0.0))
        return variances
    variances = [0.0, 0.0, 0.0]
    for (node_a, node_b), variance in pair_variance.items():
        variances[node_a] = max(variances[node_a], variance)
        variances[node_b] = max(variances[node_b], variance)
    return variances


def point_node_inputs(
    *,
    ordered_sensor_ids: list[str],
    sensor_positions: Mapping[str, np.ndarray],
    pair_tdoas: list[dict],
    request: HeightConstrainedSolveRequest,
    reference_time_std_s: float,
) -> tuple[list[PointNodeSensor], list[PointNodePairTdoa], float]:
    """Solve inputs plus the mean normalized pair quality."""
    pairs: list[PointNodePairTdoa] = []
    qualities: list[float] = []
    pair_clock_std_s: dict[tuple[int, int], float | None] = {}
    for pair in pair_tdoas:
        index_a, index_b = int(pair["ch_a"]), int(pair["ch_b"])
        lag_s = float(pair["lag_seconds"])
        if index_a == index_b or not math.isfinite(lag_s):
            continue
        quality = max(MINIMUM_PAIR_MEASUREMENT_QUALITY, normalized_pair_quality(float(pair.get("confidence", 0.0))))
        qualities.append(quality)
        # The handoff weight's model: variance = reference^2 / quality.
        pairs.append(PointNodePairTdoa(index_a, index_b, lag_s, reference_time_std_s / math.sqrt(quality)))
        pair_clock = pair.get("timing_uncertainty_seconds")
        pair_clock_std_s[(index_a, index_b)] = None if pair_clock is None else float(pair_clock)
    stated_clock = request.sensor_clock_offset_std_s
    if stated_clock is not None and all(stated_clock.get(sensor_id) is not None for sensor_id in ordered_sensor_ids):
        clock_variances = [float(stated_clock[sensor_id]) ** 2 for sensor_id in ordered_sensor_ids]
    else:
        if any(std_s is None for std_s in pair_clock_std_s.values()):
            raise ValueError("height-constrained solve: no node clock sigma and a pair without its clock uncertainty")
        clock_variances = clock_variances_from_pair_uncertainties(pair_clock_std_s)  # type: ignore[arg-type]
    position_stds = [request.sensor_position_std_m.get(sensor_id) for sensor_id in ordered_sensor_ids]
    if any(std_m is None for std_m in position_stds):
        raise ValueError("height-constrained solve: a node has no stated position accuracy (position_std_m)")
    sensors = [
        PointNodeSensor(
            sensor_id=sensor_id,
            position_m=tuple(float(axis) for axis in np.asarray(sensor_positions[sensor_id], dtype=np.float64)[:3]),
            position_std_m=float(position_stds[index]),
            clock_offset_variance_s2=clock_variances[index],
        )
        for index, sensor_id in enumerate(ordered_sensor_ids)
    ]
    mean_quality = float(np.mean(qualities)) if qualities else 0.0
    return sensors, pairs, mean_quality


def localization_result_from_outcome(
    outcome: HeightConstrainedHorizontalOutcome,
    *,
    config: HeightConstrainedSolverConfig,
    confidence: float,
    reference_sensor: str,
    timing_std_m: float,
) -> LocalizationResult | None:
    """The shared result for a placed or bearing outcome; ``None`` for heard."""
    range_mode = _RANGE_MODE_BY_OUTCOME.get(outcome.kind)
    if range_mode is None or outcome.position_m is None or outcome.horizontal_covariance_m2 is None:
        return None
    covariance = outcome.position_covariance_m2(config.vertical_variance_m2)
    horizontal_trace_m2 = outcome.horizontal_covariance_m2[0][0] + outcome.horizontal_covariance_m2[1][1]
    range_observability = (
        float(np.clip(1.0 - outcome.radial_std_m / max(outcome.range_m, outcome.radial_std_m), 0.0, 1.0))
        if outcome.radial_std_m is not None and outcome.range_m is not None and outcome.range_m > 0.0
        else 0.0
    )
    haircut_confidence, haircut_observability = apply_unobservable_range_haircut(
        mode=range_mode, confidence=float(np.clip(confidence, 0.0, 1.0)), range_observability=range_observability
    )
    return LocalizationResult(
        position_m=outcome.position_m,
        confidence=haircut_confidence,
        gdop=math.sqrt(max(horizontal_trace_m2, 0.0)) / timing_std_m,
        reference_sensor=reference_sensor,
        position_covariance_m2=covariance,
        range_observability=haircut_observability,
        residual_rms_seconds=None,
        range_projection_mode=range_mode,
        attempted_algorithm=HEIGHT_CONSTRAINED_ALGORITHM,
        resolved_algorithm=HEIGHT_CONSTRAINED_ALGORITHM,
        height_assumption=LocalizationHeightAssumption(
            source_z_min_m=outcome.source_z_min_m,
            source_z_max_m=outcome.source_z_max_m,
            plane_z_m=outcome.plane_z_m,
        ),
        horizontal_outcome=outcome.kind.value,
        alternative_positions_m=list(outcome.alternative_positions_m),
    )


def height_constrained_feature_record(
    outcome: HeightConstrainedHorizontalOutcome, *, gdop: float | None = None
) -> dict[str, object]:
    """``feature_summary["localization_height_constraint"]`` of the stored
    detection (``DetectionEvent`` lifts ``height_assumption``, ``outcome`` and
    ``alternative_positions_m`` into typed fields). Same keys as the sidecar's
    record (``dsp_compute_height_constrained.rs``)."""
    return {
        "outcome": outcome.kind.value,
        "reason": outcome.reason.value,
        "height_assumption": LocalizationHeightAssumption(
            source_z_min_m=outcome.source_z_min_m,
            source_z_max_m=outcome.source_z_max_m,
            plane_z_m=outcome.plane_z_m,
        ).model_dump(mode="json"),
        "centroid_xy_m": list(outcome.centroid_xy_m),
        "horizontal_covariance_m2": (
            [list(row) for row in outcome.horizontal_covariance_m2] if outcome.horizontal_covariance_m2 else None
        ),
        "range_m": outcome.range_m,
        "radial_std_m": outcome.radial_std_m,
        "azimuth_deg": math.degrees(outcome.azimuth_rad) if outcome.azimuth_rad is not None else None,
        "azimuth_std_deg": math.degrees(outcome.azimuth_std_rad) if outcome.azimuth_std_rad is not None else None,
        "closure_chi2": outcome.closure_chi2,
        "gdop": gdop if gdop is not None and math.isfinite(gdop) else None,
        "alternative_positions_m": [list(position) for position in outcome.alternative_positions_m],
    }


def solve_height_constrained_localization(
    *,
    ordered_sensor_ids: list[str],
    sensor_positions: Mapping[str, np.ndarray],
    pair_tdoas: list[dict],
    request: HeightConstrainedSolveRequest,
    sound_speed_mps: float,
    reference_time_std_s: float,
) -> tuple[LocalizationResult | None, HeightConstrainedHorizontalOutcome]:
    """Raises ``ValueError`` when the inputs are not three connected point nodes."""
    if not three_distinct_point_nodes(ordered_sensor_ids, request.sensor_node_ids):
        raise ValueError("height-constrained solve needs three sensors on three distinct nodes")
    sensors, pairs, mean_quality = point_node_inputs(
        ordered_sensor_ids=ordered_sensor_ids,
        sensor_positions=sensor_positions,
        pair_tdoas=pair_tdoas,
        request=request,
        reference_time_std_s=reference_time_std_s,
    )
    outcome = solve_height_constrained_horizontal(sensors, pairs, sound_speed_mps, request.config)
    reference_sensor = ordered_sensor_ids[0]
    result = localization_result_from_outcome(
        outcome,
        config=request.config,
        confidence=mean_quality,
        reference_sensor=reference_sensor,
        timing_std_m=sound_speed_mps * reference_time_std_s,
    )
    return result, outcome
