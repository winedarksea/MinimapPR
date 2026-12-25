"""Bridge: solve a tetrahedral position from Rust-measured pairwise TDOAs.

The Rust sidecar already measures pairwise TDOAs and a steering direction for the
single-node tetrahedral array, but historically it also produced its own SRP-PHAT
*position*, bypassing the Python Cartesian solver (and its observability/range
handling). This module re-homes the *solve* to Python: feed Rust's TDOAs + bearing
into :func:`solve_cartesian_tdoa` so the production single-node path and the Python
multi-node fuser share one estimator. The sidecar keeps its TDOA front-end.

Channel indices in the Rust ``pair_tdoas`` are positional and index the solve's
ordered sensors (channel ``i`` -> ``ordered_sensor_ids[i]``; for a solve with
provenance that is ``solve_provenance.sensors``, not the reporting node's
channels); the sign/order of the lag matches the Python GCC-PHAT convention
(guarded by the Rust oracle test
``sirith_fixture_pair_tdoas_match_python_oracle_signs_and_order``).

The id map must be complete: an index outside ``ordered_sensor_ids`` or a
sensor without a position raises ``ValueError``. Silently skipping such a pair
used to turn a mis-mapped cluster solve into a plausible wrong position.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from minimappr.core.cartesian_tdoa import (
    localization_result_from_cartesian_solve,
    solve_cartesian_tdoa,
)
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.far_field_model_selection import (
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
)
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.height_constrained_horizontal_solve import HeightConstrainedHorizontalOutcome
from minimappr.core.height_constrained_localization import (
    HeightConstrainedSolveRequest,
    solve_height_constrained_localization,
)
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.subspace_bearing import BearingPrior
from minimappr.core.pair_timing_uncertainty import (
    MINIMUM_PAIR_MEASUREMENT_QUALITY,
    inverse_variance_pair_weight,
    solver_reference_time_std_seconds,
)
from minimappr.core.tdoa_measurements import (
    PairTdoaMeasurement,
    normalized_pair_quality,
    solve_reference_tdoas,
)
from minimappr.core.tdoa_outlier_refit import DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION, DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
from minimappr.models import LocalizationResult


MIN_PAIR_MEASUREMENTS = 3
# Below this the 3-D Cartesian solve is not attempted; three point nodes go to
# ``solve_height_constrained_from_rust_tdoas`` instead (an explicit height
# band, not a lowered threshold).
MIN_CARTESIAN_SENSOR_COUNT = 4


def _bearing_prior_from_direction(
    steering_direction: tuple[float, float, float] | None,
    *,
    quality: float,
    bearing_strength: float = 1.0,
) -> BearingPrior | None:
    """Build a ``BearingPrior`` from the sidecar's single-node steering direction.

    ``quality`` is the TDOA-pair-derived confidence in that direction (mean
    GCC-PHAT correlation peak); ``bearing_strength`` is the operator-configured
    ``localization_node_bearing_strength`` knob. Combining them the same way
    ``core/spatial_constraints.py`` does (``strength = bearing_strength *
    quality``) keeps this single-node Rust-fed path responsive to the same
    "how much do I trust the bearing" dial as the direct multi-node Python
    solve path (``core/localization_dispatch.py``) — previously this path
    ignored the config knob entirely and always solved as if strength == 1.0.
    """
    if steering_direction is None:
        return None
    direction = np.asarray(steering_direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm <= 1.0e-9:
        return None
    clipped_quality = float(np.clip(quality, 0.0, 1.0))
    strength = max(float(bearing_strength) * clipped_quality, 0.01)
    return BearingPrior(
        direction=direction / norm,
        strength=strength,
        quality=clipped_quality,
    )


def _require_complete_sensor_map(
    *,
    sensor_positions: dict[str, np.ndarray],
    ordered_sensor_ids: list[str],
    pair_tdoas: list[dict],
) -> None:
    missing_positions = [sensor_id for sensor_id in ordered_sensor_ids if sensor_id not in sensor_positions]
    if missing_positions:
        raise ValueError(f"Rust TDOA solve has no position for sensors {missing_positions}")
    sensor_count = len(ordered_sensor_ids)
    for pair in pair_tdoas:
        for channel_key in ("ch_a", "ch_b"):
            channel_index = int(pair[channel_key])
            if not 0 <= channel_index < sensor_count:
                raise ValueError(
                    f"Rust TDOA pair {channel_key}={channel_index} is outside the {sensor_count} ordered solve sensors"
                )


def pair_measurements_from_rust_tdoas(
    *,
    ordered_sensor_ids: list[str],
    pair_tdoas: list[dict],
    reference_time_std_seconds: float,
) -> tuple[list[PairTdoaMeasurement], dict[str, float]]:
    """Weighted pair measurements plus per-sensor summed correlation quality.

    A pair's optional ``timing_uncertainty_seconds`` (the sidecar's clock
    uncertainty for that pair) enters the inverse-variance weight, so a weak
    clock's pairs stay in but count for less and the solve covariance widens. An
    older sidecar omits it: weight is the correlation quality, as before.
    """
    measurements: list[PairTdoaMeasurement] = []
    confidence_by_sensor: dict[str, float] = {sensor_id: 0.0 for sensor_id in ordered_sensor_ids}
    for pair in pair_tdoas:
        try:
            channel_a = int(pair["ch_a"])
            channel_b = int(pair["ch_b"])
            lag_seconds = float(pair["lag_seconds"])
            confidence = float(pair.get("confidence", 0.0))
            timing_uncertainty_seconds = float(pair.get("timing_uncertainty_seconds") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if channel_a == channel_b or not np.isfinite(lag_seconds):
            continue
        sensor_a = ordered_sensor_ids[channel_a]
        sensor_b = ordered_sensor_ids[channel_b]
        quality = normalized_pair_quality(confidence)
        measurements.append(
            PairTdoaMeasurement(
                sensor_a=sensor_a,
                sensor_b=sensor_b,
                tdoa_seconds=lag_seconds,
                correlation_peak=confidence,
                weight=inverse_variance_pair_weight(
                    measurement_quality=max(MINIMUM_PAIR_MEASUREMENT_QUALITY, quality),
                    timing_uncertainty_seconds=timing_uncertainty_seconds,
                    reference_time_std_seconds=reference_time_std_seconds,
                ),
            )
        )
        confidence_by_sensor[sensor_a] += quality
        confidence_by_sensor[sensor_b] += quality
    return measurements, confidence_by_sensor


def solve_localization_from_rust_tdoas(
    *,
    sensor_positions: dict[str, np.ndarray],
    ordered_sensor_ids: list[str],
    pair_tdoas: list[dict],
    steering_direction: tuple[float, float, float] | None,
    sound_speed_mps: float,
    sample_rate_hz: int,
    interpolation_factor: int,
    far_field_default_range_m: float,
    far_field_prior_radial_std_m: float | None = None,
    far_field_max_range_m: float | None = None,
    bearing_strength: float = 1.0,
    bearing_observed_obs_floor: float | None = None,
    node_position_uncertainty: NodePositionUncertainty | None = None,
    curvature_evidence_timing_floor_seconds: float = DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    minimum_near_field_range_apertures: float = DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
    clock_offset_uncertainty: SensorClockOffsetUncertainty | None = None,
    sensor_node_ids: Mapping[str, str] | None = None,
    cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M,
    network_curvature_guard_enabled: bool = False,
    tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS,
    sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION,
) -> LocalizationResult | None:
    """Return a Python Cartesian solve from Rust TDOAs, or None if not solvable.

    None signals the caller to fall back to the sidecar's own estimate (missing
    TDOAs/geometry, degenerate input, or solver failure).

    ``bearing_strength`` should be ``Settings.localization_node_bearing_strength``
    so this single-node path honours the same operator-configured DOA-vs-TDOA
    trust dial as the multi-node dispatch path in ``core/localization_dispatch.py``.

    ``node_position_uncertainty`` (the solve's stated node position accuracies)
    widens the covariance the way the sidecar widens its SRP covariance;
    ``clock_offset_uncertainty`` (each node's stated clock offset) adds the
    shared-clock correlation the pair weights leave out.

    ``sensor_node_ids`` (the solve's sensor -> node membership) decides whether an
    unobservable-range far field is one array's bearing_only fix or a network's
    bearing_projected one; ``None`` means one array.
    """
    sensor_count = len(ordered_sensor_ids)
    _require_complete_sensor_map(
        sensor_positions=sensor_positions,
        ordered_sensor_ids=ordered_sensor_ids,
        pair_tdoas=pair_tdoas,
    )
    if sample_rate_hz <= 0 or sound_speed_mps <= 0.0:
        return None
    if sensor_count < MIN_CARTESIAN_SENSOR_COUNT:
        return None

    measurements, confidence_by_sensor = pair_measurements_from_rust_tdoas(
        ordered_sensor_ids=ordered_sensor_ids,
        pair_tdoas=pair_tdoas,
        reference_time_std_seconds=solver_reference_time_std_seconds(sample_rate_hz, interpolation_factor),
    )

    if len(measurements) < MIN_PAIR_MEASUREMENTS:
        return None

    solve_positions = {sensor_id: sensor_positions[sensor_id] for sensor_id in ordered_sensor_ids}
    reference_sensor = max(ordered_sensor_ids, key=lambda sensor_id: confidence_by_sensor[sensor_id])
    reference_tdoa_s = solve_reference_tdoas(
        measurements=measurements,
        sensor_ids=ordered_sensor_ids,
        reference_sensor=reference_sensor,
    )

    mean_confidence = float(np.mean([m.correlation_peak for m in measurements]))
    bearing_prior = _bearing_prior_from_direction(
        steering_direction,
        quality=mean_confidence,
        bearing_strength=bearing_strength,
    )

    try:
        solve = solve_cartesian_tdoa(
            sensor_positions=solve_positions,
            measurements=measurements,
            sound_speed_mps=sound_speed_mps,
            sample_rate_hz=sample_rate_hz,
            interpolation_factor=max(1, interpolation_factor),
            reference_sensor=reference_sensor,
            reference_tdoa_s=reference_tdoa_s,
            bearing_prior=bearing_prior,
            far_field_initial_range_m=far_field_default_range_m,
            far_field_prior_radial_std_m=far_field_prior_radial_std_m,
            radial_refinement_enabled=True,
            far_field_max_range_m=far_field_max_range_m,
            node_position_uncertainty=node_position_uncertainty,
            clock_offset_uncertainty=clock_offset_uncertainty,
            curvature_evidence_timing_floor_seconds=curvature_evidence_timing_floor_seconds,
            minimum_near_field_range_apertures=minimum_near_field_range_apertures,
            sensor_node_ids=sensor_node_ids,
            cone_radial_std_floor_m=cone_radial_std_floor_m,
            network_curvature_guard_enabled=network_curvature_guard_enabled,
            tdoa_outlier_scale_seconds=tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
            **(
                {"bearing_observed_obs_floor": bearing_observed_obs_floor}
                if bearing_observed_obs_floor is not None
                else {}
            ),
        )
    except (ValueError, np.linalg.LinAlgError):
        return None

    return localization_result_from_cartesian_solve(
        solve=solve,
        reference_sensor=reference_sensor,
        reference_tdoa_s=reference_tdoa_s,
    )


def solve_height_constrained_from_rust_tdoas(
    *,
    sensor_positions: dict[str, np.ndarray],
    ordered_sensor_ids: list[str],
    pair_tdoas: list[dict],
    request: HeightConstrainedSolveRequest,
    sound_speed_mps: float,
    sample_rate_hz: int,
    interpolation_factor: int,
) -> tuple[LocalizationResult | None, HeightConstrainedHorizontalOutcome]:
    """Three point nodes' horizontal outcome on the published height band.

    The result is ``None`` for a ``heard`` outcome. Raises ``ValueError`` when
    the solve is not three connected sensors on three distinct nodes, or the
    sensor map is incomplete.
    """
    _require_complete_sensor_map(
        sensor_positions=sensor_positions,
        ordered_sensor_ids=ordered_sensor_ids,
        pair_tdoas=pair_tdoas,
    )
    if sample_rate_hz <= 0 or sound_speed_mps <= 0.0:
        raise ValueError("height-constrained solve needs a positive sample rate and sound speed")
    return solve_height_constrained_localization(
        ordered_sensor_ids=ordered_sensor_ids,
        sensor_positions=sensor_positions,
        pair_tdoas=pair_tdoas,
        request=request,
        sound_speed_mps=sound_speed_mps,
        reference_time_std_s=solver_reference_time_std_seconds(sample_rate_hz, interpolation_factor),
    )
