"""Shared-clock correlation term of a pair-TDOA fix's covariance.

The Cartesian solve weights each pair by inverse variance, the pair's clock
uncertainty included (``pair_timing_uncertainty.inverse_variance_pair_weight``),
so its covariance ``sigma_ref^2 (J^T W J)^-1`` already holds every pair's clock
variance, but as if each pair's clock error were independent. It is not: one
node's clock offset moves every pair that node is in by the same amount. With
all ``N (N - 1) / 2`` pairs of ``N`` equally uncertain nodes the independent
reading counts the clock information ``N / 2`` times over (std short by
``sqrt(N / 2)``), which is why NTP point networks' 95 % regions covered ~0.64
on E8 against ~0.90 for GPS ones.

This term adds what the independent reading leaves out, the cross-pair
correlation, through the solve's own sensitivity ``G = (J^T W J)^-1 J^T W``:

    G K G^T - G diag(k) G^T

``K`` is the pair clock covariance (``K_rs = sum_k sigma_k^2 a_rk a_sk``,
``a_rk = [clock(a_r) = k] - [clock(b_r) = k]``) and ``k_r`` the clock variance
pair ``r``'s weight already holds: ``K_rr``, but never more than the whole
variance the weight states (``sigma_ref^2 / w_r``), so a caller whose weights
omit the clock gets the full ``G K G^T`` and the total stays positive
semi-definite either way.

Fit scale: the base covariance is ``sigma_eff^2 (J^T W J)^-1`` with
``sigma_eff = max(weighted residual rms, sigma_ref)``, i.e. the whole stated
error model inflated by ``(sigma_eff / sigma_ref)^2`` when the fit is worse
than stated. The term is in that same unit (multiplied by the same factor),
so the clock part it subtracts is exactly the part the base holds and the
correlation it adds is inflated alike.

Line-for-line mirror of Rust ``minimappr-core/src/tdoa_clock_correlation_covariance.rs``;
``tests/fixtures/clock_correlation_covariance_parity_cases.json`` pins the two.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from minimappr.core.node_position_covariance import (
    DISTANCE_EPSILON_M,
    RELATIVE_NORMAL_MATRIX_RIDGE,
    WeightedTdoaRow,
)


@dataclass(frozen=True, slots=True)
class SensorClockOffsetUncertainty:
    """Sensor -> clock (its node), and each clock's 1-sigma offset (s).

    A sensor or clock missing from the maps states no offset.
    """

    sensor_clock_ids: Mapping[str, str]
    clock_offset_std_s: Mapping[str, float]

    @classmethod
    def from_sensor_clock_offset_std(
        cls,
        sensor_node_ids: Mapping[str, str],
        sensor_clock_offset_std_s: Mapping[str, float | None],
    ) -> "SensorClockOffsetUncertainty | None":
        """Per-sensor offsets (each its node's clock) folded to one per node.

        ``None`` when no sensor states one. The largest among a node's sensors
        is kept so a mixed snapshot never understates it.
        """
        clock_offset_std_s: dict[str, float] = {}
        for sensor_id, offset_std_s in sensor_clock_offset_std_s.items():
            node_id = sensor_node_ids.get(sensor_id)
            if node_id is None or offset_std_s is None or not offset_std_s > 0.0:
                continue
            clock_offset_std_s[node_id] = max(clock_offset_std_s.get(node_id, 0.0), float(offset_std_s))
        if not clock_offset_std_s:
            return None
        return cls(sensor_clock_ids=dict(sensor_node_ids), clock_offset_std_s=clock_offset_std_s)

    @classmethod
    def for_solve_sensors(
        cls,
        sensor_ids: Iterable[str],
        sensor_node_ids: Mapping[str, str] | None,
        sensor_timing_uncertainty_seconds: Mapping[str, float] | None,
    ) -> "SensorClockOffsetUncertainty | None":
        """The clocks of one solve; ``None`` unless its sensors span two known nodes.

        One node's clock cancels in every pair, but adding it as a common offset
        would still change the mirror term's rounding, so a single array states none.
        """
        if sensor_node_ids is None or sensor_timing_uncertainty_seconds is None:
            return None
        solve_node_ids = {sensor_id: sensor_node_ids[sensor_id] for sensor_id in sensor_ids if sensor_id in sensor_node_ids}
        if len(set(solve_node_ids.values())) < 2:
            return None
        return cls.from_sensor_clock_offset_std(
            sensor_node_ids=solve_node_ids,
            sensor_clock_offset_std_s={sensor_id: sensor_timing_uncertainty_seconds.get(sensor_id) for sensor_id in solve_node_ids},
        )


def clock_correlation_covariance_m2(
    *,
    position_m: Sequence[float],
    sensor_positions_m: Sequence[Sequence[float]],
    tdoa_rows: Sequence[WeightedTdoaRow],
    additional_normal_matrix: np.ndarray | None,
    sound_speed_mps: float,
    reference_time_std_s: float,
    measurement_time_std_s: float,
    clock_index_by_sensor: Sequence[int],
    clock_offset_std_s: Sequence[float],
) -> np.ndarray | None:
    """Covariance (m^2) the shared clocks add beyond independent pairs, or ``None``.

    ``None`` when no row spans two clocks with a stated offset, or the geometry
    cannot be inverted. ``reference_time_std_s`` is the solver's timing unit
    the weights are relative to (one interpolated sample);
    ``measurement_time_std_s`` the fit-scaled std the base covariance uses
    (``effective_time_std_s``).
    ``additional_normal_matrix`` is ``J^T J`` of the solve's non-TDOA rows.
    """
    if not sound_speed_mps > 0.0 or not reference_time_std_s > 0.0 or not measurement_time_std_s > 0.0:
        return None
    clock_count = len(clock_offset_std_s)
    stds = np.asarray(clock_offset_std_s, dtype=np.float64)
    sensor_a = np.asarray([row.sensor_a for row in tdoa_rows], dtype=np.int64)
    sensor_b = np.asarray([row.sensor_b for row in tdoa_rows], dtype=np.int64)
    weights = np.maximum(np.asarray([row.weight for row in tdoa_rows], dtype=np.float64), 0.0)
    # shift[r, k] = [clock(a_r) = k] - [clock(b_r) = k]: clock k's offset moves row r by shift * d_k.
    shift = np.zeros((len(tdoa_rows), clock_count), dtype=np.float64)
    for row_index, (index_a, index_b) in enumerate(zip(sensor_a, sensor_b)):
        clock_a = clock_index_by_sensor[index_a]
        clock_b = clock_index_by_sensor[index_b]
        if clock_a == clock_b:
            continue
        if 0 <= clock_a < clock_count:
            shift[row_index, clock_a] += 1.0
        if 0 <= clock_b < clock_count:
            shift[row_index, clock_b] -= 1.0
    pair_clock_variance_s2 = (shift * shift) @ (stds * stds)
    if not np.any(pair_clock_variance_s2 > 0.0):
        return None

    position = np.asarray(position_m, dtype=np.float64)
    sensors = np.asarray(sensor_positions_m, dtype=np.float64)
    offsets_m = position[None, :] - sensors
    unit_toward_source = offsets_m / (np.linalg.norm(offsets_m, axis=1, keepdims=True) + DISTANCE_EPSILON_M)
    row_scale = np.sqrt(weights) / sound_speed_mps
    jacobian = (unit_toward_source[sensor_a] - unit_toward_source[sensor_b]) * row_scale[:, None]
    normal_matrix = jacobian.T @ jacobian
    if additional_normal_matrix is not None:
        normal_matrix = normal_matrix + np.asarray(additional_normal_matrix, dtype=np.float64)
    trace = float(np.trace(normal_matrix))
    if not (np.isfinite(trace) and trace > 0.0):
        return None
    normal_matrix = normal_matrix + np.eye(3) * (trace * RELATIVE_NORMAL_MATRIX_RIDGE)
    try:
        normal_inverse = np.linalg.inv(normal_matrix)
    except np.linalg.LinAlgError:
        return None

    # Row r's position sensitivity per second of weighted residual: h_r = N^-1 J_r.
    row_sensitivity = jacobian @ normal_inverse.T
    weighted_shift = shift * np.sqrt(weights)[:, None]
    clock_sensitivity = row_sensitivity.T @ weighted_shift
    full_term = (clock_sensitivity * (stds * stds)[None, :]) @ clock_sensitivity.T
    # Weighted variance the independent reading already counts for row r.
    counted_variance = weights * np.minimum(pair_clock_variance_s2, reference_time_std_s**2 / np.maximum(weights, np.finfo(float).tiny))
    counted_term = (row_sensitivity * counted_variance[:, None]).T @ row_sensitivity
    fit_scale = (measurement_time_std_s / reference_time_std_s) ** 2
    covariance_m2 = fit_scale * (full_term - counted_term)
    covariance_m2 = 0.5 * (covariance_m2 + covariance_m2.T)
    return covariance_m2 if np.all(np.isfinite(covariance_m2)) else None


def pair_measurement_clock_correlation_covariance_m2(
    *,
    position_m: np.ndarray,
    sensor_positions: Mapping[str, np.ndarray],
    measurements: Sequence,
    additional_normal_matrix: np.ndarray | None,
    sound_speed_mps: float,
    reference_time_std_s: float,
    measurement_time_std_s: float,
    uncertainty: SensorClockOffsetUncertainty,
) -> np.ndarray | None:
    """The term for a solve over ``PairTdoaMeasurement`` rows (``core/cartesian_tdoa.py``)."""
    sensor_ids = sorted(sensor_positions)
    sensor_index = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}
    clock_ids = sorted(uncertainty.clock_offset_std_s)
    clock_index = {clock_id: index for index, clock_id in enumerate(clock_ids)}
    # A sensor on a clock with no stated offset gets its own index past the
    # stated clocks (one per sensor, so two such sensors never read as sharing a clock).
    clock_index_by_sensor = [
        clock_index.get(uncertainty.sensor_clock_ids.get(sensor_id, ""), len(clock_ids) + index)
        for index, sensor_id in enumerate(sensor_ids)
    ]
    return clock_correlation_covariance_m2(
        position_m=position_m,
        sensor_positions_m=[sensor_positions[sensor_id] for sensor_id in sensor_ids],
        tdoa_rows=[
            WeightedTdoaRow(
                sensor_a=sensor_index[measurement.sensor_a],
                sensor_b=sensor_index[measurement.sensor_b],
                weight=float(measurement.weight),
            )
            for measurement in measurements
        ],
        additional_normal_matrix=additional_normal_matrix,
        sound_speed_mps=sound_speed_mps,
        reference_time_std_s=reference_time_std_s,
        measurement_time_std_s=measurement_time_std_s,
        clock_index_by_sensor=clock_index_by_sensor,
        clock_offset_std_s=[float(uncertainty.clock_offset_std_s[clock_id]) for clock_id in clock_ids],
    )
