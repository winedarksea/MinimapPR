"""Mirror-ambiguity term of a TDOA fix's covariance (honest height on flat layouts).

Sensors on a plane hear a source and its reflection through that plane at
exactly the same TDOAs, so the data leave two candidate positions. A coplanar
point network (nodes at 1-2 m, birds at 2-15 m) is that case: most of E8's
vertical misses were fixes on the mirror below the nodes, while the
linearised covariance, built in the chosen basin alone, stated a vertical std
of ~1 m. No local term can see the other basin.

The term weighs the published point ``p`` against its mirror ``m`` (through
the sensors' best-fit plane) by their likelihood ratio on the per-sensor
arrival times the solve used (reference TDOAs, one shared emission time
profiled out), with each arrival's stated noise: the solve's timing std, the
node's clock offset and its position accuracy. Small relief under surveyed
heights, a clock of milliseconds or loose positions leave the two alike. It
adds the two-point mixture's spread about ``p``: ``w (m - p)(m - p)^T``, ``w``
the mirror's posterior weight (0.5 when the data cannot tell them apart, more
when they prefer the mirror). A volumetric layout sees the mirror's misfit,
``w`` falls to ~0 and nothing is added, so no layout-shape threshold is used.
``(m - p)`` lies along the plane normal: for a level layout it is height.

Only TDOAs are evidence: a bearing prior here comes from the same pairs (the
sidecar's SRP steering), so it carries no independent sight of the mirror.
For a collinear layout (no unique plane) the mirror is the half turn about the
sensors' line.

Line-for-line mirror of Rust ``minimappr-core/src/tdoa_plane_mirror_covariance.rs``;
``tests/fixtures/plane_mirror_covariance_parity_cases.json`` pins the two.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

# Second-smallest over largest scatter eigenvalue at or below which the layout
# is a line (no unique plane): roundoff of an exactly collinear layout.
COLLINEAR_SCATTER_EIGENVALUE_RATIO = 1.0e-12
# Caps the log-likelihood ratio so exp() cannot overflow (the weight is 0 long before).
MAXIMUM_LOG_LIKELIHOOD_RATIO = 700.0


def mirror_position_m(position_m: np.ndarray, sensor_positions_m: np.ndarray) -> np.ndarray | None:
    """Reflection of ``position_m`` through the sensors' best-fit plane (or line)."""
    if len(sensor_positions_m) < 2:
        return None
    centroid_m = np.mean(sensor_positions_m, axis=0)
    centered_m = sensor_positions_m - centroid_m
    eigenvalues, eigenvectors = np.linalg.eigh(centered_m.T @ centered_m)
    if not eigenvalues[2] > 0.0:
        return None
    offset_m = position_m - centroid_m
    if eigenvalues[1] <= COLLINEAR_SCATTER_EIGENVALUE_RATIO * eigenvalues[2]:
        line_direction = eigenvectors[:, 2]
        return centroid_m + 2.0 * float(offset_m @ line_direction) * line_direction - offset_m
    normal = eigenvectors[:, 0]
    return position_m - 2.0 * float(offset_m @ normal) * normal


def arrival_misfit(
    position_m: np.ndarray,
    sensor_positions_m: np.ndarray,
    relative_arrival_s: np.ndarray,
    arrival_variance_s2: np.ndarray,
    sound_speed_mps: float,
) -> float:
    """``min_t0 sum_i (y_i - |x - s_i| / c - t0)^2 / var_i``: the emission time is a nuisance."""
    residual_s = relative_arrival_s - np.linalg.norm(position_m[None, :] - sensor_positions_m, axis=1) / sound_speed_mps
    inverse_variance = 1.0 / arrival_variance_s2
    emission_offset_s = float(np.sum(residual_s * inverse_variance) / np.sum(inverse_variance))
    return float(np.sum((residual_s - emission_offset_s) ** 2 * inverse_variance))


def plane_mirror_covariance_m2(
    *,
    position_m: Sequence[float],
    sensor_positions_m: Sequence[Sequence[float]],
    relative_arrival_s: Sequence[float],
    arrival_std_s: Sequence[float],
    sound_speed_mps: float,
) -> np.ndarray | None:
    """The mirror term (m^2), or ``None`` when fewer than two sensors, no
    plane, or a non-positive std. ``relative_arrival_s[i]`` is sensor ``i``'s
    arrival relative to any common time (a reference TDOA, 0 for the
    reference); ``arrival_std_s[i]`` its 1-sigma noise."""
    sensors = np.asarray(sensor_positions_m, dtype=np.float64)
    arrivals = np.asarray(relative_arrival_s, dtype=np.float64)
    stds = np.asarray(arrival_std_s, dtype=np.float64)
    if len(sensors) < 2 or not sound_speed_mps > 0.0 or not np.all(stds > 0.0):
        return None
    position = np.asarray(position_m, dtype=np.float64)
    mirror = mirror_position_m(position, sensors)
    if mirror is None:
        return None
    variances = stds * stds
    misfit_difference = arrival_misfit(mirror, sensors, arrivals, variances, sound_speed_mps) - arrival_misfit(
        position, sensors, arrivals, variances, sound_speed_mps
    )
    log_likelihood_ratio = min(0.5 * misfit_difference, MAXIMUM_LOG_LIKELIHOOD_RATIO)
    mirror_weight = 1.0 / (1.0 + float(np.exp(log_likelihood_ratio)))
    separation_m = mirror - position
    covariance_m2 = mirror_weight * np.outer(separation_m, separation_m)
    return covariance_m2 if np.all(np.isfinite(covariance_m2)) else None


def solve_plane_mirror_covariance_m2(
    *,
    position_m: np.ndarray,
    sensor_positions: Mapping[str, np.ndarray],
    measurements: Sequence,
    reference_sensor: str,
    reference_tdoa_s: Mapping[str, float],
    sound_speed_mps: float,
    measurement_time_std_s: float,
    sensor_clock_offset_std_s: Mapping[str, float],
    sensor_position_std_m: Mapping[str, float],
) -> np.ndarray | None:
    """The term for a pair-TDOA solve (``core/cartesian_tdoa.py``) over the
    sensors its pairs use. A sensor's arrival std is its measurement std, its
    clock offset and its position accuracy over ``c`` in quadrature."""
    used_sensor_ids = sorted({measurement.sensor_a for measurement in measurements} | {measurement.sensor_b for measurement in measurements})
    if any(sensor_id != reference_sensor and sensor_id not in reference_tdoa_s for sensor_id in used_sensor_ids):
        return None
    arrival_std_s = [
        float(
            np.sqrt(
                measurement_time_std_s**2
                + sensor_clock_offset_std_s.get(sensor_id, 0.0) ** 2
                + (sensor_position_std_m.get(sensor_id, 0.0) / sound_speed_mps) ** 2
            )
        )
        for sensor_id in used_sensor_ids
    ]
    return plane_mirror_covariance_m2(
        position_m=position_m,
        sensor_positions_m=[sensor_positions[sensor_id] for sensor_id in used_sensor_ids],
        relative_arrival_s=[0.0 if sensor_id == reference_sensor else float(reference_tdoa_s[sensor_id]) for sensor_id in used_sensor_ids],
        arrival_std_s=arrival_std_s,
        sound_speed_mps=sound_speed_mps,
    )
