"""Mirror-ambiguity term of a TDOA fix's covariance (honest height on flat layouts).

Sensors on a plane hear a source and its reflection through that plane at
exactly the same TDOAs, so the data leave two candidate positions. A coplanar
point network (nodes at 1-2 m, birds at 2-15 m) is that case: most of E8's
vertical misses were fixes on the mirror below the nodes, while the
linearised covariance, built in the chosen basin alone, stated a vertical std
of ~1 m. No local term can see the other basin.

The term weighs the published point ``p`` against its mirror ``m`` (through
the sensors' best-fit plane) by their likelihood ratio on the per-sensor
arrival times the solve used (reference TDOAs). The emission time is a flat
nuisance; each node's clock offset and its position accuracy over ``c`` are
Gaussian nuisances shared by that node's arrivals (a rigid node shift moves
all its sensors' arrivals alike, exactly so in the far field), on top of the
solve's independent timing std. Surveyed heights barely tell the two apart, a
clock of milliseconds or loose positions not at all. It adds the two-point
mixture's spread about ``p``: ``w (m - p)(m - p)^T``, ``w`` the mirror's
posterior weight (0.5 when the data cannot tell them apart, more when they
prefer the mirror). A volumetric layout sees the mirror's misfit, ``w`` falls
to ~0 and nothing is added, so no planarity threshold is used. ``(m - p)``
lies along the plane normal: for a level layout it is height, for a tilted
one it tilts with the plane.

Layout shape is judged in metres against the length the timing itself
resolves, ``c`` times the independent timing std: no arrival can tell an
axis whose RMS spread is no wider from zero. All three axes that narrow
(coincident or duplicate sensors): no geometry, ``None``. Only the widest
axis wider: a line, whose ambiguity is not one twin but the whole ring of
points at ``p``'s distance from the line, all hearing the same TDOAs, so no
weight can be taken. The term is then the ring's second moment about ``p``,
uniform over the ring: ``rho^2 (3/2 r r^T + 1/2 t t^T)``, ``rho`` the
distance to the line, ``r`` the direction from the line to ``p``, ``t`` the
ring's tangent. A layout just wider than that across the line is a plane
with an ill-determined normal; its reflection is still a ring point, weighed
by how well the width is resolved.

Only TDOAs are evidence: a bearing prior here comes from the same pairs (the
sidecar's SRP steering), so it carries no independent sight of the mirror.

Line-for-line mirror of Rust ``minimappr-core/src/tdoa_plane_mirror_covariance.rs``;
``tests/fixtures/supplementary_covariance_parity_cases.json`` pins the two.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
    from minimappr.core.node_position_covariance import NodePositionUncertainty

# Caps the log-likelihood ratio so exp() cannot overflow (the weight is 0 long before).
MAXIMUM_LOG_LIKELIHOOD_RATIO = 700.0
# Ring point at angle a from p: rho ((cos a - 1) r + sin a t), a uniform:
# E[(cos a - 1)^2] = 3/2, E[sin^2 a] = 1/2, the cross term 0.
RING_RADIAL_SECOND_MOMENT = 1.5
RING_TANGENTIAL_SECOND_MOMENT = 0.5


@dataclass(frozen=True, slots=True)
class CommonArrivalOffset:
    """One error shared by a group of arrivals (a node's clock, or its position over ``c``)."""

    sensor_indices: tuple[int, ...]
    std_s: float


def common_arrival_offsets(
    sensor_ids: Sequence[str],
    group_by_sensor: Mapping[str, str],
    std_by_group: Mapping[str, float],
    std_scale: float = 1.0,
) -> list[CommonArrivalOffset]:
    """One offset per stated group among ``sensor_ids`` (sorted by group id), std times ``std_scale``."""
    members: dict[str, list[int]] = {}
    for index, sensor_id in enumerate(sensor_ids):
        group_id = group_by_sensor.get(sensor_id)
        if group_id is not None and std_by_group.get(group_id, 0.0) > 0.0:
            members.setdefault(group_id, []).append(index)
    return [
        CommonArrivalOffset(sensor_indices=tuple(members[group_id]), std_s=float(std_by_group[group_id]) * std_scale)
        for group_id in sorted(members)
    ]


@dataclass(frozen=True, slots=True)
class LayoutAxes:
    """The sensors' principal axes (columns), narrowest first, and the RMS spread (m) along each."""

    centroid_m: np.ndarray
    rms_spread_m: np.ndarray
    axes: np.ndarray


def layout_axes(sensor_positions_m: np.ndarray) -> LayoutAxes:
    centroid_m = np.mean(sensor_positions_m, axis=0)
    centered_m = sensor_positions_m - centroid_m
    eigenvalues, eigenvectors = np.linalg.eigh(centered_m.T @ centered_m)
    rms_spread_m = np.sqrt(np.maximum(eigenvalues, 0.0) / len(sensor_positions_m))
    return LayoutAxes(centroid_m=centroid_m, rms_spread_m=rms_spread_m, axes=eigenvectors)


def collinear_ring_covariance_m2(position_m: np.ndarray, layout: LayoutAxes) -> np.ndarray:
    """Second moment about ``p`` of the ring of points sharing ``p``'s TDOAs about a line layout."""
    line_direction = layout.axes[:, 2]
    offset_m = position_m - layout.centroid_m
    radial_m = offset_m - float(offset_m @ line_direction) * line_direction
    ring_radius_m = float(np.linalg.norm(radial_m))
    if ring_radius_m == 0.0:
        return np.zeros((3, 3))
    radial = radial_m / ring_radius_m
    tangent = np.cross(line_direction, radial)
    return ring_radius_m**2 * (
        RING_RADIAL_SECOND_MOMENT * np.outer(radial, radial) + RING_TANGENTIAL_SECOND_MOMENT * np.outer(tangent, tangent)
    )


def arrival_misfit(
    position_m: np.ndarray,
    sensor_positions_m: np.ndarray,
    relative_arrival_s: np.ndarray,
    measurement_time_std_s: float,
    common_offsets: Sequence[CommonArrivalOffset],
    sound_speed_mps: float,
) -> float | None:
    """``r^T S^-1 r`` minimised over the emission time, ``S = sigma^2 I + sum_g sigma_g^2 1_g 1_g^T``.

    Solved as least squares over the emission time (flat) and one offset per
    group (prior ``sigma_g``), all in units of ``sigma``: ``r^T r - b^T M^-1 b``,
    ``B = [1 | A]``, ``b = B^T r``, ``M = B^T B + diag(0, sigma^2 / sigma_g^2)``.
    """
    residual_s = relative_arrival_s - np.linalg.norm(position_m[None, :] - sensor_positions_m, axis=1) / sound_speed_mps
    design = np.zeros((len(residual_s), 1 + len(common_offsets)))
    design[:, 0] = 1.0
    prior = np.zeros(1 + len(common_offsets))
    for column, offset in enumerate(common_offsets, start=1):
        design[list(offset.sensor_indices), column] = 1.0
        prior[column] = (measurement_time_std_s / offset.std_s) ** 2
    normal_matrix = design.T @ design + np.diag(prior)
    projection = design.T @ residual_s
    try:
        explained = float(projection @ np.linalg.solve(normal_matrix, projection))
    except np.linalg.LinAlgError:
        return None
    return (float(residual_s @ residual_s) - explained) / measurement_time_std_s**2


def plane_mirror_covariance_m2(
    *,
    position_m: Sequence[float],
    sensor_positions_m: Sequence[Sequence[float]],
    relative_arrival_s: Sequence[float],
    measurement_time_std_s: float,
    common_offsets: Sequence[CommonArrivalOffset],
    sound_speed_mps: float,
) -> np.ndarray | None:
    """The term (m^2), or ``None`` when fewer than two sensors, coincident
    sensors (see the module note) or a non-positive std.
    ``relative_arrival_s[i]`` is sensor ``i``'s arrival relative to any common
    time (a reference TDOA, 0 for the reference)."""
    sensors = np.asarray(sensor_positions_m, dtype=np.float64)
    arrivals = np.asarray(relative_arrival_s, dtype=np.float64)
    if (
        len(sensors) < 2
        or not sound_speed_mps > 0.0
        or not measurement_time_std_s > 0.0
        or not all(offset.std_s > 0.0 for offset in common_offsets)
    ):
        return None
    position = np.asarray(position_m, dtype=np.float64)
    layout = layout_axes(sensors)
    resolvable_spread_m = sound_speed_mps * measurement_time_std_s
    if layout.rms_spread_m[2] <= resolvable_spread_m:
        return None
    if layout.rms_spread_m[1] <= resolvable_spread_m:
        return collinear_ring_covariance_m2(position, layout)
    normal = layout.axes[:, 0]
    mirror = position - 2.0 * float((position - layout.centroid_m) @ normal) * normal
    mirror_misfit = arrival_misfit(mirror, sensors, arrivals, measurement_time_std_s, common_offsets, sound_speed_mps)
    position_misfit = arrival_misfit(position, sensors, arrivals, measurement_time_std_s, common_offsets, sound_speed_mps)
    if mirror_misfit is None or position_misfit is None:
        return None
    misfit_difference = mirror_misfit - position_misfit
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
    clock_offset_uncertainty: "SensorClockOffsetUncertainty | None",
    node_position_uncertainty: "NodePositionUncertainty | None",
) -> np.ndarray | None:
    """The term for a pair-TDOA solve (``core/cartesian_tdoa.py``) over the
    sensors its pairs use: each node's clock and position (over ``c``) are
    offsets shared by its sensors' arrivals."""
    used_sensor_ids = sorted({measurement.sensor_a for measurement in measurements} | {measurement.sensor_b for measurement in measurements})
    if any(sensor_id != reference_sensor and sensor_id not in reference_tdoa_s for sensor_id in used_sensor_ids):
        return None
    common_offsets: list[CommonArrivalOffset] = []
    if clock_offset_uncertainty is not None:
        common_offsets += common_arrival_offsets(
            used_sensor_ids, clock_offset_uncertainty.sensor_clock_ids, clock_offset_uncertainty.clock_offset_std_s
        )
    if node_position_uncertainty is not None:
        common_offsets += common_arrival_offsets(
            used_sensor_ids,
            node_position_uncertainty.sensor_node_ids,
            node_position_uncertainty.node_position_std_m,
            std_scale=1.0 / sound_speed_mps,
        )
    return plane_mirror_covariance_m2(
        position_m=position_m,
        sensor_positions_m=[sensor_positions[sensor_id] for sensor_id in used_sensor_ids],
        relative_arrival_s=[0.0 if sensor_id == reference_sensor else float(reference_tdoa_s[sensor_id]) for sensor_id in used_sensor_ids],
        measurement_time_std_s=measurement_time_std_s,
        common_offsets=common_offsets,
        sound_speed_mps=sound_speed_mps,
    )
