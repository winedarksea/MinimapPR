"""Node-position term of a fixed-height (2D) TDOA fix's covariance.

The planar counterpart of ``core/node_position_covariance.py`` (same model:
a node's stated position error is a rigid translation ``d ~ N(0, sigma^2 I)``
of all its sensors, shifting each arrival by ``-u_s . d / c``). The planar
solve fixes the height, so only the two horizontal columns of the Jacobian are
solved for, while ``d`` keeps all three axes: a node's vertical error still
moves its arrivals and so the horizontal fix. Python only: the sidecar has no
fixed-height solver.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from minimappr.core.node_position_covariance import (
    DISTANCE_EPSILON_M,
    RELATIVE_NORMAL_MATRIX_RIDGE,
    NodePositionUncertainty,
)


def planar_node_position_covariance_m2(
    *,
    position_m: np.ndarray,
    sensor_positions: Mapping[str, np.ndarray],
    reference_sensor: str,
    measured_sensor_ids: Sequence[str],
    pair_sqrt_weights: Mapping[str, float],
    sound_speed_mps: float,
    uncertainty: NodePositionUncertainty,
) -> np.ndarray | None:
    """3x3 covariance (horizontal block filled, height row zero), or ``None``.

    Rows are ``arrival(s) - arrival(reference)`` scaled by the pair's
    sqrt-weight, exactly the rows the planar solve minimises. ``None`` when no
    measured row touches a node with a stated error or the horizontal geometry
    cannot be inverted.
    """
    if not sound_speed_mps > 0.0 or not measured_sensor_ids:
        return None

    def node_std_m(sensor_id: str) -> float:
        node_id = uncertainty.sensor_node_ids.get(sensor_id)
        return float(uncertainty.node_position_std_m.get(node_id, 0.0)) if node_id is not None else 0.0

    involved_node_ids = {
        uncertainty.sensor_node_ids.get(sensor_id)
        for sensor_id in (*measured_sensor_ids, reference_sensor)
        if node_std_m(sensor_id) > 0.0
    }
    if not involved_node_ids:
        return None

    position = np.asarray(position_m, dtype=np.float64)

    def unit_toward_source(sensor_id: str) -> np.ndarray:
        offset = position - np.asarray(sensor_positions[sensor_id], dtype=np.float64)
        return offset / (float(np.linalg.norm(offset)) + DISTANCE_EPSILON_M)

    reference_unit = unit_toward_source(reference_sensor)
    measured_units = np.vstack([unit_toward_source(sensor_id) for sensor_id in measured_sensor_ids])
    row_scale = np.asarray([float(pair_sqrt_weights.get(sensor_id, 1.0)) for sensor_id in measured_sensor_ids]) / (
        sound_speed_mps
    )
    jacobian = ((measured_units - reference_unit[None, :]) * row_scale[:, None])[:, :2]
    normal_matrix = jacobian.T @ jacobian
    trace = float(np.trace(normal_matrix))
    if not (np.isfinite(trace) and trace > 0.0):
        return None
    normal_matrix = normal_matrix + np.eye(2) * (trace * RELATIVE_NORMAL_MATRIX_RIDGE)
    try:
        normal_inverse = np.linalg.inv(normal_matrix)
    except np.linalg.LinAlgError:
        return None

    reference_node_id = uncertainty.sensor_node_ids.get(reference_sensor)
    horizontal_covariance_m2 = np.zeros((2, 2), dtype=np.float64)
    for node_id in involved_node_ids:
        position_std_m = float(uncertainty.node_position_std_m[node_id])
        measured_on_node = np.asarray(
            [float(uncertainty.sensor_node_ids.get(sensor_id) == node_id) for sensor_id in measured_sensor_ids]
        )
        reference_on_node = float(reference_node_id == node_id)
        # Row r shifts by row_scale_r (-[node(s_r)=k] u_s + [node(ref)=k] u_ref) . d;
        # column j of `shifts` is the shift per metre of d along axis j.
        shifts = (reference_on_node * reference_unit[None, :] - measured_on_node[:, None] * measured_units) * row_scale[
            :, None
        ]
        sensitivity = normal_inverse @ (jacobian.T @ shifts)
        horizontal_covariance_m2 += position_std_m**2 * (sensitivity @ sensitivity.T)
    if not np.all(np.isfinite(horizontal_covariance_m2)):
        return None
    covariance_m2 = np.zeros((3, 3), dtype=np.float64)
    covariance_m2[:2, :2] = horizontal_covariance_m2
    return covariance_m2
