"""Covariance terms a Cartesian pair-TDOA solve adds after its observability.

Added last, as the node-position term is (``cartesian_tdoa.py``): they widen
the stated error but carry no range evidence, so they must not move the
eigenvalue-ratio observability, the range mode or the confidence.

- Shared clocks (``clock_correlation_covariance.py``): the cross-pair
  correlation of one node's clock offset, which independent pair weights miss.
- Plane mirror (``plane_mirror_covariance.py``): the second solution a flat
  layout cannot rule out, weighed by the arrivals' stated noise.

Mirror of Rust ``tdoa_solver/cartesian_supplementary_covariance.rs``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from minimappr.core.clock_correlation_covariance import (
    SensorClockOffsetUncertainty,
    pair_measurement_clock_correlation_covariance_m2,
)
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.plane_mirror_covariance import solve_plane_mirror_covariance_m2


def cartesian_supplementary_covariance_m2(
    *,
    position_m: np.ndarray,
    sensor_positions: Mapping[str, np.ndarray],
    measurements: Sequence,
    constraint_jacobian: np.ndarray,
    reference_sensor: str,
    reference_tdoa_s: Mapping[str, float],
    sound_speed_mps: float,
    sample_time_std_s: float,
    effective_time_std_s: float,
    node_position_uncertainty: NodePositionUncertainty | None,
    clock_offset_uncertainty: SensorClockOffsetUncertainty | None,
    plane_mirror_enabled: bool,
    clock_correlation_enabled: bool = True,
) -> np.ndarray | None:
    """Sum of the enabled terms (m^2), or ``None`` when none applies.

    The clock term subtracts the pair clock variance the base covariance holds, so
    alone it is indefinite: disable it where the base is not the pairs' own covariance.
    """
    if not measurements:
        return None
    total_m2: np.ndarray | None = None
    if clock_offset_uncertainty is not None and clock_correlation_enabled:
        clock_term_m2 = pair_measurement_clock_correlation_covariance_m2(
            position_m=position_m,
            sensor_positions=sensor_positions,
            measurements=measurements,
            additional_normal_matrix=constraint_jacobian.T @ constraint_jacobian if len(constraint_jacobian) else None,
            sound_speed_mps=sound_speed_mps,
            reference_time_std_s=sample_time_std_s,
            measurement_time_std_s=effective_time_std_s,
            uncertainty=clock_offset_uncertainty,
        )
        if clock_term_m2 is not None:
            total_m2 = clock_term_m2
    if plane_mirror_enabled:
        mirror_term_m2 = solve_plane_mirror_covariance_m2(
            position_m=position_m,
            sensor_positions=sensor_positions,
            measurements=measurements,
            reference_sensor=reference_sensor,
            reference_tdoa_s=reference_tdoa_s,
            sound_speed_mps=sound_speed_mps,
            measurement_time_std_s=effective_time_std_s,
            clock_offset_uncertainty=clock_offset_uncertainty,
            node_position_uncertainty=node_position_uncertainty,
        )
        if mirror_term_m2 is not None:
            total_m2 = mirror_term_m2 if total_m2 is None else total_m2 + mirror_term_m2
    return total_m2
