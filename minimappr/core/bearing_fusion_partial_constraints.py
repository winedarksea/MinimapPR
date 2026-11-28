"""Turn a multi-node bearing-fusion outcome into partial track constraints.

Bearing-only evidence used to be dropped whenever it did not become a full fix:
a lone cone with no corroborator, a pair rejected as near-parallel (km-range
source seen from close nodes), or a fused pair whose range is barely observed.
Each still pins the source laterally, which is exactly what
``track_partial_binding`` needs to keep an existing track alive and nudge it.

- fused with observable range -> ``[]`` (a full fix; the tracker takes it as such);
- fused with poor range -> one ``PositionFixConstraint`` (fused point + covariance);
- not fused -> one ``BearingConstraint`` from the reference cone, its angular sigma
  taken from the cone's own lateral std (not a fixed guess), floored.

Corroborators' cones are not turned into bearings on a rejection: the rejection
itself says they may be a different source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from minimappr.core.localization_uncertainty import range_observability_from_covariance
from minimappr.core.multi_node_bearing_fusion import BearingFusionResult, BearingObservation
from minimappr.core.track_partial_binding import BearingConstraint, PartialConstraint
from minimappr.core.track_position_fix_constraint import PositionFixConstraint

_MINIMUM_DIRECTION_NORM = 1e-9


@dataclass(frozen=True, slots=True)
class BearingFusionPartialConstraintConfig:
    # Below this range observability (lateral std / radial std) a fused fix is a
    # partial constraint, matching the "marginal range" bar the fusion stage uses.
    poor_range_observability_threshold: float = 0.10
    minimum_bearing_sigma_deg: float = 2.0
    maximum_bearing_sigma_deg: float = 30.0


def bearing_constraint_from_observation(
    observation: BearingObservation, config: BearingFusionPartialConstraintConfig
) -> BearingConstraint | None:
    direction = np.asarray(observation.direction, dtype=np.float64)
    direction_norm = float(np.linalg.norm(direction))
    range_prior_m = float(observation.range_prior_m)
    if direction_norm < _MINIMUM_DIRECTION_NORM or not (math.isfinite(range_prior_m) and range_prior_m > 0.0):
        return None
    angular_sigma_deg = math.degrees(math.atan2(float(observation.lateral_std_m), range_prior_m))
    sigma_deg = min(max(angular_sigma_deg, config.minimum_bearing_sigma_deg), config.maximum_bearing_sigma_deg)
    return BearingConstraint(
        origin_m=np.asarray(observation.origin_m, dtype=np.float64),
        unit_direction=direction / direction_norm,
        sigma_rad=math.radians(sigma_deg),
    )


def partial_constraints_from_bearing_fusion(
    *,
    reference_observation: BearingObservation,
    contributing_observations: list[BearingObservation],
    fusion_outcome: BearingFusionResult | str,
    config: BearingFusionPartialConstraintConfig,
) -> list[PartialConstraint]:
    """Partial constraints for a detection whose bearing fusion did not yield a full fix."""

    if isinstance(fusion_outcome, BearingFusionResult):
        contributors = [obs for obs in contributing_observations if obs.node_id in fusion_outcome.contributor_node_ids]
        if not contributors:
            contributors = [reference_observation]
        receiver_centroid_m = np.mean(
            np.vstack([np.asarray(obs.origin_m, dtype=np.float64) for obs in contributors]), axis=0
        )
        observability = range_observability_from_covariance(
            fusion_outcome.covariance_m2, fusion_outcome.position_m - receiver_centroid_m
        )
        if observability is not None and observability >= config.poor_range_observability_threshold:
            return []
        return [
            PositionFixConstraint(
                position_m=np.asarray(fusion_outcome.position_m, dtype=np.float64),
                covariance_m2=np.asarray(fusion_outcome.covariance_m2, dtype=np.float64),
                receiver_centroid_m=receiver_centroid_m,
            )
        ]
    bearing = bearing_constraint_from_observation(reference_observation, config)
    return [] if bearing is None else [bearing]
