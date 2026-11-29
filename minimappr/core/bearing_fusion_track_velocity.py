"""The source velocity bearing fusion aligns emission times with (plan 2F).

``fuse_bearings_emission_aligned`` moves each corroborating cone to the
reference cone's emission time with the source's velocity; without one it
only widens the cones by an assumed speed. A tracked source supplies the
velocity: the track whose position lies on the reference cone (within
``max_miss_sigma`` lateral std, in front of the node) and that is moving.
Two candidate tracks on the cone are ambiguous: no velocity is taken, since a
wrong one would bend the fused fix toward the other source.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from minimappr.core.multi_node_bearing_fusion import BearingObservation
from minimappr.models import TrackState, TrackStatus

# Below this a track's velocity is the filter's zero initialisation, not motion.
_MINIMUM_MOVING_SPEED_MPS = 1e-6


def _lateral_sigma_at_range(observation: BearingObservation, range_m: float) -> float:
    """The cone's lateral std at ``range_m`` (angular part scales with range)."""
    angular_std_m = observation.lateral_std_m * (range_m / max(observation.range_prior_m, 1e-9))
    return float(np.hypot(angular_std_m, observation.position_std_m))


def track_velocity_on_cone(
    observation: BearingObservation, tracks: Iterable[TrackState], *, max_miss_sigma: float
) -> np.ndarray | None:
    """Velocity (m/s) of the one moving track on the cone, else None."""
    origin = np.asarray(observation.origin_m, dtype=np.float64)
    direction = np.asarray(observation.direction, dtype=np.float64)
    on_cone: list[np.ndarray] = []
    for track in tracks:
        if track.status == TrackStatus.DROPPED.value:
            continue
        offset = np.asarray(track.position_m, dtype=np.float64) - origin
        along_m = float(offset @ direction)
        if along_m <= 0.0:
            continue
        miss_m = float(np.linalg.norm(offset - along_m * direction))
        sigma_m = _lateral_sigma_at_range(observation, along_m)
        if sigma_m <= 0.0 or miss_m > max_miss_sigma * sigma_m:
            continue
        on_cone.append(np.asarray(track.velocity_mps, dtype=np.float64))
    if len(on_cone) != 1:
        return None
    velocity = on_cone[0]
    if not np.all(np.isfinite(velocity)) or float(np.linalg.norm(velocity)) < _MINIMUM_MOVING_SPEED_MPS:
        return None
    return velocity
