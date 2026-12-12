"""Widen an unobservable-range fix's radial std to the far-field envelope.

Why: both solvers build a bearing cone whose radial std is
max(4 r, prior, 200 m) around a 50 m placeholder
(``far_field_bearing_cone.bearing_cone_radial_std_m``, Rust
``range_projection::bearing_cone_radial_std_m``), so the published ellipse
stops near 250 m while the source may be anywhere out to
``localization_far_field_max_range_m`` (5 km live). A 2 km source then sits
~9 sigma off its own fix, which makes the fix wrong for every consumer that
reads the covariance as an error bound (tracker gating, entity absorption).
Applied at the shared covariance seam (``FusionNode._clamp_localization_covariance``)
so both ingest paths get it, before the range-proportional ceiling clamp.
Behind ``localization_bearing_cone_far_field_envelope_enabled`` (default off)
because it moves tracker association.
"""

from __future__ import annotations

import numpy as np

# Below this the fix sits on the centroid and has no radial axis.
MINIMUM_RADIAL_AXIS_LENGTH_M = 1.0e-9


def covariance_with_radial_std_at_least(
    covariance_m2,
    *,
    position_m,
    centroid_m,
    radial_std_m: float,
) -> list[list[float]] | None:
    """``covariance_m2`` with its variance along centroid -> position raised to
    ``radial_std_m**2`` (never lowered). ``None`` passes through; a fix on the
    centroid or a non-finite input comes back unchanged."""
    if covariance_m2 is None:
        return None
    covariance = np.asarray(covariance_m2, dtype=np.float64)
    offset = np.asarray(position_m, dtype=np.float64).reshape(-1) - np.asarray(centroid_m, dtype=np.float64).reshape(-1)
    if covariance.shape != (3, 3) or offset.size != 3 or not np.all(np.isfinite(covariance)) or not np.all(np.isfinite(offset)):
        return covariance_m2
    length_m = float(np.linalg.norm(offset))
    if length_m < MINIMUM_RADIAL_AXIS_LENGTH_M or not np.isfinite(radial_std_m) or radial_std_m <= 0.0:
        return covariance_m2
    radial_axis = offset / length_m
    deficit_m2 = radial_std_m * radial_std_m - float(radial_axis @ covariance @ radial_axis)
    if deficit_m2 <= 0.0:
        return covariance_m2
    widened = covariance + deficit_m2 * np.outer(radial_axis, radial_axis)
    return [[float(value) for value in row] for row in widened]
