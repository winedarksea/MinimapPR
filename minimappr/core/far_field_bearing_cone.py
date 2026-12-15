"""Far-field bearing cone of an unobservable-range Cartesian solve.

Mirror of the cone helpers in ``minimappr-core/src/range_projection.rs``
(``bearing_cone_radial_std_m``, ``single_array_far_field_mode``).

Why a single array stays ``range_asymptotic`` (owner decision 2026-12-11): a
compact array sees no wavefront curvature from a far source, so its 3D
far-field fix is a direction with a placeholder range. Promoting it to
``range_bearing_projected`` displayed it as localized and fed the tracker a
point 50 m along the ray. It is now ``bearing_only``, like the 2D tier
(``planar_tdoa_solve.py``). It keeps the cone covariance (tight laterally,
wide radially), because the bearing itself is well observed. Several arrays
whose joint range is unobservable still promote: their bearing-projected
point is the network's best placement and stays tracker-eligible.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from minimappr.core.range_projection import RANGE_ASYMPTOTIC, RANGE_BEARING_PROJECTED

# Cone radial std: at least this multiple of the solved (placeholder) range...
CONE_RADIAL_STD_RANGE_MULTIPLIER = 4.0
# ...and at least this many metres (Rust ``CONE_RADIAL_STD_FLOOR_M``); the
# default of Settings ``localization_cone_radial_std_floor_m``.
CONE_RADIAL_STD_FLOOR_M = 200.0


def solve_spans_single_array(sensor_ids: Iterable[str], sensor_node_ids: Mapping[str, str] | None) -> bool:
    """True when every sensor sits on one node.

    ``None`` means no membership was given, which the band policy and the
    Rust SRP (``array_index_by_channel = None``) both read as one array.
    A sensor missing from the map is its own node, as in the band policy.
    """
    if sensor_node_ids is None:
        return True
    return len({sensor_node_ids.get(sensor_id, sensor_id) for sensor_id in sensor_ids}) <= 1


def far_field_bearing_mode(*, single_array: bool) -> str:
    """Mode for a well-observed bearing whose range is unobservable."""
    return RANGE_ASYMPTOTIC if single_array else RANGE_BEARING_PROJECTED


def bearing_cone_radial_std_m(
    solved_range_m: float,
    prior_radial_std_m: float,
    radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M,
) -> float:
    """Loosest of 4x the placeholder range, the range prior's std and the
    floor (default 200 m; Rust ``bearing_cone_radial_std_with_floor_m``)."""
    return max(solved_range_m * CONE_RADIAL_STD_RANGE_MULTIPLIER, prior_radial_std_m, radial_std_floor_m)
