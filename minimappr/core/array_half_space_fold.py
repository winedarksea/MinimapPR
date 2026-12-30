"""Pick the image of a planar array's solve that lies on its half-space side.

``upper`` / ``lower`` mean the source is above / below the horizontal through
the array. The TDOAs leave a solve and its mirror image across the array's own
plane. On a level board those are one above and one below, so the side always
decides. On a tilted board both images can lie above (or below) the
horizontal: the half-space decides only when exactly one of them is on the kept
side. Otherwise the solve stands as an unconstrained one, mirror covariance
included. A wall-mounted board needs no rule of its own: its images share one
height, so nothing is ever decided.

Twin of Rust ``minimappr-core/src/srp_phat_half_space_plane.rs`` (same thresholds).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from minimappr.core.plane_mirror_covariance import layout_axes
from minimappr.spatial_audio.geometry import (
    array_out_of_plane_extent_m,
    reflect_covariance_into_half_space,
    reflect_position_into_half_space,
)

if TYPE_CHECKING:
    from minimappr.core.cartesian_tdoa import CartesianTdoaSolve

# Same values as the sidecar's planar solve (srp_phat_minimum_channels.rs).
PLANAR_ARRAY_COPLANAR_TOLERANCE_M = 1.0e-3
PLANAR_SOLVE_MINIMUM_IN_PLANE_SPREAD_M = 5.0e-3
# Up to here the world-z fold is off by less than the bearing noise. Off the whole
# degrees people enter, where rounding would split the two engines.
LEVEL_PLANE_MAXIMUM_TILT_DEG = 1.25
# An image this far past the horizontal still counts as on the kept side: a
# board-sized array's elevation is no better, and ruling out the wrong image is a
# confident error of up to 180 degrees.
HALF_SPACE_HORIZON_MARGIN_DEG = 2.0

CONSTRAINING_HALF_SPACES = frozenset({"upper", "lower"})


@dataclass(frozen=True, slots=True)
class HalfSpaceFold:
    half_space: str
    centroid_m: np.ndarray
    # Unit plane normal; None folds through world z.
    tilted_normal: np.ndarray | None

    def rules_out_one_image(self, position_m: np.ndarray) -> bool:
        """Whether the side decides between ``position_m`` and its mirror image."""
        if self.tilted_normal is None:
            return True
        offset_m = np.asarray(position_m, dtype=np.float64) - self.centroid_m
        return self._is_on_kept_side(offset_m) != self._is_on_kept_side(self._mirrored(offset_m))

    def fold_solve(self, solve: CartesianTdoaSolve) -> CartesianTdoaSolve:
        """``solve``, or its mirror image when the side rules the solver's own pick out."""
        position_m = np.asarray(solve.position_m, dtype=np.float64)
        # Part of the covariance, so it takes the same reflection.
        position_term_m2 = solve.node_position_covariance_m2
        if self.tilted_normal is None:
            folded_position_m = reflect_position_into_half_space(position_m, float(self.centroid_m[2]), self.half_space)
            was_reflected = not np.allclose(folded_position_m, position_m)
            return replace(
                solve,
                position_m=folded_position_m,
                covariance_m2=reflect_covariance_into_half_space(solve.covariance_m2, was_reflected),
                node_position_covariance_m2=None
                if position_term_m2 is None
                else reflect_covariance_into_half_space(position_term_m2, was_reflected),
            )
        offset_m = position_m - self.centroid_m
        if not self.rules_out_one_image(position_m) or self._is_on_kept_side(offset_m):
            return solve
        reflection = np.eye(3) - 2.0 * np.outer(self.tilted_normal, self.tilted_normal)
        return replace(
            solve,
            position_m=self.centroid_m + self._mirrored(offset_m),
            covariance_m2=reflection @ solve.covariance_m2 @ reflection.T,
            node_position_covariance_m2=None
            if position_term_m2 is None
            else reflection @ position_term_m2 @ reflection.T,
        )

    def _mirrored(self, offset_m: np.ndarray) -> np.ndarray:
        return offset_m - 2.0 * float(offset_m @ self.tilted_normal) * self.tilted_normal

    def _is_on_kept_side(self, offset_m: np.ndarray) -> bool:
        kept_height_m = float(offset_m[2]) if self.half_space == "upper" else -float(offset_m[2])
        lowest_kept_sine = -math.sin(math.radians(HALF_SPACE_HORIZON_MARGIN_DEG))
        return kept_height_m >= lowest_kept_sine * float(np.linalg.norm(offset_m))


def array_is_planar(sensor_positions_m: Sequence[np.ndarray]) -> bool:
    """Coplanar mics that also span their plane (a line has no plane to fold across)."""
    positions = np.asarray(sensor_positions_m, dtype=np.float64)
    if len(positions) < 3 or array_out_of_plane_extent_m(positions) > PLANAR_ARRAY_COPLANAR_TOLERANCE_M:
        return False
    second_axis_spread_m = float(layout_axes(positions).rms_spread_m[1]) * math.sqrt(len(positions))
    return second_axis_spread_m >= PLANAR_SOLVE_MINIMUM_IN_PLANE_SPREAD_M


def half_space_fold(sensor_positions_m: Sequence[np.ndarray], half_space: str | None) -> HalfSpaceFold | None:
    """The fold for one node's solve; None when no side is asked for.

    A layout that is not planar folds through world z, as it always has.
    """
    if half_space not in CONSTRAINING_HALF_SPACES:
        return None
    positions = np.asarray(sensor_positions_m, dtype=np.float64)
    centroid_m = np.mean(positions, axis=0)
    if not array_is_planar(positions):
        return HalfSpaceFold(half_space, centroid_m, None)
    normal = layout_axes(positions).axes[:, 0]
    is_level = abs(float(normal[2])) >= math.cos(math.radians(LEVEL_PLANE_MAXIMUM_TILT_DEG))
    return HalfSpaceFold(half_space, centroid_m, None if is_level else normal)
