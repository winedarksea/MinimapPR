"""Picture position to pan/tilt offset, for an upright, unmirrored picture."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PtzOptics:
    """RLC-823S1. ``Set3DPos`` moved 38 counts for a point 1/8 picture off center,
    which gives this width; the zoom scale between the ends is assumed linear."""

    widest_horizontal_view_deg: float = 62.0
    picture_aspect: float = 16.0 / 9.0
    widest_zoom_counts: int = 26
    longest_zoom_counts: int = 754
    longest_magnification: float = 5.0

    def magnification(self, zoom_counts: int) -> float:
        fraction = (zoom_counts - self.widest_zoom_counts) / (self.longest_zoom_counts - self.widest_zoom_counts)
        return 1.0 + min(1.0, max(0.0, fraction)) * (self.longest_magnification - 1.0)


def picture_point_offset_deg(
    x_fraction: float, y_fraction: float, *, zoom_counts: int, elevation_deg: float, optics: PtzOptics
) -> tuple[float, float]:
    """``(pan, tilt)`` turn in degrees that centers a picture point.

    Fractions run from 0 (left, top) to 1. The point is treated as a ray, so the
    pan turn grows with elevation as it must near the zenith.
    """
    half_width = math.tan(math.radians(optics.widest_horizontal_view_deg / 2.0)) / optics.magnification(zoom_counts)
    right = (2.0 * x_fraction - 1.0) * half_width
    up = (1.0 - 2.0 * y_fraction) * half_width / optics.picture_aspect
    elevation = math.radians(elevation_deg)
    forward = math.cos(elevation) - up * math.sin(elevation)
    height = math.sin(elevation) + up * math.cos(elevation)
    pan = math.atan2(right, forward)
    return math.degrees(pan), math.degrees(math.atan2(height, math.hypot(right, forward))) - elevation_deg
