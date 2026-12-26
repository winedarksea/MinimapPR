"""Picture position to pan/tilt offset, for an upright, unmirrored picture."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PtzOptics:
    """RLC-823S1, fitted to 31 overlapping stills around a full turn at the widest zoom
    (2026-12-25): about 91 degrees wide. The zoom scale between the ends is assumed linear."""

    # For a point r half-widths from the picture's middle, q = r / focal_half_widths and
    # tan(angle off axis) = q (1 + cubic q^2 + quintic q^4).
    focal_half_widths: float = 1.348
    cubic: float = 0.470
    quintic: float = 0.346
    picture_aspect: float = 16.0 / 9.0
    widest_zoom_counts: int = 26
    longest_zoom_counts: int = 754
    longest_magnification: float = 5.0

    def magnification(self, zoom_counts: int) -> float:
        fraction = (zoom_counts - self.widest_zoom_counts) / (self.longest_zoom_counts - self.widest_zoom_counts)
        return 1.0 + min(1.0, max(0.0, fraction)) * (self.longest_magnification - 1.0)

    def tangent_per_half_width(self, radius_half_widths: float, zoom_counts: int) -> float:
        """Tangent of the angle off axis, per half-width of distance from the middle."""
        focal = self.focal_half_widths * self.magnification(zoom_counts)
        squared = (radius_half_widths / focal) ** 2
        return (1.0 + self.cubic * squared + self.quintic * squared**2) / focal


def picture_point_offset_deg(
    x_fraction: float, y_fraction: float, *, zoom_counts: int, elevation_deg: float, optics: PtzOptics
) -> tuple[float, float]:
    """``(pan, tilt)`` turn in degrees that centers a picture point.

    Fractions run from 0 (left, top) to 1. The point is treated as a ray, so the
    pan turn grows with elevation as it must near the zenith.
    """
    right = 2.0 * x_fraction - 1.0
    up = (1.0 - 2.0 * y_fraction) / optics.picture_aspect
    scale = optics.tangent_per_half_width(math.hypot(right, up), zoom_counts)
    right, up = right * scale, up * scale
    elevation = math.radians(elevation_deg)
    forward = math.cos(elevation) - up * math.sin(elevation)
    height = math.sin(elevation) + up * math.cos(elevation)
    pan = math.atan2(right, forward)
    return math.degrees(pan), math.degrees(math.atan2(height, math.hypot(right, forward))) - elevation_deg
