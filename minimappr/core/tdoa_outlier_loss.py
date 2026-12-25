"""How far a pair delay may miss before it stops pulling at full strength.

The Cartesian solve first fits plain least squares. If that leaves a weighted
residual beyond the outlier scale, it refits with a soft-L1 loss, where a residual
well over the scale counts only in proportion to its size. Until 2026-12-25 the
soft-L1 scale was 1 s on residuals of microseconds, so a wrong cross-node peak
(tens of milliseconds) set the position on its own.

The scale applies to residuals already multiplied by the square root of the pair
weight, so a pair whose clock is declared bad has to miss by more before it counts
as an outlier. 100 us is above the 10-50 us jitter of a clean correlation peak.
The evidence is in docs/point_network_bakeoff.md, "Outlier scale".

Rust mirror: ``minimappr-core/src/tdoa_solver/outlier_limited_residuals.rs``.
"""

from __future__ import annotations

import numpy as np

# Default of Settings ``localization_tdoa_outlier_scale_seconds``.
DEFAULT_TDOA_OUTLIER_SCALE_SECONDS = 100.0e-6
# scipy ``f_scale`` of the least-squares fit: its residuals, in seconds, never reach it.
UNLIMITED_LOSS_SCALE = 1.0


def has_outlier(residual_seconds: np.ndarray, outlier_scale_seconds: float) -> bool:
    """Whether the refit is needed; a scale of 0 turns it off."""
    return outlier_scale_seconds > 0.0 and bool(np.any(np.abs(residual_seconds) > outlier_scale_seconds))


def outlier_limited(residual_seconds: np.ndarray, outlier_scale_seconds: float) -> np.ndarray:
    """Residuals whose sum of squares is the soft-L1 cost, for the steps that compare
    or search on a plain sum of squares."""
    ratio_squared = np.square(residual_seconds / outlier_scale_seconds)
    # 2 (sqrt(1 + z) - 1), written so that a small z keeps its digits.
    return residual_seconds * np.sqrt(2.0 / (np.sqrt(1.0 + ratio_squared) + 1.0))
