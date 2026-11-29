"""Partial constraint from a weak position fix (poor-range bearing intersection).

Two km-spaced nodes whose bearings cross at a shallow angle give a fix that is
tight across the bearings and long along them. Reporting it as a full fix would
inject false range precision into the tracker; dropping it loses the cross-range
information. As a partial constraint it binds to an existing track when the
track lies inside the fix's covariance ellipsoid, and nudges the track mostly
along the well-observed axes.

Residual: Mahalanobis distance ``sqrt(Δᵀ Σ⁻¹ Δ)`` (1.0 = one sigma along Δ).
Correction target: per covariance eigen-axis, move toward the fix by
``λ_min / λ_k`` of the offset, so the best-observed axis is pulled fully and the
range axis only in proportion to how well it is known (no extra tuning knob).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Eigenvalues below this (m²) mean a degenerate covariance that cannot be inverted.
_MINIMUM_COVARIANCE_EIGENVALUE_M2 = 1e-9


@dataclass(frozen=True)
class PositionFixConstraint:
    position_m: np.ndarray
    covariance_m2: np.ndarray
    # Centroid of the receiving nodes, for the moving-source emission-time correction.
    receiver_centroid_m: np.ndarray | None = None
    kind: str = "position_fix"
    maximum_normalized_residual: float | None = None

    def _eigen_decomposition(self) -> tuple[np.ndarray, np.ndarray] | None:
        covariance = np.asarray(self.covariance_m2, dtype=np.float64)
        if covariance.shape != (3, 3) or not np.all(np.isfinite(covariance)):
            return None
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
        except np.linalg.LinAlgError:
            return None
        if float(np.min(eigenvalues)) <= _MINIMUM_COVARIANCE_EIGENVALUE_M2:
            return None
        return eigenvalues, eigenvectors

    def normalized_residual(self, position_m: np.ndarray) -> float:
        decomposition = self._eigen_decomposition()
        if decomposition is None:
            # An unusable covariance constrains nothing it can be trusted on.
            return math.inf
        eigenvalues, eigenvectors = decomposition
        offset = np.asarray(position_m, dtype=np.float64) - np.asarray(self.position_m, dtype=np.float64)
        components = eigenvectors.T @ offset
        return float(math.sqrt(float(np.sum(components * components / eigenvalues))))

    def corrected_position(self, position_m: np.ndarray) -> np.ndarray | None:
        decomposition = self._eigen_decomposition()
        if decomposition is None:
            return None
        eigenvalues, eigenvectors = decomposition
        position = np.asarray(position_m, dtype=np.float64)
        offset_to_fix = np.asarray(self.position_m, dtype=np.float64) - position
        axis_pull = float(np.min(eigenvalues)) / eigenvalues
        components = eigenvectors.T @ offset_to_fix
        return position + eigenvectors @ (axis_pull * components)
