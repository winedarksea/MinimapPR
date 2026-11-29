"""Per-target noise covariance from target-silent frames, with explicit tiers.

For each target the covariance is averaged over every frame in which the
target is silent (outside its guarded activity), i.e. frames that hold the
*other* sources and the background. Probe C: the adaptive null depth comes
from the interferer being present in this covariance (explicit constraints
alone cap at ~20 dB under capsule mismatch), so this is the primary tier.

Tiers (``CovarianceTier``), always reported per stem:
* ``target_silent_frames``: trace-relative loading ``object_extraction_diagonal_loading``.
* ``target_silent_frames_leak_robust``: same frames, leak-robust loading
  (``object_extraction_leak_robust_enabled``); trades null depth for less
  target cancellation when activity gating is unreliable.
* ``spatially_white``: fewer than ``min_target_silent_frames`` silent frames;
  identity covariance (delay-and-sum-like response + explicit nulls) and no
  post-filter noise estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.types import CovarianceTier


class NoiseCovarianceAccumulator:
    """Streaming sum of ``x x^H`` over selected frames, per bin: (F, M, M)."""

    def __init__(self, bin_count: int, channel_count: int) -> None:
        self._outer_product_sum = np.zeros((bin_count, channel_count, channel_count), dtype=np.complex128)
        self._frame_count = 0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def add_frames(self, spectra: NDArray[np.complex128], frame_mask: NDArray[np.bool_]) -> None:
        """``spectra`` (channels, frames, bins); ``frame_mask`` (frames,) selects frames to add."""
        selected = spectra[:, frame_mask, :]
        if selected.shape[1] == 0:
            return
        self._outer_product_sum += np.einsum("atf,btf->fab", selected, np.conj(selected), optimize=True)
        self._frame_count += int(selected.shape[1])

    def mean_covariance(self) -> NDArray[np.complex128]:
        if self._frame_count == 0:
            raise ValueError("no frames accumulated")
        return self._outer_product_sum / float(self._frame_count)


@dataclass(frozen=True, slots=True, eq=False)
class NoiseCovarianceEstimate:
    tier: CovarianceTier
    target_silent_frame_count: int
    # Trace-relative loading actually applied (0.0 for the spatially white tier).
    diagonal_loading_trace_relative: float
    # Unloaded covariance (F, M, M) for the post-filter noise estimate; None when white.
    covariance: NDArray[np.complex128] | None
    # Inverse of the loaded covariance (F, M, M) used by the LCMV weights.
    loaded_inverse: NDArray[np.complex128]
    notes: tuple[str, ...] = ()


def apply_trace_relative_loading(covariance: NDArray[np.complex128], loading: float) -> NDArray[np.complex128]:
    channel_count = covariance.shape[-1]
    mean_diagonal_power = np.real(np.trace(covariance, axis1=-2, axis2=-1)) / channel_count
    identity = np.eye(channel_count)[None, :, :]
    return covariance + (loading * mean_diagonal_power)[:, None, None] * identity


def resolve_noise_covariance(
    accumulator: NoiseCovarianceAccumulator,
    *,
    channel_count: int,
    bin_count: int,
    min_target_silent_frames: int,
    diagonal_loading_trace_relative: float,
    leak_robust_enabled: bool,
) -> NoiseCovarianceEstimate:
    silent_frame_count = accumulator.frame_count
    if silent_frame_count < min_target_silent_frames:
        identity = np.broadcast_to(np.eye(channel_count, dtype=np.complex128), (bin_count, channel_count, channel_count))
        return NoiseCovarianceEstimate(
            tier=CovarianceTier.SPATIALLY_WHITE,
            target_silent_frame_count=silent_frame_count,
            diagonal_loading_trace_relative=0.0,
            covariance=None,
            loaded_inverse=identity.copy(),
            notes=(
                f"spatially_white: {silent_frame_count} target-silent frames < required "
                f"{min_target_silent_frames}; identity covariance, explicit nulls only, post-filter off",
            ),
        )
    tier = CovarianceTier.TARGET_SILENT_FRAMES_LEAK_ROBUST if leak_robust_enabled else CovarianceTier.TARGET_SILENT_FRAMES
    covariance = accumulator.mean_covariance()
    loaded = apply_trace_relative_loading(covariance, diagonal_loading_trace_relative)
    # Bins whose silent frames are exactly zero carry no noise information; the
    # identity is the only defined choice there, and the count is reported.
    zero_energy_bins = np.real(np.trace(covariance, axis1=-2, axis2=-1)) <= 0.0
    notes: tuple[str, ...] = ()
    if np.any(zero_energy_bins):
        loaded[zero_energy_bins] = np.eye(channel_count)
        notes = (f"{int(zero_energy_bins.sum())} bins had zero-energy target-silent frames; identity used there",)
    try:
        loaded_inverse = np.linalg.inv(loaded)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            f"loaded noise covariance is singular (loading {diagonal_loading_trace_relative}); "
            "loading must be > 0 for rank-deficient target-silent data"
        ) from error
    return NoiseCovarianceEstimate(
        tier=tier,
        target_silent_frame_count=silent_frame_count,
        diagonal_loading_trace_relative=float(diagonal_loading_trace_relative),
        covariance=covariance,
        loaded_inverse=loaded_inverse,
        notes=notes,
    )
