"""Floor-limited single-channel Wiener post-filter on one LCMV output.

Residual noise power at the beamformer output is predicted from the target's
own (unloaded) target-silent covariance, ``phi_n = w^H R_n w``, so the
post-filter removes what the spatial filter could not (diffuse background,
residual interference) without a separate noise tracker. Output power is
recursively smoothed (``postfilter_power_smoothing_ms``) to avoid musical
noise, and the gain is limited below by ``object_extraction_postfilter_floor_db``
(0 dB disables the post-filter). The smoothing state is carried across STFT
blocks so block boundaries are invisible.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter


def recursive_smoothing_coefficient(smoothing_ms: float, stft_hop: int, sample_rate_hz: int) -> float:
    if smoothing_ms <= 0.0:
        return 0.0
    hop_ms = 1000.0 * stft_hop / sample_rate_hz
    return math.exp(-hop_ms / smoothing_ms)


class FloorLimitedWienerPostfilter:
    def __init__(
        self,
        *,
        noise_covariance: NDArray[np.complex128] | None,
        floor_db: float,
        smoothing_coefficient: float,
    ) -> None:
        if floor_db > 0.0:
            raise ValueError("post-filter floor must be <= 0 dB")
        self._noise_covariance = noise_covariance
        self._floor_gain = 10.0 ** (floor_db / 20.0)
        self._smoothing_coefficient = smoothing_coefficient
        self._smoothing_state: NDArray[np.float64] | None = None
        self.floor_limited_cell_count = 0
        self.evaluated_cell_count = 0

    @property
    def enabled(self) -> bool:
        return self._noise_covariance is not None and self._floor_gain < 1.0

    def gains(
        self,
        beamformer_output: NDArray[np.complex128],
        weights: NDArray[np.complex128],
        frame_mask: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        """Gains (frames, bins) for output ``Y`` (frames, bins) and ``weights`` (frames, bins, M).

        ``frame_mask`` marks frames that count towards the floor-hit statistics.
        """
        if not self.enabled:
            return np.ones(beamformer_output.shape, dtype=np.float64)
        output_power = np.abs(beamformer_output) ** 2
        alpha = self._smoothing_coefficient
        if self._smoothing_state is None:
            self._smoothing_state = output_power[0] if output_power.shape[0] else np.zeros(output_power.shape[1])
        smoothed, final_state = lfilter(
            [1.0 - alpha], [1.0, -alpha], output_power, axis=0, zi=(alpha * self._smoothing_state)[None, :]
        )
        self._smoothing_state = smoothed[-1] if smoothed.shape[0] else self._smoothing_state
        del final_state
        residual_noise_power = np.real(
            np.einsum("tfa,fab,tfb->tf", np.conj(weights), self._noise_covariance, weights, optimize=True)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            wiener = 1.0 - residual_noise_power / smoothed
        wiener = np.where(np.isfinite(wiener), wiener, self._floor_gain)
        gains = np.clip(wiener, self._floor_gain, 1.0)
        counted = gains[frame_mask]
        self.evaluated_cell_count += int(counted.size)
        self.floor_limited_cell_count += int(np.count_nonzero(counted <= self._floor_gain))
        return gains

    def summary_note(self) -> str:
        if not self.enabled:
            reason = "no target-silent noise estimate" if self._noise_covariance is None else "floor 0 dB"
            return f"post-filter disabled ({reason})"
        share = self.floor_limited_cell_count / self.evaluated_cell_count if self.evaluated_cell_count else 0.0
        return f"post-filter floor {20.0 * math.log10(self._floor_gain):.1f} dB hit in {100.0 * share:.1f}% of target-active cells"
