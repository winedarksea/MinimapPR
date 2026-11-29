"""BSS-Eval-style orthogonal-projection decomposition of a source estimate.

An estimate ``y`` of target reference ``s_j`` among references ``S = {s_1..s_K}`` splits into

    y = s_target + e_interference + e_artifact

where ``s_target = P_{s_j} y`` (projection onto the span of ``s_j`` and, with a distortion
filter, its delays 0..L-1), ``e_interference = P_S y - P_{s_j} y`` and
``e_artifact = y - P_S y``. This mirrors BSS Eval v3 ``bss_eval_sources`` (Vincent et al.
2006; mir_eval's ``_project``) without a separate noise reference.

``distortion_filter_length_taps``: 0 (default) projects onto the references themselves
(gain only, a single tap), so any filtering of the target counts against the estimate.
BSS Eval v3 uses 512 taps, which forgives time-invariant filtering of up to 512 samples
(about 10.7 ms at 48 kHz) — appropriate when a separator legitimately colours the target.
Projections are computed through FFT correlations, so long filters stay cheap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GAIN_ONLY_FILTER_LENGTH_TAPS = 0


class SeparationMetricUndefinedError(ValueError):
    """A metric is undefined for these signals (e.g. a zero-energy reference); ``reason`` labels why."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


@dataclass(frozen=True)
class ProjectionDecomposition:
    """The three orthogonal parts of an estimate; each has length ``n + L - 1`` samples
    (``n`` for a gain-only projection) because a delayed projection extends past the end."""

    target_component: np.ndarray
    interference_component: np.ndarray
    artifact_component: np.ndarray
    filter_taps: int
    silent_interferer_indices: tuple[int, ...] = ()


def effective_filter_taps(distortion_filter_length_taps: int) -> int:
    """Tap count actually used: 0 (gain-only) and 1 both mean a single tap."""
    if distortion_filter_length_taps < 0:
        raise ValueError(f"distortion filter length must be >= 0, got {distortion_filter_length_taps}")
    return max(1, int(distortion_filter_length_taps))


def mean_square(signal: np.ndarray) -> float:
    return float(np.mean(np.square(signal, dtype=np.float64)))


def require_non_silent(signal: np.ndarray, name: str, zero_energy_mean_square_floor: float) -> None:
    """Raise ``SeparationMetricUndefinedError`` when ``signal`` carries no energy."""
    signal_mean_square = mean_square(signal)
    if not np.isfinite(signal_mean_square):
        raise SeparationMetricUndefinedError("non_finite_signal", f"{name} contains NaN or inf")
    if signal_mean_square <= zero_energy_mean_square_floor:
        raise SeparationMetricUndefinedError(
            f"silent_{name}",
            f"{name} mean square {signal_mean_square:.3e} <= floor {zero_energy_mean_square_floor:.3e}",
        )


def _validated_mono(signal: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one channel); got shape {array.shape}")
    return array


def project_onto_delayed_references(
    references: np.ndarray, estimate: np.ndarray, filter_taps: int
) -> np.ndarray:
    """Least-squares projection of ``estimate`` onto the span of every reference delayed by
    0..filter_taps-1 samples. ``references`` is ``(K, n)``; returns ``n + filter_taps - 1``
    samples. Rank-deficient references (e.g. two identical stems) are handled by the
    minimum-norm least-squares solution, which still yields the exact orthogonal projection."""
    reference_count, sample_count = references.shape
    projected_length = sample_count + filter_taps - 1
    if filter_taps == 1:
        gram = references @ references.T
        correlations = references @ estimate
        coefficients = _solve_normal_equations(gram, correlations)
        return coefficients @ references
    fft_length = int(2 ** np.ceil(np.log2(projected_length)))
    reference_spectra = np.fft.rfft(references, n=fft_length, axis=1)
    estimate_spectrum = np.fft.rfft(estimate, n=fft_length)
    lag_indices = np.arange(filter_taps)
    # Cross-correlation c_ab[m] = sum_u a[u] b[u+m]; Gram block (a, b)[i, j] = c_ab[i - j].
    gram = np.empty((reference_count * filter_taps, reference_count * filter_taps))
    lag_difference = lag_indices[:, np.newaxis] - lag_indices[np.newaxis, :]
    for first in range(reference_count):
        for second in range(first, reference_count):
            cross = np.fft.irfft(
                np.conj(reference_spectra[first]) * reference_spectra[second], n=fft_length
            )
            block = cross[lag_difference % fft_length]
            rows = slice(first * filter_taps, (first + 1) * filter_taps)
            cols = slice(second * filter_taps, (second + 1) * filter_taps)
            gram[rows, cols] = block
            gram[cols, rows] = block.T
    estimate_correlations = np.fft.irfft(
        np.conj(reference_spectra) * estimate_spectrum[np.newaxis, :], n=fft_length, axis=1
    )[:, :filter_taps].reshape(-1)
    coefficients = _solve_normal_equations(gram, estimate_correlations).reshape(
        reference_count, filter_taps
    )
    filter_spectra = np.fft.rfft(coefficients, n=fft_length, axis=1)
    projection = np.fft.irfft(np.sum(filter_spectra * reference_spectra, axis=0), n=fft_length)
    return projection[:projected_length]


def _solve_normal_equations(gram: np.ndarray, correlations: np.ndarray) -> np.ndarray:
    try:
        coefficients, *_ = np.linalg.lstsq(gram, correlations, rcond=None)
    except np.linalg.LinAlgError as failure:
        raise SeparationMetricUndefinedError(
            "projection_solve_failed", f"least-squares projection did not converge: {failure}"
        ) from failure
    return coefficients


def decompose_estimate(
    estimate: np.ndarray,
    target_reference: np.ndarray,
    interferer_references: list[np.ndarray],
    distortion_filter_length_taps: int,
    zero_energy_mean_square_floor: float,
) -> ProjectionDecomposition:
    """Split ``estimate`` into target / interference / artifact components.

    Raises ``SeparationMetricUndefinedError`` for a silent estimate or target reference.
    A silent interferer (e.g. a source with no energy in the evaluation band) spans nothing,
    so it is left out of the subspace and its index is recorded in
    ``silent_interferer_indices`` rather than invalidating the whole measurement.
    """
    estimate = _validated_mono(estimate, "estimate")
    target_reference = _validated_mono(target_reference, "target_reference")
    interferers = [_validated_mono(ref, f"interferer_{i}") for i, ref in enumerate(interferer_references)]
    for name, signal in [("target_reference", target_reference), *[(f"interferer_{i}", r) for i, r in enumerate(interferers)]]:
        if signal.shape != estimate.shape:
            raise ValueError(f"{name} length {signal.shape[0]} != estimate length {estimate.shape[0]}")
    require_non_silent(estimate, "estimate", zero_energy_mean_square_floor)
    require_non_silent(target_reference, "target_reference", zero_energy_mean_square_floor)
    silent_interferer_indices = tuple(
        index
        for index, interferer in enumerate(interferers)
        if mean_square(interferer) <= zero_energy_mean_square_floor
    )
    interferers = [ref for i, ref in enumerate(interferers) if i not in silent_interferer_indices]

    filter_taps = effective_filter_taps(distortion_filter_length_taps)
    padded_estimate = np.concatenate([estimate, np.zeros(filter_taps - 1)])
    target_component = project_onto_delayed_references(target_reference[np.newaxis, :], estimate, filter_taps)
    if interferers:
        all_references = np.stack([target_reference, *interferers])
        all_sources_component = project_onto_delayed_references(all_references, estimate, filter_taps)
    else:
        all_sources_component = target_component
    return ProjectionDecomposition(
        target_component=target_component,
        interference_component=all_sources_component - target_component,
        artifact_component=padded_estimate - all_sources_component,
        filter_taps=filter_taps,
        silent_interferer_indices=silent_interferer_indices,
    )
