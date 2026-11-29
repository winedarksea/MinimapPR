"""Frequency-domain A-format to B-format (AmbiX) converter for the Sirith
tetrahedral microphone array.

The four capsules are omnidirectional pressure sensors, so a static gain
matrix cannot recover useful velocity components. Instead each FFT bin uses a
first-order pressure-gradient model of a plane wave arriving FROM unit
direction u (SN3D: W = s, [X, Y, Z] = u * s):

    p(r, f) ~= W(f) + j * k(f) * dot(r, [X(f), Y(f), Z(f)])

where r is the centroid-relative capsule position and k = 2*pi*f/c. The +j
sign follows from the forward-FFT convention (X(f) = sum x[n] e^{-j w n}): a
capsule displaced toward the source hears it r.u/c EARLIER, i.e. multiplied by
e^{+j k r.u} ~= 1 + j k r.u. (The pre-2026-11 model used -j and sqrt(2)*W,
which put every source 180 deg away and FuMa-scaled W.) The
frequency-dependent Tikhonov pseudoinverse solves that model per bin, then
X/Y/Z are low-passed above the array's spatial-aliasing limit.

Output: 4-channel AmbiX (ACN order, SN3D) -- rows W, Y, Z, X -- in the
node-local listener frame defined in :mod:`ambisonic_convention`
(+X front, +Y left, +Z up). Directional accuracy of the intensity vector is
within ~1 deg below 1 kHz and ~4 deg at 2 kHz for the 5 cm Sirith tetra; it
degrades toward the alias cutoff, where the low-pass removes X/Y/Z.

Reference geometry (centroid-relative, metres):
    MK1: [ 0.0,    0.050, 0.0   ]
    MK2: [ 0.0433, 0.025, 0.0   ]
    MK3: [ 0.0,    0.0,   0.0   ]  ← raw hardware origin, NOT the centroid
    MK4: [ 0.02165,0.025, 0.04082]

The centroid is approximately [0.016, 0.025, 0.010], so MK3 is NOT at the
centroid. We correct for this by computing the centroid and shifting all
positions before solving the pressure-gradient model.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# ── Geometry (canonical definitions live in spatial_audio.geometry) ──────────

from minimappr.spatial_audio.ambisonic_convention import (  # noqa: E402
    ambisonic_encoding_gains_for_direction_vector,
    first_order_acn_from_pressure_and_velocity,
)
from minimappr.spatial_audio.geometry import (  # noqa: E402
    ALIAS_CUTOFF_HZ,
    SIRITH_MIC_POSITIONS_M,
    SPEED_OF_SOUND_MPS,
    alias_cutoff_from_positions,
)

# Tikhonov regularisation floor at DC (dimensionless noise floor).
TIKHONOV_LAMBDA_0: float = 1e-3
# Reference frequency for frequency-dependent regularisation.
TIKHONOV_F_REF_HZ: float = 120.0

FIRST_ORDER: int = 1


# ── Public API ────────────────────────────────────────────────────────────────


def atob_foa(
    channels: NDArray[np.float32 | np.float64],
    sample_rate_hz: int,
    *,
    block_size: int = 4096,
    hop: int | None = None,
    mic_positions_m: NDArray[np.float64] | None = None,
) -> NDArray[np.float32]:
    """Convert M-channel A-format (raw capsule PCM) to first-order B-format.

    Parameters
    ----------
    channels:
        Shape (M, N), float, normalised ±1.0.  M ≥ 4 mics in the order defined
        by *mic_positions_m* (or SIRITH_MIC_POSITIONS_M when omitted).
    sample_rate_hz:
        Sample rate in Hz.
    block_size:
        FFT size.  Must be a power of two.  Defaults to 4096.
    hop:
        Overlap-add hop in samples.  Defaults to block_size // 2 (50 %).
    mic_positions_m:
        Optional override for mic geometry (shape (M, 3)).  Defaults to the
        Sirith 4-mic array.  Must match channels.shape[0].

    Returns
    -------
    NDArray[np.float32]
        Shape (4, N), AmbiX rows W, Y, Z, X (ACN order, SN3D).
    """
    positions = (
        SIRITH_MIC_POSITIONS_M if mic_positions_m is None else np.asarray(mic_positions_m, dtype=np.float64)
    )
    M = channels.shape[0] if channels.ndim == 2 else 0
    if channels.ndim != 2 or M < 4:
        raise ValueError(f"channels must have shape (M≥4, N), got {channels.shape}")
    if M != positions.shape[0]:
        raise ValueError(
            f"channels has {M} rows but mic_positions_m has {positions.shape[0]} rows"
        )

    n_samples = channels.shape[1]
    if hop is None:
        hop = block_size // 2

    corrected_positions, _ = centroid_corrected_positions(positions)
    freqs = np.fft.rfftfreq(block_size, d=1.0 / sample_rate_hz)

    # Compute spatial-aliasing cutoff from the actual array geometry.
    alias_cutoff_hz = alias_cutoff_from_positions(positions)

    output = np.zeros((4, n_samples), dtype=np.float64)
    norm = np.zeros(n_samples, dtype=np.float64)
    window = np.hanning(block_size)
    # The per-bin decoder depends only on geometry and frequency, so solve it
    # once per call instead of once per block.
    decoders = _per_bin_atob_decoders(corrected_positions, freqs)

    n_blocks = (n_samples + hop - 1) // hop
    for b in range(n_blocks):
        start = b * hop
        end = min(start + block_size, n_samples)
        actual = end - start

        frame = np.zeros((M, block_size), dtype=np.float64)
        frame[:, :actual] = channels[:, start:end]
        frame *= window[np.newaxis, :]

        # Forward FFT of each capsule channel: (M, n_bins)
        A_freq = np.fft.rfft(frame, axis=1)

        # Frequency-dependent regularised pseudoinverse per bin → (4, n_bins),
        # rows W, X, Y, Z (model order), then reordered to ACN W, Y, Z, X.
        B_freq = np.einsum("bcm,mb->cb", decoders, A_freq)

        # Alias LP filter on X/Y/Z above array's spatial-aliasing cutoff.
        _apply_alias_lp(B_freq, freqs, cutoff_hz=alias_cutoff_hz)
        B_freq = first_order_acn_from_pressure_and_velocity(B_freq[0], B_freq[1:4])

        # IFFT back to time domain: (4, block_size)
        B_time = np.fft.irfft(B_freq, n=block_size, axis=1)

        # Overlap-add.
        output[:, start:end] += B_time[:, :actual] * window[:actual][np.newaxis, :]
        norm[start:end] += window[:actual] ** 2

    # Normalise overlap-add.
    safe_norm = np.where(norm > 1e-12, norm, 1.0)
    output /= safe_norm[np.newaxis, :]

    return np.clip(output, -1.0, 1.0).astype(np.float32)


def foa_geometry_suitable(
    positions: NDArray[np.float64],
    max_baseline_m: float,
) -> tuple[bool, str]:
    """Return (suitable, reason) indicating whether *positions* is suitable for FOA.

    FOA synthesis requires ≥ 4 mics and an array baseline ≤ *max_baseline_m*
    (above which spatial aliasing overwhelms the velocity channels).
    """
    n_mics = positions.shape[0]
    if n_mics < 4:
        return False, f"FOA requires ≥4 mics; array has {n_mics}"
    baseline = _max_baseline_m(positions)
    if baseline > max_baseline_m:
        return False, (
            f"array baseline {baseline:.3f} m exceeds FOA limit {max_baseline_m:.3f} m"
        )
    return True, "ok"


def centroid_corrected_positions(
    positions: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (corrected_positions, centroid).

    Shifts all capsule positions so the centroid is at the origin.
    """
    centroid = positions.mean(axis=0)
    return positions - centroid, centroid


def encode_mono_to_bformat(
    mono: NDArray[np.float32 | np.float64],
    direction_xyz: tuple[float, float, float],
) -> NDArray[np.float32]:
    """Encode a mono signal as a first-order AmbiX plane wave.

    Used by the spatial subtraction step:
        B_clean = B_full − Σᵢ Y_obj_i · O_i

    Parameters
    ----------
    mono:
        Shape (N,) mono signal.
    direction_xyz:
        Listener-frame direction (x, y, z) toward the source; normalised here.

    Returns
    -------
    NDArray[np.float32]
        Shape (4, N), AmbiX rows W, Y, Z, X (ACN/SN3D).
    """
    gains = ambisonic_encoding_gains_for_direction_vector(direction_xyz, FIRST_ORDER)
    sig = np.asarray(mono, dtype=np.float64)
    return (gains[:, np.newaxis] * sig[np.newaxis, :]).astype(np.float32)


# ── Internal helpers ──────────────────────────────────────────────────────────


def _max_baseline_m(positions: NDArray[np.float64]) -> float:
    """Return the maximum pairwise distance between any two mic positions."""
    n = positions.shape[0]
    if n < 2:
        return 0.0
    max_d = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            if d > max_d:
                max_d = d
    return max_d


def _build_encoding_matrix(
    positions: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build the M×4 static capsule-direction matrix (ACN/SN3D columns).

    Row i is the first-order AmbiX encoding of the unit vector from the array
    centroid toward mic i: [1, d_y, d_z, d_x]. Diagnostic only; the A-to-B
    path uses the frequency-dependent pressure-gradient model instead.
    """
    corrected, _ = centroid_corrected_positions(positions)
    norms = np.linalg.norm(corrected, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    return ambisonic_encoding_gains_for_direction_vector(corrected / norms, FIRST_ORDER)


def _tikhonov_lambda(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Frequency-dependent Tikhonov regularisation strength.

    λ(f) = λ₀ · (f_ref / max(f, f_ref))²

    Adapts dynamically: at DC the array has no directional information so
    regularisation is maximal (λ₀); above f_ref it decays as 1/f².
    """
    f_clamped = np.maximum(np.abs(freqs), TIKHONOV_F_REF_HZ)
    return TIKHONOV_LAMBDA_0 * (TIKHONOV_F_REF_HZ / f_clamped) ** 2


def _per_bin_atob_decoders(
    corrected_positions_m: NDArray[np.float64],
    freqs: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Tikhonov-regularised pressure-gradient decoders, shape (n_bins, 4, M).

    D(f) = E^H (E E^H + lambda(f) I)^-1, rows in model order W, X, Y, Z.
    lambda > 0 keeps every bin's system positive definite, so the solve
    cannot hit a singular matrix.
    """
    mic_count = corrected_positions_m.shape[0]
    encoders = np.stack(
        [
            _build_frequency_domain_pressure_gradient_matrix(corrected_positions_m, float(freq_hz))
            for freq_hz in freqs
        ]
    )  # (n_bins, M, 4)
    regularised = encoders @ np.conj(np.swapaxes(encoders, 1, 2))
    regularised += _tikhonov_lambda(freqs)[:, np.newaxis, np.newaxis] * np.eye(mic_count)
    # R is Hermitian, so (E^H R^-1) = (R^-1 E)^H.
    return np.conj(np.swapaxes(np.linalg.solve(regularised, encoders), 1, 2))


def _build_frequency_domain_pressure_gradient_matrix(
    corrected_positions_m: NDArray[np.float64],
    freq_hz: float,
) -> NDArray[np.complex128]:
    """Return capsule pressure response to SN3D W/X/Y/Z at one frequency.

    Returns shape (M, 4) (columns in model order W, X, Y, Z) where
    M = corrected_positions_m.shape[0]. See the module docstring for the sign.
    """
    M = corrected_positions_m.shape[0]
    wavenumber = 2.0 * np.pi * max(freq_hz, 0.0) / SPEED_OF_SOUND_MPS
    E = np.zeros((M, 4), dtype=np.complex128)
    E[:, 0] = 1.0
    E[:, 1:] = 1j * wavenumber * corrected_positions_m
    return E


def _apply_alias_lp(
    B_freq: NDArray[np.complex128],
    freqs: NDArray[np.float64],
    *,
    cutoff_hz: float = ALIAS_CUTOFF_HZ,
    order: int = 4,
) -> None:
    """Apply Butterworth-style spatial-aliasing LP filter to X/Y/Z channels
    (B_freq[1:4]) above `cutoff_hz`.  W is left full-bandwidth.

    Modifies `B_freq` in-place.
    """
    # Butterworth magnitude response: H(f) = 1 / sqrt(1 + (f/fc)^(2*order))
    f_ratio = np.abs(freqs) / cutoff_hz
    gain = 1.0 / np.sqrt(1.0 + f_ratio ** (2 * order))
    # Apply only to X, Y, Z.
    B_freq[1:4, :] *= gain[np.newaxis, :]
