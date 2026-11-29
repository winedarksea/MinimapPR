"""Single home for the MinimapPR ambisonic convention (AmbiX).

Contract every spatial-audio module (A-to-B, parametric enhancement, object
encoding, third-order mixdown, ADM/IAMF export) must follow:

* Channel order: ACN (Ambisonic Channel Number), ``acn = l*l + l + m``.
  First order is therefore ``[W, Y, Z, X]``.
* Normalisation: SN3D (Schmidt semi-normalised, no Condon-Shortley phase).
  A unit plane wave from direction ``u`` encodes as ``W = 1, Y = u_y,
  Z = u_z, X = u_x`` -- W is NOT scaled by 1/sqrt(2) (that is FuMa).
* Listener frame: +X front, +Y left, +Z up (right-handed). Azimuth is
  measured counter-clockwise from +X toward +Y; elevation is positive up.
  For a node with identity orientation this is the node-local body frame.

Real SN3D spherical harmonics are implemented in closed Cartesian form up to
order 3 (16 channels), which is what the third-order IAMF/AmbiX export needs.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

MAX_SUPPORTED_AMBISONIC_ORDER: int = 3

ACN_W: int = 0
ACN_Y: int = 1
ACN_Z: int = 2
ACN_X: int = 3
# Rows of a first-order ACN bed that hold the velocity components in x, y, z
# order, i.e. ``bed[FIRST_ORDER_ACN_ROWS_FOR_XYZ]`` -> (X, Y, Z).
FIRST_ORDER_ACN_ROWS_FOR_XYZ: tuple[int, int, int] = (ACN_X, ACN_Y, ACN_Z)

_FUMA_W_TO_SN3D_W_GAIN: float = math.sqrt(2.0)


def ambisonic_channel_count_for_order(order: int) -> int:
    _require_supported_order(order)
    return (order + 1) * (order + 1)


def acn_index(degree_l: int, order_m: int) -> int:
    if abs(order_m) > degree_l:
        raise ValueError(f"|m|={abs(order_m)} exceeds l={degree_l}")
    return degree_l * degree_l + degree_l + order_m


def unit_direction_from_azimuth_elevation(
    azimuth_rad: ArrayLike,
    elevation_rad: ArrayLike,
) -> NDArray[np.float64]:
    """Listener-frame unit vector(s); output shape ``(..., 3)``."""
    azimuth = np.asarray(azimuth_rad, dtype=np.float64)
    elevation = np.asarray(elevation_rad, dtype=np.float64)
    cos_elevation = np.cos(elevation)
    return np.stack(
        [cos_elevation * np.cos(azimuth), cos_elevation * np.sin(azimuth), np.sin(elevation)],
        axis=-1,
    )


def azimuth_elevation_from_unit_direction(
    direction_xyz: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Inverse of :func:`unit_direction_from_azimuth_elevation` (radians).

    Azimuth is wrapped to (-pi, pi]; the input need not be normalised.
    """
    direction = np.asarray(direction_xyz, dtype=np.float64)
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    azimuth = np.arctan2(y, x)
    elevation = np.arctan2(z, np.hypot(x, y))
    return azimuth, elevation


def real_sn3d_spherical_harmonics_from_unit_direction(
    direction_xyz: ArrayLike,
    order: int,
) -> NDArray[np.float64]:
    """Real SN3D spherical harmonics in ACN order for unit direction(s).

    ``direction_xyz`` has shape ``(..., 3)`` and must be unit length; the
    result has shape ``(..., (order+1)**2)``.
    """
    channel_count = ambisonic_channel_count_for_order(order)
    direction = np.asarray(direction_xyz, dtype=np.float64)
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    harmonics = np.empty(direction.shape[:-1] + (channel_count,), dtype=np.float64)
    harmonics[..., 0] = 1.0
    if order >= 1:
        harmonics[..., 1] = y
        harmonics[..., 2] = z
        harmonics[..., 3] = x
    if order >= 2:
        sqrt3 = math.sqrt(3.0)
        harmonics[..., 4] = sqrt3 * x * y
        harmonics[..., 5] = sqrt3 * y * z
        harmonics[..., 6] = 0.5 * (3.0 * z * z - 1.0)
        harmonics[..., 7] = sqrt3 * x * z
        harmonics[..., 8] = 0.5 * sqrt3 * (x * x - y * y)
    if order >= 3:
        sqrt_5_8 = math.sqrt(5.0 / 8.0)
        sqrt_3_8 = math.sqrt(3.0 / 8.0)
        sqrt15 = math.sqrt(15.0)
        harmonics[..., 9] = sqrt_5_8 * y * (3.0 * x * x - y * y)
        harmonics[..., 10] = sqrt15 * x * y * z
        harmonics[..., 11] = sqrt_3_8 * y * (5.0 * z * z - 1.0)
        harmonics[..., 12] = 0.5 * z * (5.0 * z * z - 3.0)
        harmonics[..., 13] = sqrt_3_8 * x * (5.0 * z * z - 1.0)
        harmonics[..., 14] = 0.5 * sqrt15 * z * (x * x - y * y)
        harmonics[..., 15] = sqrt_5_8 * x * (x * x - 3.0 * y * y)
    return harmonics


def ambisonic_encoding_gains(
    azimuth_rad: ArrayLike,
    elevation_rad: ArrayLike,
    order: int,
) -> NDArray[np.float64]:
    """Plane-wave encoding gains (ACN/SN3D) for listener-frame angles."""
    return real_sn3d_spherical_harmonics_from_unit_direction(
        unit_direction_from_azimuth_elevation(azimuth_rad, elevation_rad),
        order,
    )


def ambisonic_encoding_gains_for_direction_vector(
    direction_xyz: ArrayLike,
    order: int,
) -> NDArray[np.float64]:
    """Encoding gains for a (not necessarily unit) listener-frame vector.

    Raises ``ValueError`` for a zero vector: there is no direction to encode
    and silently picking one would misplace the source.
    """
    direction = np.asarray(direction_xyz, dtype=np.float64)
    norms = np.linalg.norm(direction, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("cannot encode a zero-length direction vector")
    return real_sn3d_spherical_harmonics_from_unit_direction(direction / norms, order)


def first_order_acn_from_pressure_and_velocity(
    pressure: NDArray[np.generic],
    velocity_xyz: NDArray[np.generic],
) -> NDArray[np.generic]:
    """Stack W and (X, Y, Z) component arrays into ACN rows ``[W, Y, Z, X]``.

    ``velocity_xyz`` has shape ``(3, ...)`` in x, y, z order.
    """
    return np.stack([pressure, velocity_xyz[1], velocity_xyz[2], velocity_xyz[0]], axis=0)


def velocity_xyz_from_first_order_acn(bed: NDArray[np.generic]) -> NDArray[np.generic]:
    """Return the ``(3, ...)`` X, Y, Z rows of an ACN first-order bed."""
    return bed[list(FIRST_ORDER_ACN_ROWS_FOR_XYZ)]


def fuma_first_order_to_ambix(fuma_wxyz: NDArray[np.generic]) -> NDArray[np.float64]:
    """FuMa ``[W, X, Y, Z]`` (W at -3 dB) -> AmbiX ``[W, Y, Z, X]`` (SN3D)."""
    fuma = np.asarray(fuma_wxyz, dtype=np.float64)
    if fuma.shape[0] != 4:
        raise ValueError(f"expected 4 FuMa first-order rows, got {fuma.shape[0]}")
    return np.stack([_FUMA_W_TO_SN3D_W_GAIN * fuma[0], fuma[2], fuma[3], fuma[1]], axis=0)


def ambix_first_order_to_fuma(ambix_wyzx: NDArray[np.generic]) -> NDArray[np.float64]:
    """AmbiX ``[W, Y, Z, X]`` (SN3D) -> FuMa ``[W, X, Y, Z]``."""
    ambix = np.asarray(ambix_wyzx, dtype=np.float64)
    if ambix.shape[0] < 4:
        raise ValueError(f"expected >= 4 AmbiX rows, got {ambix.shape[0]}")
    return np.stack([ambix[0] / _FUMA_W_TO_SN3D_W_GAIN, ambix[3], ambix[1], ambix[2]], axis=0)


def estimate_direction_from_first_order_intensity(
    bed: NDArray[np.generic],
) -> NDArray[np.float64]:
    """Unit active-intensity direction ``mean(W * [X, Y, Z])`` of an ACN bed.

    Works on time-domain rows (shape ``(>=4, N)``). Raises when the bed has
    no directional energy rather than inventing a direction.
    """
    rows = np.asarray(bed, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] < 4:
        raise ValueError(f"bed must have shape (>=4, N), got {rows.shape}")
    pressure = rows[ACN_W]
    intensity = np.array(
        [float(np.mean(pressure * rows[row])) for row in FIRST_ORDER_ACN_ROWS_FOR_XYZ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(intensity))
    if not np.isfinite(norm) or norm <= 1e-20:
        raise ValueError("bed has no directional intensity")
    return intensity / norm


def _require_supported_order(order: int) -> None:
    if not 0 <= int(order) <= MAX_SUPPORTED_AMBISONIC_ORDER:
        raise ValueError(
            f"ambisonic order {order} unsupported (0..{MAX_SUPPORTED_AMBISONIC_ORDER})"
        )
