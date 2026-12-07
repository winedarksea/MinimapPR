"""Pure geometry for the tetra phone-source bearing test (no I/O).

Conventions (match ``minimappr``):
- Site frame is ENU metres (x east, y north, z up).
- Compass bearing = atan2(east, north), degrees clockwise from north in [0, 360).
- TDOA per sensor = t(sensor) - t(reference), as ``gcc_phat(signal=sensor,
  reference_signal=reference)`` returns it (its cross-spectrum is
  sig * conj(ref), so a positive lag means the sensor hears later) and as the
  Cartesian solver models it: (|x - p_sensor| - |x - p_ref|) / c.
- Far field: a source in unit direction u (array -> source) reaches sensor p at
  t(p) = -p.u / c, so tdoa(p) = -(p - p_ref).u / c.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from minimappr.spatial_audio.geometry import orientation_rotation_matrix

FULL_CIRCLE_DEG = 360.0
HALF_CIRCLE_DEG = 180.0
DEFAULT_SPEED_OF_SOUND_M_S = 343.0
SPEED_OF_SOUND_AT_ZERO_CELSIUS_M_S = 331.3
ZERO_CELSIUS_KELVIN = 273.15
AZIMUTH_GRID_STEP_DEG = 1.0
ELEVATION_GRID_STEP_DEG = 1.0
ELEVATION_GRID_LIMIT_DEG = 90.0
# Below this mean resultant length the circular mean is meaningless.
MINIMUM_RESULTANT_LENGTH = 1e-12
MIRROR_HYPOTHESIS_MINIMUM_PHONES = 3
CHANNEL_SEPARATOR = ":ch"


def speed_of_sound_from_temperature_m_s(temperature_c: float) -> float:
    return SPEED_OF_SOUND_AT_ZERO_CELSIUS_M_S * math.sqrt(1.0 + temperature_c / ZERO_CELSIUS_KELVIN)


def compass_bearing_deg(east_m: float, north_m: float) -> float:
    return math.degrees(math.atan2(east_m, north_m)) % FULL_CIRCLE_DEG


def wrap_signed_deg(angle_deg: float) -> float:
    """Wrap into [-180, 180)."""
    return (angle_deg + HALF_CIRCLE_DEG) % FULL_CIRCLE_DEG - HALF_CIRCLE_DEG


def clockwise_separation_deg(from_deg: float, to_deg: float) -> float:
    return (to_deg - from_deg) % FULL_CIRCLE_DEG


def _mean_resultant(angles_deg: list[float]) -> tuple[float, float]:
    radians = np.radians(np.asarray(angles_deg, dtype=np.float64))
    return float(np.mean(np.sin(radians))), float(np.mean(np.cos(radians)))


def circular_mean_deg(angles_deg: list[float]) -> float | None:
    if not angles_deg:
        return None
    mean_sin, mean_cos = _mean_resultant(angles_deg)
    if math.hypot(mean_sin, mean_cos) < MINIMUM_RESULTANT_LENGTH:
        return None
    return math.degrees(math.atan2(mean_sin, mean_cos)) % FULL_CIRCLE_DEG


def circular_std_deg(angles_deg: list[float]) -> float | None:
    """Mardia circular standard deviation sqrt(-2 ln R); 0 for identical angles."""
    if not angles_deg:
        return None
    resultant_length = math.hypot(*_mean_resultant(angles_deg))
    if resultant_length < MINIMUM_RESULTANT_LENGTH:
        return math.inf
    return math.degrees(math.sqrt(max(0.0, -2.0 * math.log(min(1.0, resultant_length)))))


def unit_direction_from_compass(bearing_deg: float, elevation_deg: float) -> NDArray[np.float64]:
    bearing = math.radians(bearing_deg)
    elevation = math.radians(elevation_deg)
    return np.array([
        math.sin(bearing) * math.cos(elevation),
        math.cos(bearing) * math.cos(elevation),
        math.sin(elevation),
    ])


def direction_to_compass(direction: NDArray[np.float64]) -> tuple[float, float]:
    east, north, up = (float(value) for value in direction)
    return compass_bearing_deg(east, north), math.degrees(math.atan2(up, math.hypot(east, north)))


def sensor_offsets_enu(body_offsets_m: list[list[float]], orientation: dict | None) -> NDArray[np.float64]:
    """Body-frame offsets rotated into ENU with the server's own yaw/pitch/roll rule."""
    orientation = orientation or {}
    rotation = orientation_rotation_matrix(SimpleNamespace(
        yaw_deg=float(orientation.get("yaw_deg", 0.0)),
        pitch_deg=float(orientation.get("pitch_deg", 0.0)),
        roll_deg=float(orientation.get("roll_deg", 0.0)),
    ))
    return (rotation @ np.asarray(body_offsets_m, dtype=np.float64).T).T


def channel_index(sensor_id: str, node_id: str) -> int | None:
    """``"<node>:chN"`` -> N for this node; None for other nodes' sensors."""
    prefix = node_id + CHANNEL_SEPARATOR
    if not sensor_id.startswith(prefix):
        return None
    try:
        return int(sensor_id[len(prefix):])
    except ValueError:
        return None


def predicted_tdoa_s(
    offsets_enu: NDArray[np.float64], channel_indices: list[int], reference_index: int,
    direction: NDArray[np.float64], speed_of_sound_m_s: float,
) -> NDArray[np.float64]:
    baselines = offsets_enu[channel_indices] - offsets_enu[reference_index]
    return -(baselines @ direction) / speed_of_sound_m_s


@lru_cache(maxsize=1)
def _direction_grid() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    azimuths = np.arange(0.0, FULL_CIRCLE_DEG, AZIMUTH_GRID_STEP_DEG)
    elevations = np.arange(-ELEVATION_GRID_LIMIT_DEG, ELEVATION_GRID_LIMIT_DEG + ELEVATION_GRID_STEP_DEG / 2, ELEVATION_GRID_STEP_DEG)
    azimuth_mesh, elevation_mesh = np.meshgrid(azimuths, elevations, indexing="ij")
    azimuth_flat = azimuth_mesh.ravel()
    elevation_flat = elevation_mesh.ravel()
    azimuth_radians = np.radians(azimuth_flat)
    elevation_radians = np.radians(elevation_flat)
    directions = np.stack([
        np.sin(azimuth_radians) * np.cos(elevation_radians),
        np.cos(azimuth_radians) * np.cos(elevation_radians),
        np.sin(elevation_radians),
    ], axis=1)
    return azimuth_flat, elevation_flat, directions


@dataclass(frozen=True)
class PlaneWaveFit:
    bearing_deg: float
    elevation_deg: float
    rms_residual_s: float
    measurement_count: int
    # Two lags fix the direction only up to a reflection through the plane of
    # the three sensors; with a tilted plane (any pair using the apex mic) the
    # reflection changes the azimuth too. The primary pick is the reflection
    # nearer the horizon (phones sit near array height); the other is kept here.
    alternate_bearing_deg: float | None = None
    alternate_elevation_deg: float | None = None


def fit_plane_wave_direction(
    tdoa_by_channel: dict[int, float], reference_index: int,
    offsets_enu: NDArray[np.float64], speed_of_sound_m_s: float,
) -> PlaneWaveFit | None:
    """Grid-search the far-field direction minimising the squared TDOA residual.

    Needs two non-reference channels (two unknowns). With exactly two the fit
    is exact up to a front/back-of-plane ambiguity; the grid returns one of them.
    """
    channels = [index for index in sorted(tdoa_by_channel) if index != reference_index and index < len(offsets_enu)]
    if len(channels) < 2 or reference_index >= len(offsets_enu):
        return None
    measured = np.array([tdoa_by_channel[index] for index in channels])
    azimuths, elevations, directions = _direction_grid()
    baselines = offsets_enu[channels] - offsets_enu[reference_index]
    predicted = -(directions @ baselines.T) / speed_of_sound_m_s
    squared_residuals = np.sum((predicted - measured) ** 2, axis=1)
    best = int(np.argmin(squared_residuals))
    bearing_deg, elevation_deg = float(azimuths[best]), float(elevations[best])
    alternate = None
    if len(channels) == 2:
        normal = np.cross(baselines[0], baselines[1])
        normal_length = float(np.linalg.norm(normal))
        if normal_length > 0.0:
            normal /= normal_length
            direction = directions[best]
            reflected = direction - 2.0 * float(direction @ normal) * normal
            reflected_bearing, reflected_elevation = direction_to_compass(reflected)
            if abs(wrap_signed_deg(reflected_bearing - bearing_deg)) >= AZIMUTH_GRID_STEP_DEG or abs(reflected_elevation - elevation_deg) >= ELEVATION_GRID_STEP_DEG:
                alternate = (reflected_bearing, reflected_elevation)
                if abs(reflected_elevation) < abs(elevation_deg):
                    alternate = (bearing_deg, elevation_deg)
                    bearing_deg, elevation_deg = reflected_bearing, reflected_elevation
    return PlaneWaveFit(
        bearing_deg=bearing_deg,
        elevation_deg=elevation_deg,
        rms_residual_s=float(math.sqrt(squared_residuals[best] / len(channels))),
        measurement_count=len(channels),
        alternate_bearing_deg=None if alternate is None else alternate[0],
        alternate_elevation_deg=None if alternate is None else alternate[1],
    )


# ---------------------------------------------------------------- global scoring

def _rms(values: list[float]) -> float:
    return math.sqrt(sum(value * value for value in values) / len(values)) if values else math.nan


def rotation_hypothesis(truth_deg: list[float], measured_deg: list[float]) -> dict:
    """measured = truth + offset; offset = circular mean of the differences."""
    differences = [wrap_signed_deg(measured - truth) for truth, measured in zip(truth_deg, measured_deg)]
    offset = circular_mean_deg(differences)
    offset = 0.0 if offset is None else offset
    residuals = [wrap_signed_deg(difference - offset) for difference in differences]
    return {"offset_deg": wrap_signed_deg(offset), "residuals_deg": residuals, "rms_residual_deg": _rms(residuals)}


def mirror_hypothesis(truth_deg: list[float], measured_deg: list[float]) -> dict:
    """measured = 2*axis - truth. circmean(measured + truth) estimates 2*axis;
    axis is then defined mod 180 (both choices give the same mapping)."""
    sums = [(measured + truth) % FULL_CIRCLE_DEG for truth, measured in zip(truth_deg, measured_deg)]
    double_axis = circular_mean_deg(sums)
    double_axis = 0.0 if double_axis is None else double_axis
    residuals = [wrap_signed_deg(measured - (double_axis - truth)) for truth, measured in zip(truth_deg, measured_deg)]
    return {"axis_deg": (double_axis / 2.0) % HALF_CIRCLE_DEG, "residuals_deg": residuals, "rms_residual_deg": _rms(residuals)}


def rotation_sense(truth_deg: list[float], measured_deg: list[float]) -> str:
    """Walk the phones clockwise in truth order and sum the measured clockwise
    steps: one turn = same sense, n-1 turns = exactly reversed (mirrored)."""
    count = len(truth_deg)
    if count < MIRROR_HYPOTHESIS_MINIMUM_PHONES:
        return "undetermined"
    order = sorted(range(count), key=lambda index: truth_deg[index])
    total = sum(
        clockwise_separation_deg(measured_deg[order[step]], measured_deg[order[(step + 1) % count]])
        for step in range(count)
    )
    turns = round(total / FULL_CIRCLE_DEG)
    if turns == 1:
        return "same"
    if turns == count - 1:
        return "mirrored"
    return "scrambled"


def score_global_geometry(phone_names: list[str], truth_deg: list[float], measured_deg: list[float]) -> dict:
    """Separations, sense, yaw offset and the rotation / mirror / cyclic
    permutation hypotheses for one bearing type's per-phone circular means."""
    count = len(phone_names)
    if count == 0:
        return {"phone_count": 0}
    order = sorted(range(count), key=lambda index: truth_deg[index])
    separations = []
    if count >= 2:
        for step in range(count if count > 2 else 1):
            first, second = order[step], order[(step + 1) % count]
            truth_separation = clockwise_separation_deg(truth_deg[first], truth_deg[second])
            measured_separation = clockwise_separation_deg(measured_deg[first], measured_deg[second])
            separations.append({
                "from": phone_names[first], "to": phone_names[second],
                "truth_clockwise_deg": truth_separation, "measured_clockwise_deg": measured_separation,
                "error_deg": wrap_signed_deg(measured_separation - truth_separation),
            })
    rotation = rotation_hypothesis(truth_deg, measured_deg)
    result = {
        "phone_count": count,
        "separations": separations,
        "rotation_sense": rotation_sense(truth_deg, measured_deg),
        "best_fit_yaw_offset_deg": rotation["offset_deg"],
        "per_phone_error_after_offset_deg": dict(zip(phone_names, rotation["residuals_deg"])),
        "hypotheses": {"rotation": rotation},
    }
    if count >= MIRROR_HYPOTHESIS_MINIMUM_PHONES:
        result["hypotheses"]["mirror"] = mirror_hypothesis(truth_deg, measured_deg)
        for shift in range(1, count):
            # Phone order[k] takes the measured bearing of phone order[k + shift].
            permuted = list(measured_deg)
            for step in range(count):
                permuted[order[step]] = measured_deg[order[(step + shift) % count]]
            hypothesis = rotation_hypothesis(truth_deg, permuted)
            hypothesis["assignment"] = {phone_names[order[step]]: phone_names[order[(step + shift) % count]] for step in range(count)}
            result["hypotheses"][f"cyclic_shift_{shift}"] = hypothesis
    result["best_hypothesis"] = min(result["hypotheses"], key=lambda name: result["hypotheses"][name]["rms_residual_deg"])
    return result
