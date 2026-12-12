"""Bearing-floor parity cases: one tonal bird call on a tilted planar mount.

A Sirith planar array (real corner offsets, ``tests/range_matrix_cells.py``)
mounted pitched and rolled hears a harmonic bird call; the Python SRP, MUSIC
and ESPRIT localizers solve it at several ``localization_obs_factor_bearing_floor``
values. Each solve's exact Cartesian-solver input (pair TDOAs, subspace bearing
prior, floor) is captured as a ``tdoa-solver-oracle`` case, so the Rust solver
is checked on what the Python front end really produced, floor included.

Regenerate the fixture with ``python -m tests.bearing_floor_parity_cases``.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import minimappr.core.advanced_localization as advanced_localization
from minimappr.config import Settings
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.sound_speed import speed_of_sound_mps
from tests.range_matrix_cells import PLANAR_SENSOR_OFFSETS_BODY_M

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "bearing_floor_tilted_planar_parity_cases.json"
SAMPLE_RATE_HZ = 48_000
TEMPERATURE_C = 20.0
HUMIDITY_FRACTION = 0.5
# Mount tilt (degrees): yaw, then pitch, then roll, as a planar array on an
# uneven post would sit. Tilt moves the mics out of the horizontal plane.
# Scenes: one tilted array (a coplanar array alone is always bearing-projected,
# so the floor must not move it), and two tilted arrays 8 m apart (curvature
# observed across nodes: the floor decides the refined fix's confidence).
SCENES = {
    "single_tilted_planar": {
        "arrays": {"planar-a": ((0.0, 0.0, 1.5), (35.0, 25.0, -12.0))},
        "sources_m": ((30.0, 18.0, 6.0),),
    },
    "two_tilted_planars": {
        "arrays": {
            "planar-a": ((0.0, 0.0, 1.5), (35.0, 25.0, -12.0)),
            "planar-b": ((8.0, 1.0, 1.2), (-60.0, -18.0, 9.0)),
        },
        "sources_m": ((3.0, 5.0, 3.0), (6.0, -4.0, 2.0)),
    },
}
BEARING_FLOORS = (0.0, 0.5, 1.0)
CALL_SECONDS = 0.25
CALL_START_HZ = 2_800.0
CALL_END_HZ = 3_400.0
CALL_HARMONIC_AMPLITUDES = (1.0, 0.35)
NOISE_STD_RELATIVE = 0.02
RANDOM_SEED = 23
LOCALIZER_NAMES = ("srp_phat", "music", "esprit")


def production_localizer(name: str, bearing_floor: float):
    """The localizer Settings builds (band policy, guards, floor), as in production."""
    return build_localizer_from_settings(Settings(localization_obs_factor_bearing_floor=bearing_floor)).algorithms[name]


def _rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    rotate_z = np.asarray([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    rotate_y = np.asarray([[np.cos(pitch), 0.0, np.sin(pitch)], [0.0, 1.0, 0.0], [-np.sin(pitch), 0.0, np.cos(pitch)]])
    rotate_x = np.asarray([[1.0, 0.0, 0.0], [0.0, np.cos(roll), -np.sin(roll)], [0.0, np.sin(roll), np.cos(roll)]])
    return rotate_z @ rotate_y @ rotate_x


def tilted_planar_sensors(
    arrays: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Sensor positions and sensor -> node for planar arrays at (origin, yaw/pitch/roll)."""
    sensor_positions: dict[str, np.ndarray] = {}
    sensor_node_ids: dict[str, str] = {}
    for node_id, (origin_m, yaw_pitch_roll_deg) in arrays.items():
        rotation = _rotation_matrix(*yaw_pitch_roll_deg)
        for index, offset in enumerate(PLANAR_SENSOR_OFFSETS_BODY_M):
            sensor_id = f"{node_id}:ch{index}"
            sensor_positions[sensor_id] = np.asarray(origin_m, dtype=np.float64) + rotation @ np.asarray(offset)
            sensor_node_ids[sensor_id] = node_id
    return sensor_positions, sensor_node_ids


def tonal_bird_call() -> np.ndarray:
    """A rising harmonic whistle with raised-cosine edges."""
    sample_count = int(CALL_SECONDS * SAMPLE_RATE_HZ)
    time_s = np.arange(sample_count) / SAMPLE_RATE_HZ
    instantaneous_hz = CALL_START_HZ + (CALL_END_HZ - CALL_START_HZ) * time_s / CALL_SECONDS
    phase = 2.0 * np.pi * np.cumsum(instantaneous_hz) / SAMPLE_RATE_HZ
    call = sum(amplitude * np.sin((index + 1) * phase) for index, amplitude in enumerate(CALL_HARMONIC_AMPLITUDES))
    envelope = np.sin(np.pi * time_s / CALL_SECONDS) ** 2
    return call * envelope


def _delayed(signal: np.ndarray, delay_s: float) -> np.ndarray:
    """Exact fractional delay (circular, the call is zero-padded on both sides)."""
    spectrum = np.fft.rfft(signal)
    frequencies_hz = np.fft.rfftfreq(signal.size, 1.0 / SAMPLE_RATE_HZ)
    return np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies_hz * delay_s), n=signal.size)


def sensor_windows_for_source(
    sensor_positions: dict[str, np.ndarray], source_m: tuple[float, float, float], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    sound_speed_mps = speed_of_sound_mps(temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION)
    call = tonal_bird_call()
    padding = np.zeros(call.size // 2)
    padded = np.concatenate([padding, call, padding])
    source = np.asarray(source_m, dtype=np.float64)
    nearest_distance_m = min(float(np.linalg.norm(source - position)) for position in sensor_positions.values())
    return {
        sensor_id: _delayed(padded, (float(np.linalg.norm(source - position)) - nearest_distance_m) / sound_speed_mps)
        + rng.normal(0.0, NOISE_STD_RELATIVE, padded.size)
        for sensor_id, position in sensor_positions.items()
    }


@contextmanager
def captured_solver_inputs():
    """Record every ``solve_cartesian_tdoa`` call the subspace localizers make."""
    captured: list[dict] = []
    original = advanced_localization.solve_cartesian_tdoa

    def recording(**kwargs):
        captured.append(kwargs)
        return original(**kwargs)

    advanced_localization.solve_cartesian_tdoa = recording
    try:
        yield captured
    finally:
        advanced_localization.solve_cartesian_tdoa = original


def _oracle_case(solver_kwargs: dict) -> dict:
    """The ``tdoa-solver-oracle`` input for one captured solve (its own schema)."""
    prior = solver_kwargs.get("bearing_prior")
    return {
        "kind": "cartesian",
        "sensor_positions": {key: np.asarray(value).tolist() for key, value in solver_kwargs["sensor_positions"].items()},
        "measurements": [
            {
                "sensor_a": measurement.sensor_a,
                "sensor_b": measurement.sensor_b,
                "tdoa_seconds": float(measurement.tdoa_seconds),
                "correlation_peak": float(measurement.correlation_peak),
                "weight": float(measurement.weight),
            }
            for measurement in solver_kwargs["measurements"]
        ],
        "sound_speed_mps": float(solver_kwargs["sound_speed_mps"]),
        "sample_rate_hz": int(solver_kwargs["sample_rate_hz"]),
        "interpolation_factor": int(solver_kwargs["interpolation_factor"]),
        "reference_sensor": solver_kwargs["reference_sensor"],
        "reference_tdoa_s": {key: float(value) for key, value in solver_kwargs["reference_tdoa_s"].items()},
        "bearing_prior": None
        if prior is None
        else {"direction": np.asarray(prior.direction).tolist(), "strength": float(prior.strength), "quality": float(prior.quality)},
        "bearing_constraints": [
            {
                "node_id": constraint.node_id,
                "origin_m": np.asarray(constraint.origin_m).tolist(),
                "direction": np.asarray(constraint.direction).tolist(),
                "strength": float(constraint.strength),
                "quality": float(constraint.quality),
            }
            for constraint in solver_kwargs.get("bearing_constraints") or []
        ],
        "amplitude_constraints": [
            {
                "node_a": constraint.node_a,
                "node_b": constraint.node_b,
                "origin_a_m": np.asarray(constraint.origin_a_m).tolist(),
                "origin_b_m": np.asarray(constraint.origin_b_m).tolist(),
                "measured_log_amplitude_ratio": float(constraint.measured_log_amplitude_ratio),
                "strength": float(constraint.strength),
            }
            for constraint in solver_kwargs.get("amplitude_constraints") or []
        ],
        "far_field_initial_range_m": float(solver_kwargs["far_field_initial_range_m"]),
        "radial_refinement_enabled": bool(solver_kwargs["radial_refinement_enabled"]),
        "bearing_observed_obs_floor": float(solver_kwargs["bearing_observed_obs_floor"]),
        "curvature_evidence_timing_floor_seconds": float(solver_kwargs["curvature_evidence_timing_floor_seconds"]),
        "minimum_near_field_range_apertures": float(solver_kwargs["minimum_near_field_range_apertures"]),
    }


def build_cases() -> list[dict]:
    """One case per (scene, source, localizer, floor), each with the Python localizer's output."""
    cases: list[dict] = []
    for scene_index, (scene_name, scene) in enumerate(SCENES.items()):
        sensor_positions, sensor_node_ids = tilted_planar_sensors(scene["arrays"])
        node_kwargs = {"sensor_node_ids": sensor_node_ids} if len(scene["arrays"]) > 1 else {}
        for source_index, source_m in enumerate(scene["sources_m"]):
            rng = np.random.default_rng(RANDOM_SEED + 10 * scene_index + source_index)
            windows = sensor_windows_for_source(sensor_positions, source_m, rng)
            for localizer_name in LOCALIZER_NAMES:
                for floor in BEARING_FLOORS:
                    with captured_solver_inputs() as captured:
                        result = production_localizer(localizer_name, floor).localize(
                            sensor_positions, windows, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION, **node_kwargs
                        )
                    if len(captured) != 1:
                        raise AssertionError(f"{localizer_name}: expected one Cartesian solve, got {len(captured)}")
                    cases.append(
                        {
                            "label": f"{scene_name}-source{source_index}-{localizer_name}-floor{floor}",
                            "source_m": list(source_m),
                            "localizer": localizer_name,
                            "bearing_floor": floor,
                            "solver_case": _oracle_case(captured[0]),
                            "python_confidence": float(result.confidence),
                            "python_position_m": list(result.position_m),
                            "python_range_projection_mode": result.range_projection_mode,
                        }
                    )
    return cases


if __name__ == "__main__":
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps({"cases": build_cases()}) + "\n")
    print(f"wrote {FIXTURE_PATH}")
