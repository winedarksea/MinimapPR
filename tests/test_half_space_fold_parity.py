"""The half-space fold of a planar array's solve: what the side decides, and what it must not.

The shared cases also run in Rust (``srp_phat_half_space_plane_tests.rs``), in
the site frame and in the board's own; the solves below run both engines on
the same audio.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.array_half_space_fold import half_space_fold
from minimappr.core.cartesian_tdoa import CartesianTdoaSolve
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.models import NodeOrientation
from tests.planar_mount_scene import SAMPLE_RATE_HZ, bearing_error_deg, planar_channels, planar_sensor_positions_m
from tests.rust_sidecar_binary import build_rust_sidecar_binary

pytestmark = pytest.mark.parity

FOLD_CASES = json.loads((Path(__file__).parent / "fixtures/half_space_fold_parity_cases.json").read_text())["cases"]
NODE_POSITION_M = np.array([12.0, -7.0, 3.0])
SOURCE_RANGE_M = 30.0
TEMPERATURE_C = 20.0
HUMIDITY_FRACTION = 0.5
BEARING_TOLERANCE_DEG = 12.0


def _orientation(yaw_pitch_roll_deg) -> NodeOrientation:
    yaw_deg, pitch_deg, roll_deg = yaw_pitch_roll_deg
    return NodeOrientation(yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)


def _direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    azimuth, elevation = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array(
        [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
    )


@pytest.mark.parametrize("case", FOLD_CASES, ids=lambda case: case["name"])
def test_shared_fold_cases(case: dict) -> None:
    positions = planar_sensor_positions_m(_orientation(case["yaw_pitch_roll_deg"]), origin_m=NODE_POSITION_M)
    centroid_m = positions.mean(axis=0)
    fold = half_space_fold(positions, case["half_space"])
    assert fold is not None
    solve = CartesianTdoaSolve(
        position_m=centroid_m + case["offset_m"],
        covariance_m2=np.asarray(case["covariance_m2"]),
        confidence=0.5,
        gdop=1.0,
        residual_rms_seconds=0.0,
        radial_observability=0.1,
        range_projection_mode="range_asymptotic",
    )
    expected = case["expected"]
    assert fold.rules_out_one_image(solve.position_m) is expected["half_space_applied"]
    folded = fold.fold_solve(solve)
    np.testing.assert_allclose(folded.position_m - centroid_m, expected["offset_m"], atol=1e-6)
    np.testing.assert_allclose(folded.covariance_m2, expected["covariance_m2"], atol=1e-6)


# --- Whole solves on both engines ---------------------------------------------


def _python_solve(positions, channels, half_space: str | None) -> dict:
    sensor_ids = [f"n:ch{index}" for index in range(len(positions))]
    result = build_localizer_from_settings(Settings()).localize(
        sensor_positions=dict(zip(sensor_ids, positions)),
        sensor_windows=dict(zip(sensor_ids, channels)),
        sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=TEMPERATURE_C,
        humidity_fraction=HUMIDITY_FRACTION,
        sensor_node_ids={sensor_id: "n" for sensor_id in sensor_ids},
        half_space=half_space,
    )
    return result.model_dump()


def _rust_solve(positions, channels, half_space: str | None) -> dict:
    request = {
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "sound_speed_mps": speed_of_sound_mps(temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION),
        "mic_positions_m": np.asarray(positions).tolist(),
        "channels": np.asarray(channels, dtype=float).tolist(),
        "array_index_by_channel": [0] * len(positions),
        "half_space": half_space,
    }
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "srp-oracle"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


ENGINES = {"python": _python_solve, "rust": _rust_solve}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("yaw_pitch_roll_deg", "azimuth_deg", "elevation_deg"),
    [
        ((0.0, 80.0, 0.0), 150.0, 5.0),  # mirror image at elevation 22
        ((0.0, 90.0, 0.0), 10.0, 40.0),  # wall mount: the mirror image is as high
    ],
)
def test_a_side_both_images_fit_leaves_the_bearing_openly_uncertain(
    engine, yaw_pitch_roll_deg, azimuth_deg, elevation_deg
) -> None:
    positions = planar_sensor_positions_m(_orientation(yaw_pitch_roll_deg), origin_m=(0.0, 0.0, 0.0))
    direction = _direction(azimuth_deg, elevation_deg)
    channels = planar_channels(positions, source_position_m=SOURCE_RANGE_M * direction)
    solve = ENGINES[engine]
    constrained, unconstrained = solve(positions, channels, "upper"), solve(positions, channels, None)

    assert constrained["half_space_applied"] is False
    assert constrained["position_m"] == unconstrained["position_m"]
    assert constrained["position_covariance_m2"] == unconstrained["position_covariance_m2"]
    # Either image may be the solver's pick, so the true bearing must lie inside its stated error.
    solved_m = np.asarray(constrained["position_m"])
    error_m = np.linalg.norm(solved_m) * direction - solved_m
    sigmas = math.sqrt(error_m @ np.linalg.solve(np.asarray(constrained["position_covariance_m2"]), error_m))
    assert sigmas < 3.0


@pytest.mark.parametrize("half_space", ["upper", "lower"])
@pytest.mark.parametrize(
    ("yaw_pitch_roll_deg", "azimuth_deg", "elevation_deg", "side_decides"),
    [
        ((0.0, 0.0, 0.0), 20.0, 60.0, True),
        ((0.0, 0.0, 180.0), 70.0, 55.0, True),
        ((0.0, 1.0, 0.0), 200.0, 60.0, True),
        ((0.0, 2.0, 0.0), 70.0, 55.0, True),
        ((33.0, 0.0, 160.0), 40.0, 50.0, True),
        ((0.0, 45.0, 0.0), 40.0, 50.0, True),
        ((0.0, 60.0, 0.0), 30.0, 45.0, True),
        ((0.0, 80.0, 0.0), 25.0, 10.0, True),
        ((0.0, 60.0, 0.0), 200.0, 60.0, False),
        ((0.0, 80.0, 0.0), 160.0, 40.0, False),
        ((0.0, 88.0, 0.0), 160.0, 40.0, False),
    ],
)
def test_both_engines_agree_on_whether_the_side_decides_and_on_the_image(
    yaw_pitch_roll_deg, azimuth_deg, elevation_deg, side_decides, half_space
) -> None:
    # Sources the Python solve keeps the elevation of; losing it is the solver's, not the fold's.
    direction = _direction(azimuth_deg, elevation_deg) * (1.0 if half_space == "upper" else -1.0)
    positions = planar_sensor_positions_m(_orientation(yaw_pitch_roll_deg), origin_m=(0.0, 0.0, 0.0))
    channels = planar_channels(positions, source_position_m=SOURCE_RANGE_M * direction)
    python, rust = (solve(positions, channels, half_space) for solve in ENGINES.values())

    assert (python["half_space_applied"], rust["half_space_applied"]) == (side_decides, side_decides)
    if side_decides:
        assert bearing_error_deg(python["position_m"], direction) < BEARING_TOLERANCE_DEG
        assert bearing_error_deg(rust["position_m"], direction) < BEARING_TOLERANCE_DEG
