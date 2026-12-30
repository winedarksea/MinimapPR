"""SRP/MUSIC/ESPRIT honour ``localization_obs_factor_bearing_floor``, and the
Rust Cartesian solver applies it identically on the same front-end output.

Cases: ``tests/bearing_floor_parity_cases.py`` (a tonal bird call on tilted
planar mounts with real mic offsets), fixture
``tests/fixtures/bearing_floor_tilted_planar_parity_cases.json``.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.localization_dispatch import build_localizer_from_settings
from tests.bearing_floor_parity_cases import FIXTURE_PATH, build_cases
from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available
from tests.tdoa_solver_parity_cases import run_python_case

pytestmark = pytest.mark.parity

RELATIVE_TOLERANCE = 1.0e-5
# Confidence is on [0, 1]; at floor 0 a refined fix's factor is an eigenvalue
# ratio (~1e-3 here) whose last digits differ between the two LAPACKs.
CONFIDENCE_ABSOLUTE_TOLERANCE = 1.0e-6
# Unit-vector components (~0.06 deg) for a projected bearing's direction.
BEARING_DIRECTION_TOLERANCE = 1.0e-3
# Fresh Python localizer runs vs the recorded fixture: same code, same inputs, but
# BLAS builds alone move a subspace confidence by up to 3e-6.
FIXTURE_REPRODUCTION_TOLERANCE = 1.0e-5


def _fixture_cases() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text())["cases"]


def _cases_by_scene_source_localizer(cases: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for case in cases:
        grouped.setdefault(case["label"].rsplit("-floor", 1)[0], []).append(case)
    return grouped


def test_python_localizers_reproduce_the_fixture() -> None:
    fresh = build_cases()
    recorded = _fixture_cases()
    assert [case["label"] for case in fresh] == [case["label"] for case in recorded]
    for fresh_case, recorded_case in zip(fresh, recorded):
        np.testing.assert_allclose(
            fresh_case["python_confidence"],
            recorded_case["python_confidence"],
            rtol=FIXTURE_REPRODUCTION_TOLERANCE,
            err_msg=fresh_case["label"],
        )
        assert fresh_case["python_range_projection_mode"] == recorded_case["python_range_projection_mode"]


def test_every_subspace_localizer_honours_the_bearing_floor() -> None:
    for label, group in _cases_by_scene_source_localizer(_fixture_cases()).items():
        group = sorted(group, key=lambda case: case["bearing_floor"])
        assert [case["solver_case"]["bearing_observed_obs_floor"] for case in group] == [
            case["bearing_floor"] for case in group
        ], label
        confidences = [case["python_confidence"] for case in group]
        modes = {case["python_range_projection_mode"] for case in group}
        if modes == {"range_refined"}:
            # Curvature observed across two arrays: the floor (a max with the
            # observability factor) lifts a refined fix's crushed factor.
            assert all(low <= high for low, high in zip(confidences, confidences[1:])), (label, confidences)
            assert confidences[0] < confidences[-1], (label, confidences)
        else:
            # A lone coplanar array is a bearing cone (range_asymptotic since C7),
            # whose factor is 1 regardless of the floor.
            assert modes == {"range_asymptotic"}, (label, modes)
            assert max(confidences) - min(confidences) < FIXTURE_REPRODUCTION_TOLERANCE, (label, confidences)


@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_settings_floor_reaches_srp_music_and_esprit(floor: float) -> None:
    dispatcher = build_localizer_from_settings(Settings(localization_obs_factor_bearing_floor=floor))
    for name in ("gcc_phat", "srp_phat", "music", "esprit"):
        assert dispatcher.algorithms[name].bearing_observed_obs_floor == floor, name


@pytest.mark.skipif(not cargo_is_available(), reason="cargo toolchain required to build the Rust sidecar oracle")
def test_rust_solver_matches_python_on_the_bearing_floor_cases() -> None:
    cases = _fixture_cases()
    solver_cases = [case["solver_case"] for case in cases]
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "tdoa-solver-oracle"],
        input=json.dumps({"cases": solver_cases}),
        capture_output=True,
        text=True,
        check=True,
    )
    rust_results = json.loads(completed.stdout)["results"]
    assert len(rust_results) == len(cases)
    for case, solver_case, rust in zip(cases, solver_cases, rust_results):
        label = case["label"]
        assert "error" not in rust and "rejection" not in rust, (label, rust)
        python = run_python_case(solver_case)
        # The localizer's own output is the solver's (no post-solve rewrite here).
        np.testing.assert_allclose(python["confidence"], case["python_confidence"], rtol=RELATIVE_TOLERANCE, err_msg=label)
        assert rust["range_projection_mode"] == python["range_projection_mode"], label
        np.testing.assert_allclose(
            rust["confidence"], python["confidence"], rtol=RELATIVE_TOLERANCE, atol=CONFIDENCE_ABSOLUTE_TOLERANCE,
            err_msg=label,
        )
        if python["range_projection_mode"] == "range_refined":
            position_scale = float(np.max(np.abs(python["position_m"])))
            np.testing.assert_allclose(
                rust["position_m"], python["position_m"], rtol=RELATIVE_TOLERANCE,
                atol=RELATIVE_TOLERANCE * position_scale, err_msg=label,
            )
        else:
            # A projected bearing's range is where an unbounded radial search
            # stopped (the oracle has no far-field cap); only its direction is
            # the solve's claim.
            centroid_m = np.mean(np.asarray(list(solver_case["sensor_positions"].values())), axis=0)
            np.testing.assert_allclose(
                _unit(np.asarray(rust["position_m"]) - centroid_m),
                _unit(np.asarray(python["position_m"]) - centroid_m),
                atol=BEARING_DIRECTION_TOLERANCE,
                err_msg=label,
            )


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)
