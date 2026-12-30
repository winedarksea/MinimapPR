"""Parity: Rust site geometry (localization overhaul R2) vs the Python reference.

The Rust side runs through the sidecar's hidden ``site-geometry-oracle``; the
expected values are computed live from:

- ``minimappr.core.geo.LocalCoordinateFrame`` (``flat`` and ``geodetic`` modes)
  for ``minimappr_core::site_frame_projection`` and for the positions the
  sidecar's ``SiteGeometryState`` hands to solves (pushed frame and automatic
  first-GPS-fix frame);
- ``minimappr.spatial_audio.geometry.orientation_rotation_matrix`` for
  ``minimappr_core::sensor_world_position`` (world = node + R @ body offset,
  R carried on the wire as a body -> world quaternion ``[w, x, y, z]``).

Tolerances are the contract budget, not the achieved agreement (nanometres:
both sides evaluate the same f64 expressions): 1 mm within 5 km of the origin,
1 cm out to 50 km; rotations 1e-12.
"""

from __future__ import annotations

import json
import math
import subprocess

import numpy as np
import pytest

from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.sensor_world_position import body_to_world_quaternion_wxyz
from minimappr.models import GeoPoint, NodeOrientation
from minimappr.sidecar_site_geometry import build_site_geometry_snapshot
from minimappr.spatial_audio.geometry import orientation_rotation_matrix
from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(not cargo_is_available(), reason="cargo is required to build the Rust sidecar oracle"),
]

NEAR_RANGE_M = 5_000.0
NEAR_TOLERANCE_M = 1.0e-3
FAR_RANGE_M = 50_000.0
FAR_TOLERANCE_M = 1.0e-2
ROTATION_TOLERANCE = 1.0e-12
PROJECTION_MODE_BY_WIRE_NAME = {"flat_wgs84_series": "flat", "geodetic_ecef_enu": "geodetic"}
SITE_ORIGINS = [
    GeoPoint(lat=45.0, lon=-93.0, alt_m=250.0),
    GeoPoint(lat=-33.86, lon=151.21, alt_m=40.0),
    GeoPoint(lat=64.13, lon=-21.9, alt_m=15.0),
    GeoPoint(lat=0.5, lon=10.0, alt_m=-20.0),
]
RANDOM_SEED = 20261124


def _run_oracle(cases: list[dict]) -> list[dict]:
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "site-geometry-oracle"],
        input=json.dumps({"cases": cases}),
        capture_output=True,
        text=True,
        check=True,
    )
    results = json.loads(completed.stdout)["results"]
    assert len(results) == len(cases)
    return results


def _origin_json(origin: GeoPoint) -> dict:
    return {"lat": origin.lat, "lon": origin.lon, "alt_m": origin.alt_m}


def _local_points_m(rng: np.random.Generator, max_horizontal_m: float, count: int) -> np.ndarray:
    horizontal = rng.uniform(-max_horizontal_m, max_horizontal_m, size=(count, 2))
    vertical = rng.uniform(-100.0, 300.0, size=(count, 1))
    return np.hstack([horizontal, vertical])


def _geodetic_points(origin: GeoPoint, local_points_m: np.ndarray) -> list[list[float]]:
    # Generated through the flat inverse only to spread points around the
    # origin; both projections are then compared on the same geodetic input.
    frame = LocalCoordinateFrame(origin=origin, mode="flat")
    points = [frame.local_to_geo(tuple(point)) for point in local_points_m]
    return [[point.lat, point.lon, point.alt_m] for point in points]


@pytest.mark.parametrize("wire_projection", sorted(PROJECTION_MODE_BY_WIRE_NAME))
def test_projection_matches_local_coordinate_frame(wire_projection: str) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    cases, expected, tolerances = [], [], []
    for origin in SITE_ORIGINS:
        frame = LocalCoordinateFrame(origin=origin, mode=PROJECTION_MODE_BY_WIRE_NAME[wire_projection])
        for max_range_m, tolerance_m in ((NEAR_RANGE_M, NEAR_TOLERANCE_M), (FAR_RANGE_M, FAR_TOLERANCE_M)):
            points = _geodetic_points(origin, _local_points_m(rng, max_range_m, count=64))
            cases.append({"kind": "projection", "origin": _origin_json(origin), "projection": wire_projection, "points": points})
            expected.append([frame.geo_to_local(GeoPoint(lat=lat, lon=lon, alt_m=alt)) for lat, lon, alt in points])
            tolerances.append(tolerance_m)

    for case, result, python_enu, tolerance_m in zip(cases, _run_oracle(cases), expected, tolerances):
        error_m = np.abs(np.asarray(result["enu_m"]) - np.asarray(python_enu)).max()
        assert error_m <= tolerance_m, f"{wire_projection} at {case['origin']}: max error {error_m:.3e} m"


def _python_matrix_from_quaternion(quaternion_wxyz: list[float]) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion_wxyz) / np.linalg.norm(quaternion_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_sensor_world_position_follows_orientation_rotation_matrix() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    orientations = [None, NodeOrientation(yaw_deg=90.0), NodeOrientation(yaw_deg=-135.0, pitch_deg=10.0, roll_deg=-5.0)]
    orientations += [
        NodeOrientation(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
        for yaw, pitch, roll in zip(rng.uniform(-360, 360, 16), rng.uniform(-90, 90, 16), rng.uniform(-180, 180, 16))
    ]
    cases = []
    for orientation in orientations:
        case = {
            "kind": "sensor_world_position",
            "node_position_m": rng.uniform(-500.0, 500.0, 3).tolist(),
            "body_offsets_m": rng.uniform(-0.1, 0.1, (5, 3)).tolist(),
        }
        if orientation is not None:
            case["orientation"] = orientation.model_dump()
        cases.append(case)

    for orientation, case, result in zip(orientations, cases, _run_oracle(cases)):
        rotation = orientation_rotation_matrix(orientation)
        expected = np.asarray(case["node_position_m"]) + np.asarray(case["body_offsets_m"]) @ rotation.T
        np.testing.assert_allclose(result["world_positions_m"], expected, rtol=0.0, atol=ROTATION_TOLERANCE * 1e3)
        if orientation is None:
            assert result["body_to_world_quaternion_wxyz"] is None
            continue
        np.testing.assert_allclose(
            _python_matrix_from_quaternion(result["body_to_world_quaternion_wxyz"]), rotation, rtol=0.0, atol=ROTATION_TOLERANCE
        )

    pure_yaw = cases[1]
    half_yaw = math.radians(90.0) / 2.0
    np.testing.assert_allclose(
        _run_oracle([pure_yaw])[0]["body_to_world_quaternion_wxyz"],
        [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)],
        rtol=0.0,
        atol=ROTATION_TOLERANCE,
    )


def _fix(point: GeoPoint, position_source: str = "reported_gps") -> dict:
    return {"lat": point.lat, "lon": point.lon, "alt_m": point.alt_m, "position_source": position_source}


def test_resolved_placements_match_python_frames() -> None:
    origin = SITE_ORIGINS[0]
    flat_frame = LocalCoordinateFrame(origin=origin, mode="flat")
    gps_b = flat_frame.local_to_geo((1_800.0, -950.0, 6.0))
    gps_a = flat_frame.local_to_geo((-40.0, 25.0, 1.0))
    static_c = flat_frame.local_to_geo((6.0, 0.0, 2.0))
    push = {
        "site_frame_id": "parity-site",
        "geometry_push_revision": 4,
        "site_origin": _origin_json(origin),
        "projection": "geodetic_ecef_enu",
        "node_placements": {
            "a": {"position_m": [1.0, 2.0, 1.5], "position_std_m": 0.05, "placement_source": "operator_override"},
        },
    }
    nodes = [
        {"node_id": "a", "fix": _fix(gps_a)},
        {"node_id": "b", "fix": _fix(gps_b)},
        {"node_id": "c", "fix": _fix(static_c, "fallback_static")},
        {"node_id": "d"},
    ]
    pushed, automatic = _run_oracle(
        [
            {"kind": "resolve_placements", "push": push, "nodes": nodes},
            # No push: b is the first trusted fix, so it anchors the flat automatic frame.
            {"kind": "resolve_placements", "nodes": nodes[1:]},
        ]
    )

    geodetic_frame = LocalCoordinateFrame(origin=origin, mode="geodetic")
    assert pushed["coordinate_frame"] == {
        "frame_id": "parity-site",
        "kind": "site_enu",
        "origin": _origin_json(origin),
        "projection": "geodetic_ecef_enu",
    }
    placed_a, gps_placed_b, untrusted_c, untrusted_d = pushed["resolutions"]
    assert placed_a == {"position_m": [1.0, 2.0, 1.5], "position_source": "operator_override"}
    assert gps_placed_b["position_source"] == "reported_gps"
    np.testing.assert_allclose(gps_placed_b["position_m"], geodetic_frame.geo_to_local(gps_b), rtol=0.0, atol=NEAR_TOLERANCE_M)
    assert untrusted_c == untrusted_d == {"untrusted_reason": "node_position_untrusted_no_override"}

    assert automatic["coordinate_frame"]["kind"] == "sidecar_automatic_enu"
    assert automatic["coordinate_frame"]["frame_id"] is None
    assert automatic["coordinate_frame"]["projection"] == "flat_wgs84_series"
    automatic_frame = LocalCoordinateFrame(origin=gps_b, mode="flat")
    np.testing.assert_allclose(automatic["resolutions"][0]["position_m"], [0.0, 0.0, 0.0], rtol=0.0, atol=NEAR_TOLERANCE_M)
    assert automatic["resolutions"][1] == {"untrusted_reason": "node_position_untrusted_no_override"}
    np.testing.assert_allclose(
        automatic_frame.geo_to_local(gps_b), automatic["resolutions"][0]["position_m"], rtol=0.0, atol=NEAR_TOLERANCE_M
    )


def test_python_orientation_only_placement_keeps_gps_position_and_pins_rotation_in_rust() -> None:
    """P3's orientation-only entry (operator yaw on an automatically positioned
    node) resolves in Rust to the node's GPS in the site frame plus the
    operator's rotation, never the packet's."""
    origin = SITE_ORIGINS[0]
    flat_frame = LocalCoordinateFrame(origin=origin, mode="flat")
    operator_orientation = NodeOrientation(yaw_deg=35.0)
    snapshot = build_site_geometry_snapshot(
        node_rows=[
            {
                "id": "planar",
                "position_m": [0.0, 0.0, 0.0],
                "mobility": "stationary",
                "effective_position_filter": "kde",
                "orientation": operator_orientation.model_dump(mode="json"),
                "overrides": {"orientation": operator_orientation.model_dump(mode="json")},
            }
        ],
        estimator_states_by_node_id={},
        coordinate_frame=flat_frame,
    )
    gps = flat_frame.local_to_geo((37.0, -22.0, 1.5))
    fix = _fix(gps)
    (resolved,) = _run_oracle(
        [{"kind": "resolve_placements", "push": snapshot.to_push_body(1), "nodes": [{"node_id": "planar", "fix": fix}]}]
    )
    (placed,) = resolved["resolutions"]
    assert placed["position_source"] == "reported_gps"
    np.testing.assert_allclose(placed["position_m"], flat_frame.geo_to_local(gps), rtol=0.0, atol=NEAR_TOLERANCE_M)
    np.testing.assert_allclose(
        placed["body_to_world_quaternion_wxyz"],
        body_to_world_quaternion_wxyz(operator_orientation),
        rtol=0.0,
        atol=ROTATION_TOLERANCE,
    )


_TETRA_REPORTED_OFFSETS_M = [[0.025, 0.025, 0.025], [0.025, -0.025, -0.025], [-0.025, 0.025, -0.025], [-0.025, -0.025, 0.025]]


def _array_override_row(overrides: dict) -> dict:
    return {
        "id": "tetra",
        "position_m": [0.0, 0.0, 0.0],
        "mobility": "stationary",
        "effective_position_filter": "kde",
        "orientation": {},
        "reported_sensor_offsets_m": _TETRA_REPORTED_OFFSETS_M,
        "overrides": overrides,
    }


def test_operator_offsets_and_polarity_reach_the_rust_array_geometry() -> None:
    """``overrides.sensor_offsets_m`` / ``sensor_polarity`` ride the push and
    the sidecar applies them at the reported channel count only; the node
    keeps its GPS position (no position override)."""
    origin = SITE_ORIGINS[0]
    flat_frame = LocalCoordinateFrame(origin=origin, mode="flat")
    measured_offsets = [_TETRA_REPORTED_OFFSETS_M[index] for index in (1, 0, 3, 2)]
    snapshot = build_site_geometry_snapshot(
        node_rows=[_array_override_row({"sensor_offsets_m": measured_offsets, "sensor_polarity": [1, 1, -1, 1]})],
        estimator_states_by_node_id={},
        coordinate_frame=flat_frame,
    )
    gps = flat_frame.local_to_geo((5.0, 6.0, 0.0))
    nodes = [{"node_id": "tetra", "fix": _fix(gps), "channel_count": count} for count in (4, 3)]
    (resolved,) = _run_oracle([{"kind": "resolve_placements", "push": snapshot.to_push_body(1), "nodes": nodes}])
    four_channel, three_channel = resolved["resolutions"]
    assert four_channel["position_source"] == "reported_gps"
    np.testing.assert_allclose(four_channel["position_m"], flat_frame.geo_to_local(gps), rtol=0.0, atol=NEAR_TOLERANCE_M)
    assert four_channel["array_overrides"] == {"sensor_offsets_m": measured_offsets, "sensor_polarity": [1, 1, -1, 1]}
    assert three_channel["array_overrides"] == {"sensor_offsets_m": None, "sensor_polarity": None}


def test_node_without_array_overrides_pushes_an_unchanged_entry() -> None:
    flat_frame = LocalCoordinateFrame(origin=SITE_ORIGINS[0], mode="flat")
    orientation = NodeOrientation(yaw_deg=35.0).model_dump(mode="json")
    rows = [
        _array_override_row({"orientation": orientation}),
        # A no-op (all +1) polarity and a mismatched offset count push nothing either.
        _array_override_row({"orientation": orientation, "sensor_polarity": [1, 1, 1, 1], "sensor_offsets_m": [[0.0, 0.0, 0.0]]}),
    ]
    bodies = [
        json.dumps(
            build_site_geometry_snapshot(
                node_rows=[{**row, "orientation": orientation}], estimator_states_by_node_id={}, coordinate_frame=flat_frame
            ).to_push_body(1),
            sort_keys=True,
        )
        for row in rows
    ]
    assert bodies[0] == bodies[1]
    assert "sensor_offsets_m" not in bodies[0] and "sensor_polarity" not in bodies[0]
    empty = build_site_geometry_snapshot(
        node_rows=[_array_override_row({"sensor_polarity": [1, 1, 1, 1]})],
        estimator_states_by_node_id={},
        coordinate_frame=flat_frame,
    )
    assert dict(empty.node_placements) == {}


def test_pushed_temperature_overrides_resolve_identically_in_rust() -> None:
    """Python's push carries ``NodeOverrides.temperature_c``; Rust's per-solve
    rule over it matches ``core/node_temperature_override.py`` (temperature-only
    nodes included: the override is independent of placement)."""
    from minimappr.core.node_temperature_override import solve_temperature_override_c

    overrides_by_node = {"indoor": {"temperature_c": 21.3}, "attic": {"temperature_c": 31.7, "position_m": [1.0, 0.0, 3.0]}}
    snapshot = build_site_geometry_snapshot(
        node_rows=[
            {"id": node_id, "position_m": [0.0, 0.0, 0.0], "mobility": "stationary",
             "effective_position_filter": "kde", "orientation": {}, "overrides": overrides}
            for node_id, overrides in {**overrides_by_node, "outdoor": {}}.items()
        ],
        estimator_states_by_node_id={},
        coordinate_frame=LocalCoordinateFrame(origin=SITE_ORIGINS[0], mode="flat"),
    )
    push = snapshot.to_push_body(1)
    assert push["node_temperature_overrides_c"] == {"attic": 31.7, "indoor": 21.3}
    solves = [["indoor", "indoor"], ["indoor", "attic", "attic"], ["indoor", "outdoor"], ["outdoor"]]

    (result,) = _run_oracle([{"kind": "solve_temperature_override", "push": push, "solves": solves}])

    temperatures = {node_id: overrides["temperature_c"] for node_id, overrides in overrides_by_node.items()}
    for node_ids, rust_temperature_c in zip(solves, result["temperature_overrides_c"]):
        sensor_ids = [f"{node_id}:ch{index}" for index, node_id in enumerate(node_ids)]
        python = solve_temperature_override_c(sensor_ids, dict(zip(sensor_ids, node_ids)), temperatures)
        assert rust_temperature_c == (None if python is None else python[0])
    assert result["temperature_overrides_c"][0] == 21.3
    assert result["temperature_overrides_c"][2] is None
