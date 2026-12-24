"""Per-node placement of a planar array (``NodeOverrides.mount_height``).

``near_ground`` = sound comes from above, ``elevated`` = from below, both in
world terms whatever the mount's tilt. Precedence: this setting, then the
``half_space`` the node declares, then the site default. The Rust side of the
same rule: ``dsp_node_array_geometry_gate.rs``; both engines on one site:
``test_node_mount_height_engine_parity.py``.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.node_registry import NodeRegistry
from minimappr.models import GeoPoint, NodeOrientation, NodeOverrides, NodeSpec, NodeType
from minimappr.sidecar_site_geometry import build_site_geometry_snapshot
from minimappr.spatial_audio.geometry import orientation_rotation_matrix
from tests.planar_mount_scene import (
    PLANAR_OFFSETS_M,
    SAMPLE_RATE_HZ,
    bearing_error_deg,
    planar_channels,
    planar_sensor_positions_m,
)
from tests.site_geometry_fixtures import SITE_ORIGIN, node_row

FRAME = LocalCoordinateFrame(origin=GeoPoint(lat=45.0, lon=-93.0, alt_m=0.0), mode="flat")
# One tolerance for a 5 cm array's bearing; its mirror twin is 60+ deg off in every scene here.
BEARING_TOLERANCE_DEG = 10.0


def _spec(node_type: NodeType = NodeType.SIRITH_PLANAR, *, half_space: str | None = None, **fields) -> NodeSpec:
    offsets = {
        NodeType.SIRITH_PLANAR: PLANAR_OFFSETS_M,
        NodeType.SIRITH_TETRA: [(0.0, 0.05, 0.0), (0.0433, 0.025, 0.0), (0.0, 0.0, 0.0), (0.02165, 0.025, 0.04082)],
    }.get(node_type, [(0.0, 0.0, 0.0)])
    return NodeSpec(
        id="n", node_type=node_type, position_m=(1.0, 2.0, 1.5), sensor_offsets_m=offsets, half_space=half_space, **fields
    )


async def _registry_half_space(spec: NodeSpec, override: dict | None, planar_default: str) -> str | None:
    registry = NodeRegistry(coordinate_frame=FRAME)
    if override is not None:
        await registry.set_overrides("n", override)
    await registry.upsert(spec, last_seen_ns=1)
    return await registry.node_half_space("n", planar_default)


@pytest.mark.parametrize("planar_default", ["upper", "lower", "none"])
@pytest.mark.parametrize("declared", [None, "upper", "lower", "none"])
@pytest.mark.parametrize(("mount_height", "expected"), [("near_ground", "upper"), ("elevated", "lower")])
async def test_the_setting_wins_over_declared_and_default(planar_default, declared, mount_height, expected) -> None:
    spec = _spec(half_space=declared)
    assert await _registry_half_space(spec, {"mount_height": mount_height}, planar_default) == expected
    # Without the setting: declared, else the default.
    assert await _registry_half_space(spec, None, planar_default) == (declared or planar_default)


@pytest.mark.parametrize("declared", [None, "upper"])
async def test_setting_and_clearing_reach_a_registered_node_without_its_next_frame(declared) -> None:
    registry = NodeRegistry(coordinate_frame=FRAME)
    await registry.upsert(_spec(half_space=declared), last_seen_ns=1)
    await registry.set_overrides("n", {"mount_height": "elevated"})
    assert await registry.node_half_space("n", "upper") == "lower"
    await registry.set_overrides("n", {"mount_height": None})
    assert await registry.node_half_space("n", "upper") == "upper"


@pytest.mark.parametrize("node_type", [NodeType.SIRITH_TETRA, NodeType.POINT, NodeType.ARRAY])
@pytest.mark.parametrize("declared", [None, "lower"])
async def test_nodes_that_are_not_planar_ignore_the_setting(node_type, declared) -> None:
    spec = _spec(node_type, half_space=declared)
    assert await _registry_half_space(spec, {"mount_height": "near_ground"}, "upper") == (declared or "none")


def test_only_the_two_placements_or_unset_are_accepted() -> None:
    assert NodeOverrides().mount_height is None
    with pytest.raises(ValidationError):
        NodeOverrides(mount_height="ceiling")


# --- What reaches the sidecar -------------------------------------------------


def _snapshot(node_type: str = "sirith_planar", **row_kwargs):
    row = {**node_row("n", **row_kwargs), "node_type": node_type}
    return build_site_geometry_snapshot(
        node_rows=[row],
        estimator_states_by_node_id={},
        coordinate_frame=LocalCoordinateFrame(origin=SITE_ORIGIN, mode="flat"),
    )


@pytest.mark.parametrize("other_overrides", [{}, {"position_m": [1.0, 2.0, 3.0]}, {"orientation": {"yaw_deg": 20.0}}])
def test_push_carries_the_setting_and_a_change_of_it_alone_is_pushed(other_overrides) -> None:
    unset = _snapshot(overrides=other_overrides)
    near_ground = _snapshot(overrides={**other_overrides, "mount_height": "near_ground"})
    elevated = _snapshot(overrides={**other_overrides, "mount_height": "elevated"})

    assert near_ground.to_push_body(1)["node_placements"]["n"]["mount_height"] == "near_ground"
    assert "mount_height" not in json.dumps(unset.to_push_body(1))
    for changed, previous in ((near_ground, unset), (elevated, near_ground), (unset, elevated)):
        assert changed.differs_beyond_estimate_drift(previous, estimate_move_threshold_m=1.0)
    assert not elevated.differs_beyond_estimate_drift(elevated, estimate_move_threshold_m=1.0)


def test_a_setting_only_entry_leaves_position_and_orientation_to_the_node() -> None:
    entry = _snapshot(overrides={"mount_height": "elevated"}).to_push_body(1)["node_placements"]["n"]
    assert entry == {
        "placement_source": "operator_override",
        "mount_height": "elevated",
        # What a sidecar built before the key existed accepts such an entry by.
        "sensor_polarity": [1],
    }


@pytest.mark.parametrize("node_type", ["sirith_tetra", "point"])
def test_push_of_a_node_that_is_not_planar_is_unchanged_by_the_setting(node_type) -> None:
    overrides = {"position_m": [1.0, 2.0, 3.0]}
    plain = _snapshot(node_type, overrides=overrides)
    with_setting = _snapshot(node_type, overrides={**overrides, "mount_height": "elevated"})
    assert with_setting.to_push_body(1) == plain.to_push_body(1)


# --- What the Python solve does with it, through the default localizer --------


def _solve(orientation: NodeOrientation, direction, half_space: str | None):
    positions = planar_sensor_positions_m(orientation, origin_m=(0.0, 0.0, 0.0))
    channels = planar_channels(positions, source_position_m=np.asarray(direction) * 30.0)
    sensor_ids = [f"n:ch{index}" for index in range(len(positions))]
    return build_localizer_from_settings(Settings()).localize(
        sensor_positions=dict(zip(sensor_ids, positions)),
        sensor_windows=dict(zip(sensor_ids, channels)),
        sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=20.0,
        humidity_fraction=0.5,
        sensor_node_ids={sensor_id: "n" for sensor_id in sensor_ids},
        half_space=half_space,
    )


@pytest.mark.parametrize(
    "orientation",
    [
        NodeOrientation(),
        NodeOrientation(yaw_deg=70.0),
        NodeOrientation(roll_deg=180.0),  # board mounted upside down
        NodeOrientation(yaw_deg=30.0, pitch_deg=25.0),
        NodeOrientation(roll_deg=155.0),
        NodeOrientation(pitch_deg=60.0),
        NodeOrientation(pitch_deg=80.0),
    ],
    ids=["level", "yawed", "upside_down", "tilted", "upside_down_tilted", "steep", "nearly_vertical"],
)
@pytest.mark.parametrize("half_space", ["upper", "lower"])
def test_default_localizer_solves_to_the_world_side_whatever_the_tilt(orientation, half_space) -> None:
    # Near the board's normal: a source closer to its plane can lose its elevation
    # to the unconstrained solve, on any side, which no half-space can restore.
    board_normal = orientation_rotation_matrix(orientation)[:, 2]
    upward_normal = board_normal * math.copysign(1.0, board_normal[2])
    direction = (upward_normal + [0.15, 0.1, 0.0]) * (1.0 if half_space == "upper" else -1.0)
    direction /= np.linalg.norm(direction)

    result = _solve(orientation, direction, half_space)

    assert result.half_space_applied is True
    assert bearing_error_deg(result.position_m, direction) < BEARING_TOLERANCE_DEG


def test_a_wall_mounted_board_solves_as_if_unconstrained() -> None:
    wall = NodeOrientation(pitch_deg=90.0)
    direction = np.array([math.cos(math.radians(20.0)), 0.0, -math.sin(math.radians(20.0))])
    constrained = _solve(wall, direction, "upper")
    unconstrained = _solve(wall, direction, None)
    assert constrained.half_space_applied is False
    assert constrained.position_m == unconstrained.position_m
    assert constrained.position_covariance_m2 == unconstrained.position_covariance_m2
