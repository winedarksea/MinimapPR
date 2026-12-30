"""One near-ground and one elevated planar node on one site, on both engines.

The same overrides reach the Python solve through ``NodeRegistry`` and a
running Rust sidecar through the geometry push; each node's source lies on its
true side, and both engines must put it there. Changing the override moves the
running sidecar's next solves without a restart.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.node_registry import NodeRegistry
from minimappr.models import NodeOrientation, NodeSpec
from minimappr.sidecar_site_geometry import build_site_geometry_snapshot
from tests.planar_mount_scene import (
    PLANAR_OFFSETS_M,
    SAMPLE_RATE_HZ,
    bearing_error_deg,
    planar_channels,
    planar_sensor_positions_m,
)
from tests.rust_sidecar_e2e_helpers import (
    fetch_live_dsp_results,
    http_json,
    post_store_forward_ingest,
    running_rust_sidecar,
    store_forward_payload,
    wait_for_live_dsp_results,
)
from tests.site_geometry_fixtures import SITE_ORIGIN

pytestmark = pytest.mark.parity

# The mirror twin is 80+ deg off here; both engines are within a few degrees.
BEARING_TOLERANCE_DEG = 15.0
SOURCE_RANGE_M = 30.0
FRAME_SAMPLES = 1_536
# 1.2 s: a burst's first trigger may open on the silence before it; the next comes 0.8 s on.
FRAMES_PER_BURST = 38
SITE_FRAME = LocalCoordinateFrame(origin=SITE_ORIGIN, mode="geodetic")
SIDECAR_ENVIRONMENT = {
    "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS": "0.064",
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": "15.0",
    "MINIMAPPR_CLASSIFIER_RENDER_MIN_INTERVAL_SECONDS": "1000000.0",
    "MINIMAPPR_DSP_LOCALIZATION_RMS_GATE": "0.0",
    # Firmware packets declare no side; the site default is wrong for one of the two nodes.
    "MINIMAPPR_LOCALIZATION_PLANAR_HALF_SPACE": "upper",
    # The nodes stream one after the other; do not wait for the one that stopped.
    "MINIMAPPR_LOCALIZATION_COVERAGE_STALL_BUDGET_SECONDS": "0.2",
}

@dataclass(frozen=True, eq=False)
class MountedNode:
    node_id: str
    position_m: tuple[float, float, float]
    orientation: NodeOrientation
    mount_height: str
    source_direction: tuple[float, float, float]

    @property
    def sensor_positions_m(self) -> np.ndarray:
        return planar_sensor_positions_m(self.orientation, origin_m=self.position_m)

    def channels(self, sample_count: int) -> np.ndarray:
        source_m = np.asarray(self.position_m) + SOURCE_RANGE_M * np.asarray(self.source_direction)
        return planar_channels(self.sensor_positions_m, source_position_m=source_m, sample_count=sample_count)

    def firmware_node(self) -> dict:
        geo = SITE_FRAME.local_to_geo(self.position_m)
        return {
            "id": self.node_id,
            "node_type": "sirith_planar",
            "position_geo": geo.model_dump(mode="json"),
            "sensor_offsets_m": [list(offset) for offset in PLANAR_OFFSETS_M],
            "orientation": self.orientation.model_dump(),
            "capabilities": ["audio", "array_localization"],
            "metadata": {"gps": {"position_source": "gps", "signal": "fix_3d"}},
        }

    def storage_row(self, overrides: dict) -> dict:
        return {
            **self.firmware_node(),
            "position_m": list(self.position_m),
            "mobility": "stationary",
            "effective_position_filter": "kde",
            "reported_sensor_offsets_m": [list(offset) for offset in PLANAR_OFFSETS_M],
            "overrides": overrides,
        }

def _unit(x: float, y: float, z: float) -> tuple[float, float, float]:
    return tuple(np.array([x, y, z]) / np.linalg.norm([x, y, z]))

NEAR_GROUND = MountedNode("low-node", (0.0, 0.0, 0.3), NodeOrientation(), "near_ground", _unit(0.2, 0.1, 1.0))
# Under an eave: board upside down and tilted, hearing the yard below.
ELEVATED = MountedNode(
    "high-node", (40.0, 25.0, 8.0), NodeOrientation(yaw_deg=30.0, roll_deg=160.0), "elevated", _unit(0.1, -0.2, -1.0)
)

async def _python_direction(node: MountedNode, registry: NodeRegistry) -> np.ndarray:
    settings = Settings()
    positions = {
        sensor_id: position_m
        for sensor_id, position_m in (await registry.sensor_positions()).items()
        if sensor_id.startswith(f"{node.node_id}:")
    }
    sensor_ids = sorted(positions)
    result = build_localizer_from_settings(settings).localize(
        sensor_positions={sensor_id: np.asarray(positions[sensor_id]) for sensor_id in sensor_ids},
        sensor_windows=dict(zip(sensor_ids, node.channels(4_096))),
        sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=20.0,
        humidity_fraction=0.5,
        sensor_node_ids={sensor_id: node.node_id for sensor_id in sensor_ids},
        half_space=await registry.node_half_space(node.node_id, settings.localization_planar_half_space),
    )
    return np.asarray(result.position_m) - np.asarray(node.position_m)

@pytest.mark.parametrize("node", [NEAR_GROUND, ELEVATED], ids=lambda node: node.mount_height)
async def test_python_solves_each_node_to_its_own_side(node: MountedNode) -> None:
    registry = NodeRegistry(coordinate_frame=SITE_FRAME)
    for site_node in (NEAR_GROUND, ELEVATED):
        await registry.upsert(NodeSpec.model_validate({**site_node.firmware_node(), "position_m": site_node.position_m}), last_seen_ns=1)
        await registry.set_overrides(site_node.node_id, {"mount_height": site_node.mount_height})
    assert bearing_error_deg(await _python_direction(node, registry), node.source_direction) < BEARING_TOLERANCE_DEG

class _LiveSite:
    """The running sidecar, its geometry revision and its packet clock."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.revision = 0
        self.next_frame_ns = time.time_ns()
        self.sequence = 0

    def push(self, overrides_by_node: dict[MountedNode, dict]) -> None:
        self.revision += 1
        snapshot = build_site_geometry_snapshot(
            node_rows=[node.storage_row(overrides) for node, overrides in overrides_by_node.items()],
            estimator_states_by_node_id={},
            coordinate_frame=SITE_FRAME,
        )
        acknowledgement = http_json(
            self.port,
            "/api/v1/dsp/geometry",
            method="POST",
            body=json.dumps(snapshot.to_push_body(self.revision)).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert acknowledgement["applied_geometry_push_revision"] == self.revision

    def solve(self, node: MountedNode) -> dict:
        """Stream one burst of ``node``'s audio; its newest localization under this revision."""
        solves: list[dict] = []

        def collect_solves(payloads: list[dict]) -> bool:
            solves.extend(
                payload["localization"]
                for payload in payloads
                if payload.get("manifest_type") == "localization_result"
                and isinstance(payload.get("localization"), dict)
                and payload["localization"].get("position_m")
                and self._is_solve_of(payload["localization"], node)
            )
            return bool(solves)

        channels = node.channels(FRAMES_PER_BURST * FRAME_SAMPLES)
        for index in range(FRAMES_PER_BURST):
            payload = store_forward_payload(
                node_id=node.node_id,
                node_type="sirith_planar",
                sensor_offsets_m=[],
                channels=channels[:, index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES],
                start_time_ns=self.next_frame_ns,
                sequence=self.sequence + 1,
                cluster_id="unused",
                cluster_sensor_positions={},
                sample_rate_hz=SAMPLE_RATE_HZ,
            )
            payload["node"] = node.firmware_node()
            frame = payload["buffered_frames"][0]["frame"]
            frame["start_sample_index"] = self.sequence * FRAME_SAMPLES
            frame["end_sample_index"] = (self.sequence + 1) * FRAME_SAMPLES
            post_store_forward_ingest(self.port, payload)
            # The results ring is short; read it as it fills.
            collect_solves(fetch_live_dsp_results(self.port))
            self.sequence += 1
            self.next_frame_ns += FRAME_SAMPLES * 1_000_000_000 // SAMPLE_RATE_HZ
        wait_for_live_dsp_results(self.port, predicate=collect_solves, description=f"a solve of {node.node_id}")
        return solves[-1]

    def _is_solve_of(self, localization: dict, node: MountedNode) -> bool:
        provenance = localization.get("solve_provenance") or {}
        return (
            provenance.get("geometry_push_revision") == self.revision
            and provenance.get("reporting_node_id") == node.node_id
            and len(provenance["active_sensor_indices"]) == len(PLANAR_OFFSETS_M)
        )

def _sidecar_direction(localization: dict, node: MountedNode) -> np.ndarray:
    assert localization["half_space_applied"] is True
    return np.asarray(localization["position_m"]) - np.asarray(node.position_m)

@pytest.mark.load_sensitive  # waits on live processes for a limited time
def test_running_sidecar_solves_each_node_to_its_own_side_and_follows_a_change(tmp_path: Path) -> None:
    placed = {node: {"mount_height": node.mount_height} for node in (NEAR_GROUND, ELEVATED)}
    swapped = {NEAR_GROUND: {"mount_height": "elevated"}, ELEVATED: {"mount_height": "near_ground"}}
    site_default_is_up = {NEAR_GROUND: {}, ELEVATED: {}}
    with running_rust_sidecar(tmp_path, extra_env=SIDECAR_ENVIRONMENT) as (port, _):
        site = _LiveSite(port)
        for node in placed:
            site.push(placed)
            solved = _sidecar_direction(site.solve(node), node)
            assert bearing_error_deg(solved, node.source_direction) < BEARING_TOLERANCE_DEG, node.node_id
            # The same sidecar process follows each later change of the setting.
            site.push(swapped)
            assert _sidecar_direction(site.solve(node), node)[2] * node.source_direction[2] < 0.0, node.node_id
            site.push(site_default_is_up)
            assert _sidecar_direction(site.solve(node), node)[2] > 0.0, node.node_id
