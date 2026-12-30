"""Give a full-app replay the node state the live server had stored.

A binary upload carries no operator override, settled position estimate or
orientation: the live server reads those from its database. They are written to
the replay app's fresh database before it starts, so the app itself loads the
overrides and builds the sidecar's site geometry push from them. Audio whose
filters are recorded in the bundle is kept as captured through the app's own
per-node audio override.

Only nodes whose bundle records such state are written; any other bundle starts
the app on an empty database as before.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from minimappr.api.rust_localization_solve_contract import SensorPositionSource
from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.ground_truth_events import site_frame_from_manifest
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.node_position_estimator import StationaryKdeState
from minimappr.models import GeoPoint, NodeOverrides, NodeSpec, NodeType
from minimappr.settings_store import load_overrides, save_overrides
from minimappr.sim.replay_frames import BundleReplayError
from minimappr.sim.replay_node_geometry import (
    recorded_operator_overrides,
    recorded_position_std_m,
    recorded_sensor_offsets_m,
)
from minimappr.sim.replay_recorded_audio_processing import node_audio_overrides_for_recorded_audio
from minimappr.storage.db import Storage

NODE_AUDIO_OVERRIDES_SETTING_KEY = "node_audio_overrides"
# Older than any frame, so the node's own uploads always count as newer.
_SEEDED_LAST_SEEN_NS = 0


def _app_overrides(node: Mapping[str, Any]) -> NodeOverrides | None:
    overrides = recorded_operator_overrides(node)
    if node.get("position_source") != SensorPositionSource.REPORTED_GPS.value:
        return overrides
    # The recorded position is the one the live solve used. Averaging the same
    # value over and over would turn it into a settled estimate with no spread.
    return (overrides or NodeOverrides()).model_copy(update={"position_filter": "raw"})


def _stationary_estimate_checkpoint(
    node: Mapping[str, Any], coordinate_frame: LocalCoordinateFrame
) -> dict[str, Any] | None:
    if node.get("position_source") != SensorPositionSource.STATIONARY_ESTIMATE.value:
        return None
    std_m = recorded_position_std_m(node)
    if std_m is None or not node.get("position_m"):
        raise BundleReplayError(
            f"node {node['node_id']}: a stationary_estimate position needs position_m and position_std_m"
        )
    estimate = StationaryKdeState(
        estimate=tuple(float(axis) for axis in node["position_m"]), horizontal_std_m=std_m
    )
    return estimate.snapshot(coordinate_frame)


async def store_recorded_node_state(
    bundle: CalibrationBundle, database_path: Path, node_types: Mapping[str, NodeType]
) -> None:
    """Write the replayed nodes' (``node_types``) overrides and position estimates to a not yet started app's database."""
    coordinate_frame = site_frame_from_manifest(bundle.manifest)
    recorded = []
    for node in bundle.manifest["nodes"]:
        if node["node_id"] not in node_types:
            continue
        overrides, checkpoint = _app_overrides(node), _stationary_estimate_checkpoint(node, coordinate_frame)
        if overrides is not None or checkpoint is not None:
            recorded.append((node, overrides, checkpoint))
    if not recorded:
        return
    storage = Storage(database_path)
    await storage.initialize()
    try:
        for node, overrides, checkpoint in recorded:
            node_id = node["node_id"]
            position_geo = GeoPoint(**node["position_geo"]) if node.get("position_geo") else None
            await storage.upsert_node(
                NodeSpec(
                    id=node_id,
                    node_type=node_types[node_id],
                    position_m=node["position_m"],
                    position_geo=position_geo,
                    sensor_offsets_m=recorded_sensor_offsets_m(node),
                    capabilities=["audio", "array_localization"],
                ),
                _SEEDED_LAST_SEEN_NS,
                position_geo=position_geo,
            )
            if overrides is not None:
                await storage.set_node_overrides(node_id, overrides)
            if checkpoint is not None:
                await storage.upsert_node_position_estimator_state(node_id, checkpoint)
    finally:
        await storage.close()


def write_recorded_audio_config(
    nodes: Sequence[Mapping[str, Any]], *, base_config_path: Path, output_path: Path
) -> bool:
    """Persisted-config file that keeps already filtered audio as captured.

    ``base_config_path`` is the file the app would read. Its entry for a recorded
    node gives way: the audio already went through that node's filters. False (nothing written) when no node's filters are recorded.
    """
    recorded = node_audio_overrides_for_recorded_audio(nodes)
    if not recorded:
        return False
    persisted = load_overrides(base_config_path)
    persisted[NODE_AUDIO_OVERRIDES_SETTING_KEY] = {
        **(persisted.get(NODE_AUDIO_OVERRIDES_SETTING_KEY) or {}),
        **recorded,
    }
    save_overrides(output_path, persisted)
    return True
