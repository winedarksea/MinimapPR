"""Write every rendered object's listener-frame trajectory as a JSON sidecar.

One entry per object (all stems are kept): per direction block, the packet
audio time, listener azimuth/elevation (AmbiX: azimuth CCW from +X front),
distance, whether the distance was observed, the activity gain and the R5
direction provenance. R12's session manifest supersedes this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from minimappr.object_render.listener_frame_trajectory_resampling import BlockDirectionProvenance
from minimappr.recording_render.single_node_object_render import SingleNodeObjectRender

SIDECAR_SCHEMA_VERSION = 2
DIRECTION_DECIMALS = 3


def write_object_positions_sidecar(path: Path, render: SingleNodeObjectRender) -> None:
    objects = []
    for rendered in render.objects:
        directions = rendered.block_directions
        objects.append(
            {
                "source_id": rendered.source_id,
                "track_id": rendered.stem.track_id,
                "label": rendered.trajectory.label,
                "block_time_ns": directions.block_times_ns.tolist(),
                "listener_azimuth_deg": np.round(directions.listener_azimuth_deg, DIRECTION_DECIMALS).tolist(),
                "listener_elevation_deg": np.round(directions.listener_elevation_deg, DIRECTION_DECIMALS).tolist(),
                "listener_distance_m": np.round(directions.listener_distance_m, DIRECTION_DECIMALS).tolist(),
                "distance_observed": directions.distance_observed.tolist(),
                "activity_gain": np.round(directions.activity_gain, DIRECTION_DECIMALS).tolist(),
                "direction_provenance": [
                    BlockDirectionProvenance(int(value)).name.lower() for value in directions.direction_provenance
                ],
            }
        )
    payload = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "convention": "AmbiX ACN/SN3D; listener +X front, +Y left, +Z up; azimuth CCW from +X",
        "listener_node_id": render.node_id,
        "start_time_ns": render.start_time_ns,
        "objects": objects,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
