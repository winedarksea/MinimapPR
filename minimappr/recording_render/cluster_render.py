"""Cluster render-mode selection: one FOA anchor bed vs N mono substreams.

Pure DSP (no I/O); the IAMF encode around it lives in ``pipeline``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.core.ambi_atob import foa_geometry_suitable
from minimappr.recording_render.sensor_identifiers import (
    _node_id_from_sensor_id,
    _sensor_channel_index,
    _sensor_channel_sort_key,
)
from minimappr.spatial_audio import encode_ambisonics


def render_cluster_audio(
    cluster_spec: "Any",  # minimappr.models.ClusterSpec
    channels: dict[str, NDArray[np.float32]],
    sensor_positions: dict[str, NDArray],
    sensor_grades: dict[str, "Any"],  # minimappr.models.SyncGrade
    capture_rate_hz: int,
    node_specs: dict[str, "Any"] | None = None,  # minimappr.models.NodeSpec
) -> "ClusterRenderResult":
    """DSP-layer render for a node cluster.

    Accepts pre-extracted per-sensor audio windows and the cluster topology,
    selects the render mode (FOA_BED vs N_MONO_OBJECTS per AUTO logic), and
    returns a ``ClusterRenderResult`` with the rendered audio + metadata.

    This function does no I/O.  The full pipeline (loudness measurement, IAMF
    encode, resampling, artifact registration) is performed by IamfPipeline.run().

    AUTO mode partition rules:
    * Prefer one intact high-grade tetra node as the FOA anchor bed.
    * Never build a coherent FOA bed across distributed nodes.
    * Non-anchor sensors are emitted as mono side streams for object/remote
      context rather than blended coherently into the bed.
    * If no suitable anchor tetra exists, fall back to all-N-mono.
    """
    from minimappr.models import ClusterSpec, IamfRenderMode, SyncGrade
    from minimappr.core.iamf_writer import MonoSubstreamMeta, NMonoBundle

    assert isinstance(cluster_spec, ClusterSpec)

    _HIGH_GRADES = {SyncGrade.GPS_PPS, SyncGrade.PTP}
    mode = cluster_spec.iamf_render_mode

    # Resolve ordered sensor lists.
    sensor_ids = sorted(channels.keys())
    node_specs = node_specs or {}

    if mode == IamfRenderMode.AUTO:
        high_ids = [sid for sid in sensor_ids if sensor_grades.get(sid) in _HIGH_GRADES]
        anchor_node_id, anchor_sensor_ids = _select_anchor_tetra_sensor_ids(
            high_ids,
            sensor_positions,
            cluster_spec.max_baseline_m_for_foa,
        )
        if anchor_sensor_ids:
            high_ids = anchor_sensor_ids
            ntp_ids = [sid for sid in sensor_ids if sid not in set(anchor_sensor_ids)]
            suitable = True
        else:
            suitable = False
            ntp_ids = sensor_ids
            high_ids = []
            anchor_node_id = None
        mode = IamfRenderMode.FOA_BED if suitable else IamfRenderMode.N_MONO_OBJECTS
    else:
        high_ids = sensor_ids
        ntp_ids = []
        anchor_node_id = _node_id_from_sensor_id(sensor_ids[0]) if sensor_ids else None

    if mode == IamfRenderMode.FOA_BED:
        # Stack channels in sensor_id order; build matching position array.
        foa_ids = high_ids if high_ids else sensor_ids
        stacked = np.array([channels[sid] for sid in foa_ids], dtype=np.float32)
        mic_pos = _mic_positions_for_sensor_ids(
            foa_ids,
            sensor_positions,
            node_specs,
            anchor_node_id,
        )
        bed = encode_ambisonics(
            stacked,
            capture_rate_hz,
            profile="parametric_v2",
            mic_positions_m=mic_pos,
        )

        ntp_bundle: NMonoBundle | None = None
        if ntp_ids:
            ntp_streams = [
                (
                    MonoSubstreamMeta(
                        sensor_id=sid,
                        position_m=tuple(float(v) for v in sensor_positions[sid]),
                        sync_grade=getattr(sensor_grades.get(sid), "value", "free"),
                    ),
                    channels[sid],
                )
                for sid in ntp_ids
            ]
            ntp_bundle = NMonoBundle(streams=ntp_streams, sample_rate_hz=capture_rate_hz)

        return ClusterRenderResult(
            render_mode=IamfRenderMode.FOA_BED,
            foa_bed=bed,
            foa_sensor_ids=foa_ids,
            anchor_node_id=anchor_node_id,
            ntp_mono_bundle=ntp_bundle,
            capture_rate_hz=capture_rate_hz,
        )

    else:  # N_MONO_OBJECTS
        streams = [
            (
                MonoSubstreamMeta(
                    sensor_id=sid,
                    position_m=tuple(float(v) for v in sensor_positions[sid]),
                    sync_grade=getattr(sensor_grades.get(sid), "value", "free"),
                ),
                channels[sid],
            )
            for sid in sensor_ids
        ]
        bundle = NMonoBundle(streams=streams, sample_rate_hz=capture_rate_hz)
        return ClusterRenderResult(
            render_mode=IamfRenderMode.N_MONO_OBJECTS,
            mono_bundle=bundle,
            capture_rate_hz=capture_rate_hz,
        )


@dataclass
class ClusterRenderResult:
    """Output of ``render_cluster_audio()``.

    Exactly one of ``foa_bed`` or ``mono_bundle`` is populated depending on
    which render mode was chosen.
    """
    render_mode: "Any"  # IamfRenderMode
    capture_rate_hz: int
    foa_bed: NDArray[np.float32] | None = None
    foa_sensor_ids: list[str] | None = None
    anchor_node_id: str | None = None
    ntp_mono_bundle: "Any | None" = None  # NMonoBundle for NTP sensors in AUTO+FOA mode
    mono_bundle: "Any | None" = None       # NMonoBundle for full N-mono mode


def _select_anchor_tetra_sensor_ids(
    high_grade_sensor_ids: list[str],
    sensor_positions: dict[str, NDArray],
    max_baseline_m_for_foa: float,
) -> tuple[str | None, list[str]]:
    grouped: dict[str, list[str]] = {}
    for sensor_id in high_grade_sensor_ids:
        grouped.setdefault(_node_id_from_sensor_id(sensor_id), []).append(sensor_id)

    candidates: list[tuple[float, str, list[str]]] = []
    for node_id, ids in grouped.items():
        if len(ids) < 4:
            continue
        ordered = sorted(ids, key=_sensor_channel_sort_key)[:4]
        positions = np.array([sensor_positions[sid] for sid in ordered], dtype=np.float64)
        suitable, _ = foa_geometry_suitable(positions, max_baseline_m_for_foa)
        if not suitable:
            continue
        baseline = _max_pairwise_baseline_m(positions)
        candidates.append((baseline, node_id, ordered))

    if not candidates:
        return None, []
    # Prefer the tightest suitable tetra geometry; tie-break by node id for determinism.
    _, node_id, ordered = min(candidates, key=lambda item: (item[0], item[1]))
    return node_id, ordered


def _mic_positions_for_sensor_ids(
    sensor_ids: list[str],
    sensor_positions: dict[str, NDArray],
    node_specs: dict[str, "Any"],
    anchor_node_id: str | None,
) -> NDArray[np.float64]:
    from minimappr.spatial_audio.geometry import rotate_positions

    if anchor_node_id and anchor_node_id in node_specs:
        node = node_specs[anchor_node_id]
        offsets = np.asarray(getattr(node, "sensor_offsets_m", []), dtype=np.float64)
        if offsets.shape[0] >= len(sensor_ids) and offsets.ndim == 2 and offsets.shape[1] == 3:
            channel_indices = [_sensor_channel_index(sensor_id) for sensor_id in sensor_ids]
            if all(index is not None and index < offsets.shape[0] for index in channel_indices):
                selected = np.asarray([offsets[int(index)] for index in channel_indices], dtype=np.float64)
                rotated = rotate_positions(selected, getattr(node, "orientation", None))
                position_m = getattr(node, "position_m", None)
                if position_m is not None:
                    rotated = rotated + np.asarray(position_m, dtype=np.float64)
                return rotated.astype(np.float64)

    return np.array([sensor_positions[sid] for sid in sensor_ids], dtype=np.float64)


def _max_pairwise_baseline_m(positions: NDArray[np.float64]) -> float:
    max_distance = 0.0
    for first_index in range(positions.shape[0]):
        for second_index in range(first_index + 1, positions.shape[0]):
            max_distance = max(
                max_distance,
                float(np.linalg.norm(positions[first_index] - positions[second_index])),
            )
    return max_distance
