"""The manifest fields a calibration bundle takes from the node's own report.

An offline re-solve needs what the node said (firmware, raw GPS fix, raw mic
offsets) beside what the server made of it (effective offsets, filters already
applied to the WAV). The report comes with the captured audio
(``core/captured_node_report.py``); a field nobody reported is null.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from minimappr.core.captured_node_report import AppliedAudioProcessing, CapturedNodeReport
from minimappr.core.node_override_application import applicable_sensor_offsets_override
from minimappr.core.reported_position_fix import (
    ReportedPositionFixPolicy,
    derotate_sensor_offsets_by_baked_heading,
)
from minimappr.models import NodeOverrides, NodeSpec, Vec3


def _declared_cluster_id(node: NodeSpec) -> str | None:
    """The cluster a node names itself, where the sidecar looks for it."""
    for declared in (node.cluster_id, node.properties.get("cluster_id"), node.metadata.get("cluster_id")):
        if isinstance(declared, str) and declared:
            return declared
    return None


def _effective_sensor_offsets_m(
    reported_offsets_m: list[Vec3],
    overrides: NodeOverrides,
    baked_heading_deg: float | None,
) -> list[Vec3]:
    """Body-frame offsets the solves rotate by the effective orientation (rule: ``effective_node_spec``)."""
    entered_offsets_m = applicable_sensor_offsets_override(overrides, len(reported_offsets_m))
    if entered_offsets_m is not None:
        return entered_offsets_m
    if overrides.orientation is not None and baked_heading_deg is not None:
        return derotate_sensor_offsets_by_baked_heading(reported_offsets_m, baked_heading_deg)
    return reported_offsets_m


def _audio_processing_payload(processing: AppliedAudioProcessing, changed_during_capture: bool) -> dict[str, Any]:
    return {
        "ingest_path": processing.ingest_path.value,
        "stages": None if processing.stages is None else [dict(stage) for stage in processing.stages],
        "inverted_channel_indices": (
            None if processing.inverted_channel_indices is None else list(processing.inverted_channel_indices)
        ),
        "changed_during_capture": changed_during_capture,
    }


def node_report_manifest_fields(
    node_row: Mapping[str, Any] | None,
    report: CapturedNodeReport | None,
    *,
    operator_cluster_id: str | None,
    position_fix_policy: ReportedPositionFixPolicy,
) -> dict[str, Any]:
    if report is None:
        return {
            "firmware": None,
            "hardware": None,
            "reported_position_geo": None,
            "reported_gps": None,
            "reported_position_fix": None,
            "reported_sensor_offsets_m": None,
            "effective_sensor_offsets_m": None,
            "cluster_id": operator_cluster_id,
            "audio_processing": None,
        }
    node = report.node
    section = report.position_fix_section
    # Policy off: the live solves ignore the section, baked heading included.
    baked_heading_deg = section.get("baked_heading_deg") if section and position_fix_policy.enabled else None
    overrides = NodeOverrides.model_validate((node_row or {}).get("overrides") or {})
    effective_offsets_m = _effective_sensor_offsets_m(node.sensor_offsets_m, overrides, baked_heading_deg)
    reported_gps = node.metadata.get("gps")
    return {
        "firmware": node.metadata.get("firmware"),
        "hardware": node.metadata.get("hardware"),
        "reported_position_geo": None if node.position_geo is None else node.position_geo.model_dump(mode="json"),
        "reported_gps": dict(reported_gps) if isinstance(reported_gps, Mapping) else None,
        "reported_position_fix": None if section is None else dict(section),
        "reported_sensor_offsets_m": [list(offset) for offset in node.sensor_offsets_m],
        "effective_sensor_offsets_m": [list(offset) for offset in effective_offsets_m],
        "cluster_id": operator_cluster_id or _declared_cluster_id(node),
        "audio_processing": _audio_processing_payload(report.audio_processing, report.audio_processing_changed),
    }
