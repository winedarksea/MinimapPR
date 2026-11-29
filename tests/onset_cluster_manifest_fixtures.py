"""Sidecar onset-cluster manifests (provenance v2 ``onset_cluster``) and survey renders.

Shared by the 1F tests: event-only ``localization_result`` manifests, one per
onset cluster, and a survey ``classifier_render`` whose ``birdnet`` block may
carry helper-protocol-v2 ``segment_rows``.
"""

from __future__ import annotations

from typing import Any

from tests.localization_solve_manifest_fixtures import (
    MIXED_SAMPLE_RATE_HZ,
    PLANAR_NODE_ID,
    POINT_NODE_ID,
    classifier_render_manifest,
    mixed_cluster_solve_localization_payload,
    planar_node_payload,
)

NANOSECONDS_PER_SECOND = 1_000_000_000
ARRIVAL_ORDER = (PLANAR_NODE_ID, POINT_NODE_ID)
CLIP_START_NS = 1_764_000_100_000_000_000
ANALYSIS_WINDOW_ID = "onset-window-1f"
SURVEY_CLIP_SECONDS = 6.0


def clip_time_ns(offset_seconds: float) -> int:
    return CLIP_START_NS + int(round(offset_seconds * NANOSECONDS_PER_SECOND))


def onset_cluster_provenance(
    *,
    cluster_index: int,
    onset_offset_seconds: float,
    sibling_cluster_count: int = 2,
    analysis_window_id: str = ANALYSIS_WINDOW_ID,
    status: str = "accepted",
    loudest_node_id: str | None = PLANAR_NODE_ID,
    band_hz: tuple[float, float] = (2000.0, 4000.0),
) -> dict[str, Any]:
    return {
        "cluster_id": f"{analysis_window_id}#{cluster_index}",
        "analysis_window_id": analysis_window_id,
        "cluster_index": cluster_index,
        "sibling_cluster_count": sibling_cluster_count,
        "status": status,
        "onset_time_ns": clip_time_ns(onset_offset_seconds),
        "member_count": 4,
        "independent_onset_count": 3,
        "band_min_hz": band_hz[0],
        "band_max_hz": band_hz[1],
        "analysis_window_start_ns": clip_time_ns(0.0),
        "analysis_window_end_ns": clip_time_ns(SURVEY_CLIP_SECONDS),
        "loudest_node_id": loudest_node_id,
    }


def onset_cluster_localization(
    *,
    frame_id: str,
    source_position_m,
    solve_id: str,
    onset_cluster: dict[str, Any],
) -> dict[str, Any]:
    localization = mixed_cluster_solve_localization_payload(
        arrival_order=ARRIVAL_ORDER,
        source_position_m=source_position_m,
        frame_id=frame_id,
        reporting_node_id=PLANAR_NODE_ID,
        solve_id=solve_id,
    )
    provenance = localization["solve_provenance"]
    provenance.update(
        schema_version=2,
        attempt_kind="onset_cluster",
        detector_family="broadband",
        onset_cluster=onset_cluster,
        window_center_time_ns=onset_cluster["onset_time_ns"],
    )
    return localization


def onset_cluster_event_manifest(
    *,
    frame_id: str,
    source_position_m,
    solve_id: str,
    onset_cluster: dict[str, Any],
    manifest_id: str | None = None,
) -> dict[str, Any]:
    """An event-only ``localization_result`` (no render) for one onset cluster."""
    return {
        "manifest_id": manifest_id or f"loc-{solve_id}",
        "manifest_type": "localization_result",
        "node_context": {"node": planar_node_payload(), "time_quality": "gps_locked"},
        "localization": onset_cluster_localization(
            frame_id=frame_id, source_position_m=source_position_m, solve_id=solve_id, onset_cluster=onset_cluster
        ),
    }


def survey_render_manifest(
    *,
    frame_id: str,
    source_position_m,
    label: str,
    confidence: float,
    segment_rows: list[dict[str, Any]] | None = None,
    clip_kind: str | None = None,
    manifest_id: str = "render-survey-1f",
    solve_id: str = "solve-survey-render",
) -> dict[str, Any]:
    """A survey render covering ``SURVEY_CLIP_SECONDS`` from ``CLIP_START_NS`` with a sidecar label."""
    localization = mixed_cluster_solve_localization_payload(
        arrival_order=ARRIVAL_ORDER,
        source_position_m=source_position_m,
        frame_id=frame_id,
        reporting_node_id=PLANAR_NODE_ID,
        solve_id=solve_id,
    )
    localization["solve_provenance"].update(
        attempt_kind="scheduled_classifier_render", window_center_time_ns=clip_time_ns(SURVEY_CLIP_SECONDS / 2.0)
    )
    manifest = classifier_render_manifest(
        node_payload=planar_node_payload(),
        localization=localization,
        toa_ns=None,
        manifest_id=manifest_id,
        sample_count=int(SURVEY_CLIP_SECONDS * MIXED_SAMPLE_RATE_HZ),
    )
    manifest["classifier_render"].update(
        render_start_ns=clip_time_ns(0.0), render_end_ns=clip_time_ns(SURVEY_CLIP_SECONDS)
    )
    if clip_kind is not None:
        manifest["classifier_render"]["clip_kind"] = clip_kind
    birdnet: dict[str, Any] = {"label": label, "label_confidence": confidence, "scores": {label: confidence}}
    if segment_rows is not None:
        birdnet["segment_rows"] = segment_rows
    manifest["birdnet"] = birdnet
    return manifest


def segment_row(label: str, confidence: float, start_seconds: float, end_seconds: float) -> dict[str, Any]:
    return {
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "label": label,
        "confidence": confidence,
        "scores": {label: confidence},
    }
