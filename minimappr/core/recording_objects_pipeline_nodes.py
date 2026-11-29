"""Pipeline DAG cards for the recording-objects / trajectory / speech contracts.

``build_pipeline_graph`` calls :func:`add_recording_objects_pipeline_nodes`
once, handing in its node/edge/param builders (this module must not import
``pipeline_graph``: that module imports this one). Every param links to its
flat config key so the DAG deep-links into ``/settings/config``.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from minimappr.models import PipelineStageKind, PipelineStageStatus

OBJECT_RECORDING_NODE_ID = "rec:site:object_render"


def _health(fusion_available: bool) -> str:
    return "ok" if fusion_available else "unknown"


def _add_object_recording_node(*, settings, add_node, add_edge, make_param, audio_source_node_ids, fusion_available) -> None:
    recording_config = settings.object_recording_config()
    add_node(
        id=OBJECT_RECORDING_NODE_ID,
        stage=PipelineStageKind.BEAMFORM,
        column="beamform",
        lane="site",
        title="Object Recording",
        subtitle=f"offline · {recording_config.render_backend}",
        modality="audio",
        enabled=True,
        params=[
            make_param(
                "Max duration",
                float(settings.object_recording_max_duration_seconds),
                "object_recording_max_duration_seconds",
                suffix=" s",
            ),
            make_param(
                "Raw write-through",
                bool(settings.object_recording_raw_write_through_enabled),
                "object_recording_raw_write_through_enabled",
            ),
            make_param("Formats", ",".join(recording_config.export_formats), "object_recording_export_formats"),
            make_param("Backend", recording_config.render_backend, "object_render_backend"),
            make_param("Max nulls", int(settings.object_extraction_max_nulls), "object_extraction_max_nulls"),
            make_param(
                "Diagonal loading",
                float(settings.object_extraction_diagonal_loading),
                "object_extraction_diagonal_loading",
            ),
        ],
        status=PipelineStageStatus(health=_health(fusion_available)),
        link="/settings/config#object_recording",
    )
    for source_node_id in audio_source_node_ids:
        add_edge(source_node_id, OBJECT_RECORDING_NODE_ID, kind="audio", label="raw capture")


def add_recording_objects_pipeline_nodes(
    *,
    settings,
    add_node: Callable[..., Any],
    add_edge: Callable[..., None],
    make_param: Callable[..., Any],
    audio_source_node_ids: Iterable[str],
    track_node_id: str,
    fusion_available: bool,
) -> None:
    _add_object_recording_node(
        settings=settings,
        add_node=add_node,
        add_edge=add_edge,
        make_param=make_param,
        audio_source_node_ids=list(audio_source_node_ids),
        fusion_available=fusion_available,
    )
