"""Render one object recording (first render or re-render) into its exports + manifest.

Inputs are resolved by the caller (``pipeline.IamfPipeline``): the listener
node's audio + geometry, any other nodes' audio from the raw store, and the
trajectories chosen by the trajectory policy. Steps:

1. Single-node extraction at the listener node (R8 ``render_single_node_objects``
   with R4 run in crossfaded time chunks, ``time_chunked_extraction``): every stem
   kept, microphone-domain residual, residual A-to-B'd in chunks into a scratch
   memmap (``chunked_first_order_bed``). Long sessions stay memory-bounded.
2. Multi-node (built, not gated): positioned sources re-rendered from their
   nearest node and aligned to the listener timeline (``multi_node_object_render``).
3. Exports, each isolated (``object_recording_exports``).
4. ``object_render.json`` summary and R12's session manifest; a manifest failure
   is reported under the ``pipeline`` error key, never swallowed.

Zero trajectories => zero objects: the bed is the plain A-to-B of the capture.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

from minimappr.core.object_recording_config import (
    EXPORT_FORMAT_RAW,
    EXPORT_FORMAT_STEMS,
    EXPORT_FORMAT_TRAJECTORIES,
)
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.rust_sidecar_extractor_client import multi_source_extractor_for_backend
from minimappr.object_render.types import RecordingRenderRequest, RecordingRenderResult
from minimappr.recording_render.artifacts import PIPELINE_RENDER_ERROR_KEY
from minimappr.recording_render.chunked_first_order_bed import ChunkedFirstOrderBedConfig, chunked_first_order_bed
from minimappr.recording_render.multi_node_object_render import (
    MultiNodeObjectStems,
    MultiNodeRenderConfig,
    RenderNodeInputs,
    render_multi_node_object_stems,
)
from minimappr.recording_render.object_recording_exports import (
    ObjectRecordingExportConfig,
    SceneExportOutcome,
    export_rendered_scene,
)
from minimappr.recording_render.rendered_object_scene import RenderedObjectScene, SceneObject
from minimappr.recording_render.session_manifest import (
    SessionManifest,
    session_manifest_path,
    write_session_manifest,
)
from minimappr.recording_render.session_manifest_builder import build_render_session_manifest
from minimappr.recording_render.single_node_object_render import (
    DEFAULT_SINGLE_NODE_OBJECT_RENDER_SETTINGS,
    SingleNodeObjectRenderSettings,
    render_single_node_objects,
)
from minimappr.recording_render.time_chunked_extraction import (
    TimeChunkedExtractionConfig,
    TimeChunkedMultiSourceExtractor,
)
from minimappr.recording_render.trajectories import TrajectoryProviderResult

logger = logging.getLogger(__name__)

OBJECT_RENDER_SUMMARY_FILE_SUFFIX = "_object_render.json"
BED_SCRATCH_FILE_NAME = "residual_bed_foa.npy"
EXTRACTION_SCRATCH_DIRECTORY_NAME = "extraction"
RERENDER_ALWAYS_WRITTEN_FORMATS = (EXPORT_FORMAT_STEMS, EXPORT_FORMAT_TRAJECTORIES, EXPORT_FORMAT_RAW)


@dataclass(frozen=True, slots=True)
class ObjectRecordingRenderSettings:
    """Module-level render constants (not operator settings); see each sub-config."""

    single_node: SingleNodeObjectRenderSettings = DEFAULT_SINGLE_NODE_OBJECT_RENDER_SETTINGS
    bed: ChunkedFirstOrderBedConfig = field(default_factory=ChunkedFirstOrderBedConfig)
    multi_node: MultiNodeRenderConfig = field(default_factory=MultiNodeRenderConfig)
    exports: ObjectRecordingExportConfig = field(default_factory=ObjectRecordingExportConfig)
    time_chunking: TimeChunkedExtractionConfig = field(default_factory=TimeChunkedExtractionConfig)
    extractor_tuning: LcmvExtractorTuning | None = None


DEFAULT_OBJECT_RECORDING_RENDER_SETTINGS = ObjectRecordingRenderSettings()


@dataclass(frozen=True, slots=True, eq=False)
class ObjectRecordingRenderOutcome:
    result: RecordingRenderResult
    exports: SceneExportOutcome
    summary_path: Path
    summary: dict[str, Any]


async def render_object_recording(
    request: RecordingRenderRequest,
    *,
    listener: RenderNodeInputs,
    other_nodes: Sequence[RenderNodeInputs],
    trajectory_result: TrajectoryProviderResult,
    exports_dir: Path,
    scratch_dir: Path,
    settings: ObjectRecordingRenderSettings = DEFAULT_OBJECT_RECORDING_RENDER_SETTINGS,
    previous_manifest: SessionManifest | None = None,
    previous_manifest_dir: Path | None = None,
    sidecar_url: str | None = None,
    site_points_by_track_id: Mapping[str, Sequence[SourceTrajectoryPoint]] | None = None,
) -> ObjectRecordingRenderOutcome:
    if request.render_backend != request.config.render_backend:
        raise ValueError(
            f"request render backend {request.render_backend!r} != configured {request.config.render_backend!r}"
        )
    # rust_sidecar: every chunk goes to the sidecar; an absent/unreachable sidecar raises (no Python fallback).
    base_extractor = multi_source_extractor_for_backend(
        request.render_backend, request.config.extraction, sidecar_url=sidecar_url, tuning=settings.extractor_tuning
    )
    tag = request.session_id[:8]
    scratch_dir.mkdir(parents=True, exist_ok=True)
    bed_encoder = partial(_chunked_bed_encoder, output_path=scratch_dir / BED_SCRATCH_FILE_NAME, config=settings.bed)
    extractor = TimeChunkedMultiSourceExtractor(
        request.config.extraction, scratch_dir / EXTRACTION_SCRATCH_DIRECTORY_NAME,
        tuning=settings.extractor_tuning, config=settings.time_chunking, base_extractor=base_extractor,
    )
    logger.info("[%s] extracting %d objects at %s", tag, len(trajectory_result.trajectories), listener.node_id)
    single = await asyncio.to_thread(
        partial(
            render_single_node_objects,
            node_id=listener.node_id,
            microphone_signals=listener.audio.samples,
            sample_rate_hz=listener.audio.sample_rate_hz,
            start_time_ns=listener.audio.start_time_ns,
            microphone_positions_node_local_m=listener.geometry.microphone_positions_node_local_m,
            microphone_geometry_source=listener.geometry.microphone_geometry_source,
            trajectories=trajectory_result.trajectories,
            extraction_config=request.config.extraction,
            settings=settings.single_node,
            extractor=extractor,
            residual_bed_encoder=bed_encoder,
        )
    )
    multi = MultiNodeObjectStems({}, {}, ())
    if other_nodes:
        logger.info("[%s] multi-node object stems over %d other nodes", tag, len(other_nodes))
        multi = await asyncio.to_thread(
            partial(
                render_multi_node_object_stems,
                listener=listener,
                other_nodes=other_nodes,
                listener_objects=single.objects,
                extraction_config=request.config.extraction,
                config=settings.multi_node,
                extractor=extractor,
            )
        )
    summaries = {summary.source_id: summary for summary in single.extraction_report.stems}
    for source_id, stem in multi.stems_by_source.items():
        if source_id in summaries:  # the manifest's per-object notes then name the nodes the stem came from
            summaries[source_id] = replace(summaries[source_id], gain_notes=stem.gain_notes)
    scene = RenderedObjectScene(
        session_id=request.session_id,
        listener_node_id=listener.node_id,
        sample_rate_hz=single.sample_rate_hz,
        start_time_ns=single.start_time_ns,
        bed_first_order=single.residual_bed_ambix,
        objects=tuple(
            SceneObject(
                stem=multi.stems_by_source.get(rendered.source_id, rendered.stem),
                trajectory=rendered.trajectory,
                block_directions=rendered.block_directions,
                stem_summary=summaries.get(rendered.source_id),
            )
            for rendered in single.objects
        ),
        direction_block_samples=settings.single_node.direction_block_samples,
    )
    single_payload = single.manifest_payload()
    extraction_report = single.extraction_report
    del single  # drops the in-RAM microphone-domain residual before the exports run
    logger.info("[%s] exporting %s", tag, ",".join(request.export_formats))
    export_formats = request.export_formats
    if request.is_rerender:
        # Raw: the re-render's input, its manifest still references it. Stems and trajectories are
        # per-object files listed under the manifest's (new) object entries, so a carried-over entry
        # from the previous render would download an empty zip / list: always write them again.
        for always_written in RERENDER_ALWAYS_WRITTEN_FORMATS:
            if request.config.format_enabled(always_written) and always_written not in export_formats:
                export_formats += (always_written,)
    exports = await export_rendered_scene(
        scene,
        exports_dir=exports_dir,
        scratch_dir=scratch_dir,
        export_formats=export_formats,
        mixdown_config=request.config.mixdown,
        raw_store_path=request.raw_store_path,
        config=settings.exports,
        omit_unrequested=request.is_rerender,
        site_points_by_track_id=site_points_by_track_id,
    )
    notes = [*trajectory_result.notes, *multi.notes, *exports.notes]
    render_context = {
        "trajectory_provider": trajectory_result.provider_kind,
        "audio_source": listener.audio.audio_source,
        "listener_node_id": listener.node_id,
        "multi_node_nodes": [node.node_id for node in other_nodes],
        "microphone_geometry_source": listener.geometry.microphone_geometry_source,
    }
    summary = {
        "session_id": request.session_id,
        "is_rerender": request.is_rerender,
        "render_context": render_context,
        "trajectory_sources": trajectory_result.track_sources,
        "notes": notes,
        "audio": [listener.audio.summary(), *(node.audio.summary() for node in other_nodes)],
        "single_node": single_payload,
        "multi_node": multi.payload(),
        "exports": {name: artifact.status.value for name, artifact in exports.artifacts.items()},
        "export_details": exports.details,
    }
    summary_path = exports_dir / f"{request.session_id}{OBJECT_RENDER_SUMMARY_FILE_SUFFIX}"
    await asyncio.to_thread(_write_summary_json, summary_path, summary)
    errors: dict[str, str] = {}
    manifest_path: Path | None = None
    try:
        # The manifest streams a sha256 over every export (GB-sized WAVs): build and write it off the loop.
        manifest_path = await asyncio.to_thread(
            _build_and_write_manifest,
            request=request,
            scene=scene,
            listener_node_pose=listener.geometry.node_pose,
            artifacts=tuple(exports.artifacts.values()),
            stem_paths=exports.stem_paths,
            trajectory_paths=exports.trajectory_paths,
            bed_path=exports.bed_path,
            manifest_dir=exports_dir,
            render_context=render_context,
            notes=notes,
            previous_manifest=previous_manifest,
            previous_manifest_dir=previous_manifest_dir,
        )
    except Exception as exc:  # the exports exist; the session row must say the manifest did not
        logger.exception("[%s] session manifest failed", tag)
        errors[PIPELINE_RENDER_ERROR_KEY] = f"session manifest failed: {type(exc).__name__}: {exc}"
    result = RecordingRenderResult(
        session_id=request.session_id,
        render_backend=request.render_backend,
        object_count=len(scene.objects),
        artifacts=tuple(exports.artifacts.values()),
        manifest_path=manifest_path,
        extraction_reports=(extraction_report,),
        trajectories=tuple(obj.trajectory for obj in scene.objects),
        errors=errors,
    )
    return ObjectRecordingRenderOutcome(result=result, exports=exports, summary_path=summary_path, summary=summary)


def _write_summary_json(summary_path: Path, summary: dict[str, Any]) -> None:
    summary_path.write_text(json.dumps(_json_safe(summary), indent=1, default=str), encoding="utf-8")


def _build_and_write_manifest(**manifest_inputs: Any) -> Path:
    manifest = build_render_session_manifest(**manifest_inputs)
    return write_session_manifest(manifest, session_manifest_path(manifest_inputs["manifest_dir"], manifest.session_id))


def _chunked_bed_encoder(residual, sample_rate_hz, positions, *, output_path: Path, config: ChunkedFirstOrderBedConfig):
    return chunked_first_order_bed(residual, sample_rate_hz, positions, output_path=output_path, config=config)


def _json_safe(value: Any) -> Any:
    """Non-finite floats (silent-mix loudness) become strings so the summary stays strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value
