"""Assemble R12's ``SessionManifest`` from one render: objects, bed, per-format artifacts.

A re-render of a subset of formats carries the previous manifest's entries for
the formats it did not re-run (paths made absolute so they still resolve from
the new manifest directory); the result it returns does not mention them, so
the session row keeps their previous status too. Only whole-file formats (ADM,
AmbiX, IAMF) are ever carried: stems and trajectories hang off the manifest's
object entries, so every re-render writes them again
(``object_recording_session_render.RERENDER_ALWAYS_WRITTEN_FORMATS``). A carried
whole-file export still holds the previous render's objects.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from minimappr.object_render.listener_frame_trajectories import NodePose
from minimappr.object_render.types import RecordingRenderRequest, RenderedArtifact
from minimappr.recording_render.artifacts import manifest_artifact_entry, manifest_object_entry
from minimappr.recording_render.rendered_object_scene import RenderedObjectScene
from minimappr.recording_render.session_manifest import (
    ManifestArtifactEntry,
    ManifestBedInfo,
    ManifestListenerPose,
    ManifestRawStoreReference,
    SessionManifest,
    config_snapshot_from_object_recording_config,
    manifest_relative_path,
    resolve_manifest_path,
)

RESIDUAL_BED_AMBISONIC_ORDER = 1
MIXDOWN_AMBISONIC_ORDER = 3


def manifest_listener_pose(listener_node_id: str, node_pose: NodePose | None) -> ManifestListenerPose:
    if node_pose is None:
        return ManifestListenerPose(listener_id=listener_node_id, position_site_m=(0.0, 0.0, 0.0))
    orientation = node_pose.orientation
    return ManifestListenerPose(
        listener_id=listener_node_id,
        position_site_m=tuple(float(v) for v in node_pose.position_site_m),
        yaw_deg=None if orientation is None else float(orientation.yaw_deg),
        pitch_deg=None if orientation is None else float(orientation.pitch_deg),
        roll_deg=None if orientation is None else float(orientation.roll_deg),
    )


def build_render_session_manifest(
    *,
    request: RecordingRenderRequest,
    scene: RenderedObjectScene,
    listener_node_pose: NodePose | None,
    artifacts: Sequence[RenderedArtifact],
    stem_paths: Mapping[str, Path],
    trajectory_paths: Mapping[str, Path],
    bed_path: Path | None,
    manifest_dir: Path,
    render_context: dict[str, Any],
    notes: Sequence[str],
    previous_manifest: SessionManifest | None = None,
    previous_manifest_dir: Path | None = None,
) -> SessionManifest:
    objects = tuple(
        manifest_object_entry(
            obj.trajectory,
            manifest_dir=manifest_dir,
            stem_summary=obj.stem_summary,
            stem_file=stem_paths.get(obj.source_id),
            trajectory_file=trajectory_paths.get(obj.source_id),
        )
        for obj in scene.objects
    )
    entries: dict[str, ManifestArtifactEntry] = {}
    if previous_manifest is not None and previous_manifest_dir is not None:
        rendered_formats = {artifact.export_format for artifact in artifacts}
        for name, entry in previous_manifest.artifacts.items():
            if name not in rendered_formats:
                entries[name] = _carried_over(entry, previous_manifest_dir, manifest_dir)
    entries.update({artifact.export_format: manifest_artifact_entry(artifact, manifest_dir) for artifact in artifacts})
    config_snapshot = config_snapshot_from_object_recording_config(request.config)
    config_snapshot["render"] = dict(render_context)
    return SessionManifest(
        session_id=request.session_id,
        created_ns=time.time_ns(),
        start_time_ns=int(request.start_time_ns),
        end_time_ns=int(request.end_time_ns),
        node_ids=tuple(request.node_ids),
        listener_pose=manifest_listener_pose(request.listener_node_id, listener_node_pose),
        render_backend=request.render_backend,
        is_rerender=request.is_rerender,
        config_snapshot=config_snapshot,
        objects=objects,
        bed=ManifestBedInfo(
            ambisonic_order=RESIDUAL_BED_AMBISONIC_ORDER,
            channel_count=(RESIDUAL_BED_AMBISONIC_ORDER + 1) ** 2,
            mixdown_ambisonic_order=MIXDOWN_AMBISONIC_ORDER,
            residual_bed_mic_domain=True,
            bed_file=None if bed_path is None or not bed_path.is_file() else manifest_relative_path(manifest_dir, bed_path),
        ),
        artifacts=entries,
        raw_store=None
        if request.raw_store_path is None
        else ManifestRawStoreReference(path=str(request.raw_store_path), node_ids=tuple(request.node_ids)),
        notes=tuple(notes),
    )


def _carried_over(entry: ManifestArtifactEntry, previous_dir: Path, manifest_dir: Path) -> ManifestArtifactEntry:
    if entry.path is None:
        return entry
    return replace(entry, path=manifest_relative_path(manifest_dir, resolve_manifest_path(previous_dir, entry.path)))
