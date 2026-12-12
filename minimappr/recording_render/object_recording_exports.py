"""Every export of a rendered scene, each one isolated: one failing leaves the others.

Order: stems (+ residual bed WAV), trajectories, ADM BWF, third-order AmbiX,
IAMF (+ IAMF-in-MP4), raw-store reference, COP-style visual MP4. Each stage runs under its own
try/except and becomes a ``RenderedArtifact`` (completed / failed with the error
text / skipped when the format is not requested), which R12's manifest and the
session row (``render_status_json`` / ``render_errors_json``) record per format.
IAMF needs the third-order mix: when the AmbiX export is not requested the mix
is written to scratch for it; when the AmbiX export failed, IAMF fails with
that reason. Heavy NumPy and file work runs in worker threads.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile

from minimappr.core.object_recording_config import (
    EXPORT_FORMAT_ADM,
    EXPORT_FORMAT_AMBIX,
    EXPORT_FORMAT_IAMF,
    EXPORT_FORMAT_RAW,
    EXPORT_FORMAT_STEMS,
    EXPORT_FORMAT_TRAJECTORIES,
    ThirdOrderMixdownConfig,
)
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.export.output_conditioning import ConditionedAmbixResult
from minimappr.object_render.types import RenderedArtifact, RenderStatus
from minimappr.recording_render.adm_scene_export import AdmSceneExportConfig, export_scene_to_adm_bwf
from minimappr.recording_render.artifacts import write_object_stem_wav
from minimappr.recording_render.object_trajectory_files import write_object_trajectory_file
from minimappr.recording_render.recording_visual_export import (
    RECORDING_VISUAL_EXTRA_KEY,
    RECORDING_VISUAL_FILE_SUFFIX,
    RecordingVisualExportConfig,
    export_scene_recording_visual,
)
from minimappr.recording_render.rendered_object_scene import RenderedObjectScene
from minimappr.recording_render.third_order_scene_export import (
    ThirdOrderSceneExportConfig,
    export_scene_to_third_order_ambix,
    export_third_order_iamf,
    export_third_order_iamf_mp4,
)

logger = logging.getLogger(__name__)

IAMF_MP4_EXTRA_KEY = "iamf_mp4"
BED_WAV_SUBTYPE = "PCM_24"
BED_WAV_BYTES_PER_SAMPLE = 3
PLAIN_WAV_MAX_DATA_BYTES = 0xFFFFFFFF - 1024
BED_WRITE_CHUNK_SAMPLES = 1 << 18


@dataclass(frozen=True, slots=True)
class ObjectRecordingExportConfig:
    adm: AdmSceneExportConfig = field(default_factory=AdmSceneExportConfig)
    third_order: ThirdOrderSceneExportConfig = field(default_factory=ThirdOrderSceneExportConfig)
    iamf_mp4_enabled: bool = True
    visual: RecordingVisualExportConfig = field(default_factory=RecordingVisualExportConfig)


@dataclass(slots=True)
class SceneExportOutcome:
    artifacts: dict[str, RenderedArtifact] = field(default_factory=dict)
    stem_paths: dict[str, Path] = field(default_factory=dict)
    trajectory_paths: dict[str, Path] = field(default_factory=dict)
    bed_path: Path | None = None
    extra_paths: dict[str, Path] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def export_file_paths(exports_dir: Path, session_id: str) -> dict[str, Path]:
    return {
        EXPORT_FORMAT_ADM: exports_dir / f"{session_id}_adm.wav",
        EXPORT_FORMAT_AMBIX: exports_dir / f"{session_id}_ambix_3oa.wav",
        EXPORT_FORMAT_IAMF: exports_dir / f"{session_id}_audio.iamf",
        EXPORT_FORMAT_STEMS: exports_dir / f"{session_id}_stems",
        EXPORT_FORMAT_TRAJECTORIES: exports_dir / f"{session_id}_trajectories",
        IAMF_MP4_EXTRA_KEY: exports_dir / f"{session_id}_audio_iamf.mp4",
        RECORDING_VISUAL_EXTRA_KEY: exports_dir / f"{session_id}{RECORDING_VISUAL_FILE_SUFFIX}",
    }


async def run_export_stage(
    export_format: str, requested: bool, stage: Callable[[], Awaitable[Path]]
) -> RenderedArtifact:
    if not requested:
        return RenderedArtifact(export_format, RenderStatus.SKIPPED, None)
    try:
        return RenderedArtifact(export_format, RenderStatus.COMPLETED, await stage())
    except Exception as exc:  # each export is isolated by contract; the error is recorded, never hidden
        logger.exception("%s export failed", export_format)
        return RenderedArtifact(export_format, RenderStatus.FAILED, None, f"{type(exc).__name__}: {exc}".strip())


async def export_rendered_scene(
    scene: RenderedObjectScene,
    *,
    exports_dir: Path,
    scratch_dir: Path,
    export_formats: tuple[str, ...],
    mixdown_config: ThirdOrderMixdownConfig,
    raw_store_path: Path | None,
    config: ObjectRecordingExportConfig = ObjectRecordingExportConfig(),
    omit_unrequested: bool = False,
    site_points_by_track_id: Mapping[str, Sequence[SourceTrajectoryPoint]] | None = None,
) -> SceneExportOutcome:
    """``omit_unrequested``: a partial re-render leaves formats it did not run out of the outcome
    (their previous status and manifest entry are kept) instead of reporting them skipped.
    ``site_points_by_track_id``: the stored site-ENU solves of each live track in the render
    window; an object linked to a track gets them in its trajectory file."""
    exports_dir.mkdir(parents=True, exist_ok=True)
    paths = export_file_paths(exports_dir, scene.session_id)
    outcome = SceneExportOutcome()
    wanted = set(export_formats)

    async def stems() -> Path:
        directory = paths[EXPORT_FORMAT_STEMS]
        stem_paths = await asyncio.to_thread(_write_stems, scene, directory)
        bed_path = await asyncio.to_thread(
            write_first_order_bed_wav, scene, directory / f"{scene.session_id}_residual_bed_foa.wav"
        )
        # Published only once both are written: a failed stems export must not leave the manifest
        # pointing at stems of a half-written set.
        outcome.stem_paths, outcome.bed_path = stem_paths, bed_path
        return directory

    async def trajectories() -> Path:
        directory = paths[EXPORT_FORMAT_TRAJECTORIES]
        site_points = site_points_by_track_id or {}
        outcome.trajectory_paths = {
            obj.source_id: await asyncio.to_thread(
                write_object_trajectory_file,
                obj.trajectory,
                directory,
                site_points.get(obj.trajectory.track_id, ()) if obj.trajectory.track_id else (),
            )
            for obj in scene.objects
        }
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    async def adm() -> Path:
        report = await asyncio.to_thread(export_scene_to_adm_bwf, scene, paths[EXPORT_FORMAT_ADM], Path(scratch_dir), config.adm)
        outcome.details["adm"] = {"common_gain_db": report.common_gain_db, "object_block_counts": report.object_block_counts}
        outcome.notes.extend(f"adm: {note}" for note in report.notes)
        return report.path

    conditioned: dict[str, tuple[Path, ConditionedAmbixResult]] = {}

    async def ambix_mix(target: Path) -> Path:
        result = await asyncio.to_thread(
            export_scene_to_third_order_ambix, scene, target, mixdown_config, config.third_order
        )
        conditioned["mix"] = (target, result)
        outcome.details["third_order_mix"] = _conditioning_details(result)
        outcome.notes.extend(f"third-order mix: {note}" for note in result.gain_decision.notes)
        return target

    outcome.artifacts[EXPORT_FORMAT_STEMS] = await run_export_stage(EXPORT_FORMAT_STEMS, EXPORT_FORMAT_STEMS in wanted, stems)
    outcome.artifacts[EXPORT_FORMAT_TRAJECTORIES] = await run_export_stage(
        EXPORT_FORMAT_TRAJECTORIES, EXPORT_FORMAT_TRAJECTORIES in wanted, trajectories
    )
    outcome.artifacts[EXPORT_FORMAT_ADM] = await run_export_stage(EXPORT_FORMAT_ADM, EXPORT_FORMAT_ADM in wanted, adm)
    ambix = await run_export_stage(
        EXPORT_FORMAT_AMBIX, EXPORT_FORMAT_AMBIX in wanted, lambda: ambix_mix(paths[EXPORT_FORMAT_AMBIX])
    )
    outcome.artifacts[EXPORT_FORMAT_AMBIX] = ambix

    async def iamf() -> Path:
        if "mix" not in conditioned:
            if ambix.status is RenderStatus.FAILED:
                raise RuntimeError(f"IAMF needs the third-order AmbiX mix, which failed: {ambix.error}")
            await ambix_mix(Path(scratch_dir) / f"{scene.session_id}_ambix_3oa_for_iamf.wav")
        mix_path, mix_result = conditioned["mix"]
        await export_third_order_iamf(mix_path, mix_result, paths[EXPORT_FORMAT_IAMF], config.third_order)
        return paths[EXPORT_FORMAT_IAMF]

    outcome.artifacts[EXPORT_FORMAT_IAMF] = await run_export_stage(EXPORT_FORMAT_IAMF, EXPORT_FORMAT_IAMF in wanted, iamf)
    if outcome.artifacts[EXPORT_FORMAT_IAMF].status is RenderStatus.COMPLETED and config.iamf_mp4_enabled:
        try:
            await export_third_order_iamf_mp4(paths[EXPORT_FORMAT_IAMF], paths[IAMF_MP4_EXTRA_KEY], config.third_order)
            outcome.extra_paths[IAMF_MP4_EXTRA_KEY] = paths[IAMF_MP4_EXTRA_KEY]
        except Exception as exc:  # the .iamf stands on its own; the MP4 failure is recorded in the manifest notes
            logger.exception("IAMF-in-MP4 mux failed")
            outcome.notes.append(f"iamf: MP4 mux failed ({type(exc).__name__}: {exc}); the .iamf export is complete")

    async def raw() -> Path:
        if not Path(raw_store_path).is_dir():
            raise FileNotFoundError(f"raw store not on disk: {raw_store_path}")
        return Path(raw_store_path)

    if raw_store_path is None:
        # Never written (write-through off or failed to start): the session's raw status is R10's.
        outcome.notes.append("raw: no raw store for this session; its status is the write-through's")
    else:
        outcome.artifacts[EXPORT_FORMAT_RAW] = await run_export_stage(EXPORT_FORMAT_RAW, EXPORT_FORMAT_RAW in wanted, raw)
    if config.visual.enabled:
        await _export_visual(scene, paths[RECORDING_VISUAL_EXTRA_KEY], config.visual, outcome)
    if omit_unrequested:
        outcome.artifacts = {name: artifact for name, artifact in outcome.artifacts.items() if name in wanted}
    return outcome


async def _export_visual(
    scene: RenderedObjectScene, path: Path, config: RecordingVisualExportConfig, outcome: SceneExportOutcome
) -> None:
    """Like the IAMF MP4, an extra of the audio exports: its absence is a manifest note, never a failed render."""
    try:
        written = await export_scene_recording_visual(scene, path, config)
    except Exception as exc:
        logger.exception("recording visual failed")
        outcome.notes.append(f"visual: failed ({type(exc).__name__}: {exc})")
        return
    if written is None:
        outcome.notes.append("visual: not written (no objects to draw, or ffmpeg unavailable/failed; see the log)")
        return
    outcome.extra_paths[RECORDING_VISUAL_EXTRA_KEY] = written


def _write_stems(scene: RenderedObjectScene, directory: Path) -> dict[str, Path]:
    """Every stem placed on the bed timeline (same length and origin as the bed: DAW-aligned)."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for obj in scene.objects:
        placed = replace(obj.stem, samples=scene.stem_on_timeline(obj), start_time_ns=scene.start_time_ns)
        path = write_object_stem_wav(placed, directory)
        if path in paths.values():
            raise ValueError(f"stem file name collision for source {obj.source_id!r}: {path.name}")
        paths[obj.source_id] = path
    return paths


def write_first_order_bed_wav(scene: RenderedObjectScene, path: Path) -> Path:
    """The residual first-order AmbiX bed as 24-bit WAV (RF64 past 4 GB), written in chunks."""
    bed = scene.bed_first_order
    data_bytes = bed.shape[0] * bed.shape[1] * BED_WAV_BYTES_PER_SAMPLE
    container = "WAV" if data_bytes <= PLAIN_WAV_MAX_DATA_BYTES else "RF64"
    path.parent.mkdir(parents=True, exist_ok=True)
    with soundfile.SoundFile(path, "w", samplerate=scene.sample_rate_hz, channels=bed.shape[0],
                             subtype=BED_WAV_SUBTYPE, format=container) as handle:
        for first in range(0, bed.shape[1], BED_WRITE_CHUNK_SAMPLES):
            handle.write(np.clip(np.asarray(bed[:, first : first + BED_WRITE_CHUNK_SAMPLES], dtype=np.float32).T, -1.0, 1.0))
    return path


def _conditioning_details(result: ConditionedAmbixResult) -> dict[str, Any]:
    return {
        "integrated_loudness_lufs": result.measurement.integrated_loudness_lufs,
        "true_peak_dbtp": result.measurement.true_peak_dbtp,
        "common_gain_db": result.gain_decision.common_gain_db,
        "ceiling_limited": result.gain_decision.ceiling_limited,
        "predicted_output_loudness_lufs": result.gain_decision.predicted_output_loudness_lufs,
        "container": result.wav_report.container,
        "sample_format": result.wav_report.sample_format.value,
        "clipped_sample_count": result.wav_report.clipped_sample_count,
    }
