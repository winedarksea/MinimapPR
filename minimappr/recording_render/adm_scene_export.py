"""ADM BWF export of a rendered scene: first-order residual bed + every stem as an object.

Object trajectory blocks come from the per-block listener directions (the same
blocks the third-order encoder uses). Only active blocks are written; runs of
contiguous blocks whose direction stays within ``direction_merge_tolerance_deg``
of the run's first block merge into one audioBlockFormat (a 30-minute perched
bird is a handful of blocks, not 170 000). The R7 writer holds the last position
across silent gaps, where the stem is gated to zero. Distance is written as 1.0
(R7's unit-distance policy: a single tetra does not observe range, and a polar
distance below 1 widens the source in the EBU renderer).

One common gain keeps the file under the writer's peak limit; it is applied to
bed and objects together (never per object) and reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from minimappr.export.adm_bwf_writer import (
    AdmBwfWriterConfig,
    AdmObjectInput,
    AdmObjectTrajectoryBlock,
    write_adm_bwf_file,
)
from minimappr.object_render.listener_frame_trajectory_resampling import ResampledSourceTrajectory
from minimappr.recording_render.rendered_object_scene import RenderedObjectScene, SceneObject


@dataclass(frozen=True, slots=True)
class AdmSceneExportConfig:
    """``direction_merge_tolerance_deg``: max angle from a merged run's first block (well under
    the 5 deg direction acceptance). ``peak_headroom``: target peak after the common gain, a hair
    under the writer's limit so 24-bit rounding can never touch it."""

    direction_merge_tolerance_deg: float = 0.5
    peak_headroom: float = 0.999
    writer: AdmBwfWriterConfig = field(default_factory=AdmBwfWriterConfig)


@dataclass(frozen=True, slots=True)
class AdmSceneExportReport:
    path: Path
    common_gain_db: float
    object_block_counts: dict[str, int]
    notes: tuple[str, ...]


def adm_trajectory_blocks(
    directions: ResampledSourceTrajectory,
    *,
    scene_start_time_ns: int,
    sample_rate_hz: int,
    block_samples: int,
    total_frames: int,
    merge_tolerance_deg: float,
) -> list[AdmObjectTrajectoryBlock]:
    """Merged constant-direction spans over the active blocks (seconds from programme start)."""
    centres = (directions.block_times_ns - scene_start_time_ns) * sample_rate_hz / 1e9
    starts = np.clip(np.round(centres - block_samples / 2.0), 0, total_frames).astype(np.int64)
    ends = np.clip(np.round(centres + block_samples / 2.0), 0, total_frames).astype(np.int64)
    azimuths, elevations = directions.listener_azimuth_deg, directions.listener_elevation_deg
    cos_tolerance = math.cos(math.radians(merge_tolerance_deg))
    blocks: list[AdmObjectTrajectoryBlock] = []
    run_first: int | None = None
    run_end = 0
    for index in range(directions.block_count):
        if directions.activity_gain[index] <= 0.0 or ends[index] <= starts[index]:
            run_first = _close_run(blocks, directions, run_first, run_end, azimuths, elevations, sample_rate_hz, starts)
            continue
        if run_first is not None:
            same_direction = float(directions.listener_unit_direction[run_first] @ directions.listener_unit_direction[index]) >= cos_tolerance
            same_observation = bool(directions.distance_observed[run_first]) == bool(directions.distance_observed[index])
            if starts[index] == run_end and same_direction and same_observation:
                run_end = int(ends[index])
                continue
            run_first = _close_run(blocks, directions, run_first, run_end, azimuths, elevations, sample_rate_hz, starts)
        run_first, run_end = index, int(ends[index])
    _close_run(blocks, directions, run_first, run_end, azimuths, elevations, sample_rate_hz, starts)
    if not blocks and directions.block_count:
        # A source with no active block is silent; it still needs one block to be a valid object.
        blocks.append(AdmObjectTrajectoryBlock(0.0, total_frames / sample_rate_hz, float(azimuths[0]),
                                               float(elevations[0]), float(directions.listener_distance_m[0]),
                                               bool(directions.distance_observed[0])))
    return blocks


def _close_run(blocks, directions, run_first, run_end, azimuths, elevations, sample_rate_hz, starts) -> None:
    if run_first is None:
        return None
    start_frame = int(starts[run_first])
    blocks.append(
        AdmObjectTrajectoryBlock(
            start_s=start_frame / sample_rate_hz,
            duration_s=(run_end - start_frame) / sample_rate_hz,
            azimuth_deg=float(azimuths[run_first]),
            elevation_deg=float(elevations[run_first]),
            distance_m=float(directions.listener_distance_m[run_first]),
            distance_observed=bool(directions.distance_observed[run_first]),
        )
    )
    return None


def export_scene_to_adm_bwf(
    scene: RenderedObjectScene,
    output_path: Path,
    scratch_dir: Path,
    config: AdmSceneExportConfig = AdmSceneExportConfig(),
) -> AdmSceneExportReport:
    """Blocking (NumPy + file I/O); callers run it in a worker thread. A gain-scaled copy of
    the bed and stems, when needed, goes to memmaps in ``scratch_dir`` (removed afterwards)."""
    stems = {obj.source_id: scene.stem_on_timeline(obj) for obj in scene.objects}
    peak = max([_peak(scene.bed_first_order)] + [_peak(samples) for samples in stems.values()])
    if not math.isfinite(peak):
        raise ValueError("scene contains non-finite samples")
    gain = 1.0 if peak <= config.peak_headroom * config.writer.peak_limit else config.peak_headroom * config.writer.peak_limit / peak
    notes = ["object distance written as 1.0 (unit-distance policy)"]
    bed = scene.bed_first_order
    scaled_paths: list[Path] = []
    if gain != 1.0:
        notes.append(f"common gain {20 * math.log10(gain):.2f} dB applied to bed and objects (peak {peak:.3f})")
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
        scaled_paths = [Path(scratch_dir) / f"adm_scaled_{index}.npy" for index in range(len(stems) + 1)]
        bed = _scaled_copy(bed, gain, scaled_paths[0])
        stems = {
            source_id: _scaled_copy(samples, gain, path)
            for (source_id, samples), path in zip(stems.items(), scaled_paths[1:], strict=True)
        }
    objects = [
        AdmObjectInput(
            name=_adm_object_name(obj),
            mono_samples=stems[obj.source_id],
            trajectory_blocks=adm_trajectory_blocks(
                obj.block_directions,
                scene_start_time_ns=scene.start_time_ns,
                sample_rate_hz=scene.sample_rate_hz,
                block_samples=scene.direction_block_samples,
                total_frames=scene.sample_count,
                merge_tolerance_deg=config.direction_merge_tolerance_deg,
            ),
        )
        for obj in scene.objects
    ]
    try:
        result = write_adm_bwf_file(output_path, bed, objects, scene.sample_rate_hz, config.writer)
    finally:
        del bed, stems, objects
        for path in scaled_paths:
            path.unlink(missing_ok=True)
    return AdmSceneExportReport(
        path=result.output_path,
        common_gain_db=20.0 * math.log10(gain),
        object_block_counts=dict(result.object_block_counts),
        notes=tuple(notes),
    )


def _adm_object_name(scene_object: SceneObject) -> str:
    label = scene_object.trajectory.label
    return f"{scene_object.source_id} ({label})" if label else scene_object.source_id


def _peak(samples: np.ndarray, chunk_samples: int = 1 << 20) -> float:
    if samples.size == 0:
        return 0.0
    flat_length = samples.shape[-1]
    return max(float(np.max(np.abs(samples[..., i : i + chunk_samples]))) for i in range(0, flat_length, chunk_samples))


def _scaled_copy(samples: np.ndarray, gain: float, scratch_path: Path, chunk_samples: int = 1 << 20) -> np.ndarray:
    """``samples * gain`` (1-D or 2-D, time last) into a memmap, chunk by chunk."""
    scaled = np.lib.format.open_memmap(scratch_path, mode="w+", dtype=np.float32, shape=samples.shape)
    for first in range(0, samples.shape[-1], chunk_samples):
        scaled[..., first : first + chunk_samples] = samples[..., first : first + chunk_samples] * np.float32(gain)
    scaled.flush()
    return scaled
