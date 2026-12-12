"""COP-style visual MP4 of an object recording (the ``visual`` download), rendered on demand.

Not part of the stop-time render: x264 at 1080p costs about 1.4 s per recorded
second, which would compete with the live audio path at every recording stop.
``api/recording_visual_download.py`` renders it on the first download from the
session's finished exports: the manifest's render window and each object's
trajectory file (the same listener-frame direction samples and activity
intervals the audio scene was rendered from).

Each slot block shows the object with the highest activity gain in it (ties:
the first object), and each object's trail is its active, directed blocks
decimated to ``waypoint_interval_seconds``. Positions are listener-frame metres
(listener node at the origin); bearing-only objects sit at their nominal render
distance, as in the audio scene. The visual timeline counts milliseconds
(``VISUAL_TIMELINE_RATE_HZ``): the visual needs no audio-rate resolution.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.core.recording_visual import render_recording_visual_mp4
from minimappr.object_render.listener_frame_trajectory_resampling import (
    BlockDirectionProvenance,
    resample_trajectory_to_block_times,
)
from minimappr.object_render.types import (
    ActivityInterval,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)
from minimappr.recording_render.object_trajectory_files import load_object_trajectory_document
from minimappr.recording_render.session_manifest import SessionManifest, resolve_manifest_path

logger = logging.getLogger(__name__)

RECORDING_VISUAL_FILE_SUFFIX = "_recording_visual.mp4"
VISUAL_TIMELINE_RATE_HZ = 1_000
NANOSECONDS_PER_SECOND = 1_000_000_000
# Blocks whose direction is real (interpolated or held at an activity edge); the others have none.
_DIRECTED_PROVENANCES = (BlockDirectionProvenance.INTERPOLATED, BlockDirectionProvenance.HELD_AT_ACTIVITY_EDGE)


class RecordingVisualUnavailableError(RuntimeError):
    """The session has nothing the visual can be drawn from (reason in the message)."""


@dataclass(frozen=True, slots=True)
class RecordingVisualExportConfig:
    """Module constants of the visual (not operator settings).

    - ``slot_block_seconds``: granularity of "which object is shown".
    - ``waypoint_interval_seconds``: trail decimation; a 1080p trail cannot show more.
    """

    frame_rate_hz: int = 30
    width_px: int = 1920
    height_px: int = 1080
    slot_block_seconds: float = 0.1
    waypoint_interval_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.frame_rate_hz <= 0 or self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("recording visual frame rate and size must be > 0")
        if self.slot_block_seconds <= 0.0:
            raise ValueError("slot_block_seconds must be > 0")
        if self.waypoint_interval_seconds < 0.0:
            raise ValueError("waypoint_interval_seconds must be >= 0")


@dataclass(frozen=True, slots=True)
class VisualTrajectoryInput:
    track_id: str  # the object's source_id: unique within the session
    label: str
    waypoints: list[tuple[int, tuple[float, float, float]]]


@dataclass(frozen=True, slots=True)
class VisualSlotInput:
    unit_track_ids: list[str | None]
    active_ranges: list[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class RecordingVisualInputs:
    slot: VisualSlotInput | None
    trajectories: list[VisualTrajectoryInput]
    samples_per_unit: int
    timeline_sample_count: int


def build_recording_visual_inputs(
    trajectories: Sequence[SourceTrajectory],
    *,
    start_time_ns: int,
    end_time_ns: int,
    config: RecordingVisualExportConfig,
) -> RecordingVisualInputs:
    samples_per_unit = max(1, int(round(config.slot_block_seconds * VISUAL_TIMELINE_RATE_HZ)))
    timeline_sample_count = max(0, (end_time_ns - start_time_ns) * VISUAL_TIMELINE_RATE_HZ // NANOSECONDS_PER_SECOND)
    unit_count = -(-timeline_sample_count // samples_per_unit)
    drawable = [trajectory for trajectory in trajectories if trajectory.samples and trajectory.activity_intervals]
    if not drawable or unit_count <= 0:
        return RecordingVisualInputs(None, [], samples_per_unit, timeline_sample_count)
    unit_ns = samples_per_unit * NANOSECONDS_PER_SECOND // VISUAL_TIMELINE_RATE_HZ
    block_times_ns = start_time_ns + np.arange(unit_count, dtype=np.int64) * unit_ns
    waypoint_interval_units = int(round(config.waypoint_interval_seconds * VISUAL_TIMELINE_RATE_HZ))
    gain_by_object_unit = np.zeros((len(drawable), unit_count), dtype=np.float64)
    visual_trajectories: list[VisualTrajectoryInput] = []
    for object_index, trajectory in enumerate(drawable):
        directions = resample_trajectory_to_block_times(trajectory, block_times_ns, activity_fade_ms=0.0)
        directed = (directions.activity_gain > 0.0) & np.isin(
            directions.direction_provenance, [int(provenance) for provenance in _DIRECTED_PROVENANCES]
        )
        gain_by_object_unit[object_index, directed] = directions.activity_gain[directed]
        offsets = np.flatnonzero(directed) * samples_per_unit
        positions = directions.listener_unit_direction[directed] * directions.listener_distance_m[directed, None]
        visual_trajectories.append(
            VisualTrajectoryInput(
                track_id=trajectory.source_id,
                label=(trajectory.label or "").strip() or trajectory.source_id,
                waypoints=_decimated_waypoints(offsets, positions, waypoint_interval_units),
            )
        )
    best_object = np.argmax(gain_by_object_unit, axis=0)
    any_active = gain_by_object_unit.max(axis=0) > 0.0
    unit_track_ids = [
        drawable[int(best)].source_id if active else None for best, active in zip(best_object, any_active)
    ]
    slot = VisualSlotInput(unit_track_ids, _active_ranges(unit_track_ids, samples_per_unit))
    return RecordingVisualInputs(slot, visual_trajectories, samples_per_unit, timeline_sample_count)


def load_manifest_trajectories(manifest: SessionManifest, manifest_dir: Path) -> list[SourceTrajectory]:
    """Every object's trajectory from its trajectory file; raises when the session has none."""
    if not manifest.objects:
        raise RecordingVisualUnavailableError("the recording has no objects to draw")
    missing = [entry.source_id for entry in manifest.objects if not entry.trajectory_file]
    if missing:
        raise RecordingVisualUnavailableError(
            f"objects {missing} have no trajectory file (the visual needs the trajectories export)"
        )
    return [
        _source_trajectory_from_document(load_object_trajectory_document(resolve_manifest_path(manifest_dir, entry.trajectory_file)))
        for entry in manifest.objects
    ]


def render_session_recording_visual_blocking(
    manifest: SessionManifest,
    manifest_dir: Path,
    output_path: Path,
    config: RecordingVisualExportConfig,
) -> Path:
    """Blocking entry point for a worker thread: file reads, frame drawing and the ffmpeg
    pipe all run on a private event loop in that thread, never on the server's loop."""
    return asyncio.run(render_session_recording_visual(manifest, manifest_dir, output_path, config))


async def render_session_recording_visual(
    manifest: SessionManifest,
    manifest_dir: Path,
    output_path: Path,
    config: RecordingVisualExportConfig,
) -> Path:
    """Render the session's visual MP4; raises ``RecordingVisualUnavailableError`` with the reason."""
    inputs = build_recording_visual_inputs(
        load_manifest_trajectories(manifest, manifest_dir),
        start_time_ns=manifest.start_time_ns,
        end_time_ns=manifest.end_time_ns,
        config=config,
    )
    if inputs.slot is None:
        raise RecordingVisualUnavailableError("no object has a direction sample inside its activity")
    rendered = await render_recording_visual_mp4(
        output_path,
        inputs.slot,
        inputs.trajectories,
        n_samples=inputs.timeline_sample_count,
        sample_rate_hz=VISUAL_TIMELINE_RATE_HZ,
        samples_per_unit=inputs.samples_per_unit,
        frame_rate_hz=config.frame_rate_hz,
        width=config.width_px,
        height=config.height_px,
    )
    if not rendered:
        raise RecordingVisualUnavailableError("ffmpeg is unavailable or failed (see the server log)")
    return output_path


def _source_trajectory_from_document(document: dict) -> SourceTrajectory:
    return SourceTrajectory(
        source_id=str(document["source_id"]),
        track_id=document.get("track_id"),
        node_id=str(document["node_id"]),
        origin=TrajectoryOrigin(document["origin"]),
        samples=tuple(SourceDirectionSample(**sample) for sample in document["direction_samples"]),
        activity_intervals=tuple(
            ActivityInterval(int(interval["start_ns"]), int(interval["end_ns"]))
            for interval in document.get("activity_intervals", ())
        ),
        label=document.get("label"),
        label_category=document.get("label_category"),
    )


def _decimated_waypoints(offsets, positions, interval_units: int) -> list[tuple[int, tuple[float, float, float]]]:
    waypoints: list[tuple[int, tuple[float, float, float]]] = []
    for offset, position in zip(offsets.tolist(), positions.tolist()):
        if waypoints and offset - waypoints[-1][0] < interval_units:
            continue
        waypoints.append((int(offset), (float(position[0]), float(position[1]), float(position[2]))))
    return waypoints


def _active_ranges(unit_track_ids: list[str | None], samples_per_unit: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for unit_index, track_id in enumerate(unit_track_ids):
        if track_id is None:
            continue
        start, end = unit_index * samples_per_unit, (unit_index + 1) * samples_per_unit
        if ranges and ranges[-1][1] == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    return ranges
