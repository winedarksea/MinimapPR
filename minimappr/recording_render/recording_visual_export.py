"""COP-style visual MP4 of an object recording (the ``visual`` download).

The rendered scene has every object's per-block listener-frame directions
(``SceneObject.block_directions``). The visual shows one object at a time, so
each direction block is assigned to the object with the highest activity gain
in it (ties: the first object), and each object's trail is its active blocks
decimated to ``waypoint_interval_seconds``. Positions are listener-frame metres
(listener node at the origin); bearing-only objects sit at their nominal
render distance, as in the audio scene.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.core.recording_visual import render_recording_visual_mp4
from minimappr.object_render.listener_frame_trajectory_resampling import BlockDirectionProvenance
from minimappr.recording_render.rendered_object_scene import (
    NANOSECONDS_PER_SECOND,
    RenderedObjectScene,
    SceneObject,
)

logger = logging.getLogger(__name__)

RECORDING_VISUAL_EXTRA_KEY = "recording_visual"
RECORDING_VISUAL_FILE_SUFFIX = "_recording_visual.mp4"
# Blocks whose direction is real (interpolated or held at an activity edge); the others have none.
_DIRECTED_PROVENANCES = (BlockDirectionProvenance.INTERPOLATED, BlockDirectionProvenance.HELD_AT_ACTIVITY_EDGE)


@dataclass(frozen=True, slots=True)
class RecordingVisualExportConfig:
    """Module constants of the visual export (not operator settings).

    - ``waypoint_interval_seconds``: trail decimation; direction blocks are
      tens of ms apart, far denser than a 1080p trail can show.
    """

    enabled: bool = True
    frame_rate_hz: int = 30
    width_px: int = 1920
    height_px: int = 1080
    waypoint_interval_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.frame_rate_hz <= 0 or self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("recording visual frame rate and size must be > 0")
        if self.waypoint_interval_seconds < 0.0:
            raise ValueError("waypoint_interval_seconds must be >= 0")


@dataclass(frozen=True, slots=True)
class SceneVisualTrajectory:
    track_id: str  # the object's source_id: unique within the scene
    label: str
    waypoints: list[tuple[int, tuple[float, float, float]]]


@dataclass(frozen=True, slots=True)
class SceneVisualSlot:
    unit_track_ids: list[str | None]
    active_ranges: list[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class SceneVisualInputs:
    slot: SceneVisualSlot | None
    trajectories: list[SceneVisualTrajectory]
    samples_per_unit: int


def build_scene_visual_inputs(scene: RenderedObjectScene, config: RecordingVisualExportConfig) -> SceneVisualInputs:
    samples_per_unit = max(1, int(scene.direction_block_samples))
    unit_count = -(-scene.sample_count // samples_per_unit)
    if not scene.objects or unit_count <= 0:
        return SceneVisualInputs(None, [], samples_per_unit)
    gain_by_object_unit = np.zeros((len(scene.objects), unit_count), dtype=np.float64)
    trajectories: list[SceneVisualTrajectory] = []
    waypoint_interval_samples = int(round(config.waypoint_interval_seconds * scene.sample_rate_hz))
    for object_index, scene_object in enumerate(scene.objects):
        offsets, gains, positions = _directed_blocks(scene, scene_object)
        units = offsets // samples_per_unit
        in_scene = (units >= 0) & (units < unit_count)
        np.maximum.at(gain_by_object_unit[object_index], units[in_scene], gains[in_scene])
        trajectories.append(
            SceneVisualTrajectory(
                track_id=scene_object.source_id,
                label=(scene_object.trajectory.label or "").strip() or scene_object.source_id,
                waypoints=_decimated_waypoints(offsets, positions, waypoint_interval_samples),
            )
        )
    best_object = np.argmax(gain_by_object_unit, axis=0)
    any_active = gain_by_object_unit.max(axis=0) > 0.0
    unit_track_ids = [
        scene.objects[int(best)].source_id if active else None for best, active in zip(best_object, any_active)
    ]
    return SceneVisualInputs(SceneVisualSlot(unit_track_ids, _active_ranges(unit_track_ids, samples_per_unit)),
                             trajectories, samples_per_unit)


async def export_scene_recording_visual(
    scene: RenderedObjectScene, output_path: Path, config: RecordingVisualExportConfig
) -> Path | None:
    """Writes the MP4; None when nothing can be drawn or ffmpeg is unavailable (the caller notes it)."""
    inputs = build_scene_visual_inputs(scene, config)
    rendered = await render_recording_visual_mp4(
        output_path,
        inputs.slot,
        inputs.trajectories,
        n_samples=scene.sample_count,
        sample_rate_hz=scene.sample_rate_hz,
        samples_per_unit=inputs.samples_per_unit,
        frame_rate_hz=config.frame_rate_hz,
        width=config.width_px,
        height=config.height_px,
    )
    return output_path if rendered else None


def _directed_blocks(scene: RenderedObjectScene, scene_object: SceneObject):
    """(sample offsets on the scene timeline, activity gains, listener-frame positions) of the active, directed blocks."""
    directions = scene_object.block_directions
    keep = (directions.activity_gain > 0.0) & np.isin(directions.direction_provenance, [int(p) for p in _DIRECTED_PROVENANCES])
    offsets = np.round(
        (directions.block_times_ns[keep] - scene.start_time_ns) * scene.sample_rate_hz / NANOSECONDS_PER_SECOND
    ).astype(np.int64)
    positions = directions.listener_unit_direction[keep] * directions.listener_distance_m[keep, None]
    return offsets, directions.activity_gain[keep], positions


def _decimated_waypoints(offsets, positions, interval_samples: int) -> list[tuple[int, tuple[float, float, float]]]:
    waypoints: list[tuple[int, tuple[float, float, float]]] = []
    for offset, position in sorted(zip(offsets.tolist(), positions.tolist()), key=lambda item: item[0]):
        if waypoints and offset - waypoints[-1][0] < interval_samples:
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
