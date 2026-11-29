"""Render the drone flyby gate scenes once per run, with their audibility.

Writes the dataset-derived WAVs and segmented scene copies into
``<work>/scenes``, renders each scene (and each flyby's drone-only companion)
with ``minimappr-sim``, and measures when each flyby is audible against the
ambient-only scene. Both backends then replay the same bundles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.calibration.bundle import load_bundle
from minimappr.sim.drone_flyby_audibility import AudibilityTimeline, audibility_timeline
from minimappr.sim.drone_flyby_audio_assets import (
    FlybyDatasetUnavailable,
    load_scene_dictionary,
    materialise_flyby_scene,
    write_flyby_source_wavs,
)
from minimappr.sim.drone_flyby_gate_config import (
    AMBIENT_ONLY_SCENE,
    DRONE_INDIVIDUAL_ID,
    DroneFlybyGateConfig,
    FlybyScene,
    FlybySceneKind,
    drone_dataset_directory,
)
from minimappr.sim.drone_flyby_scoring import closest_approach_m, trajectory_speed_mps
from minimappr.sim.use_case_replay_bridge import render_scenario_bundle

SCENE_DIRECTORY_NAME = "scenes"
BUNDLE_SUFFIX = ".zip"


@dataclass(frozen=True, slots=True)
class FlybyGeometry:
    # From the array centroid (mean node position).
    closest_approach_m: float
    speed_mps: float


@dataclass(frozen=True, slots=True)
class PreparedFlybyScene:
    scene: FlybyScene
    bundle_path: Path
    sample_rate_hz: int
    duration_seconds: float
    geometry: FlybyGeometry | None
    audibility: AudibilityTimeline | None


def flyby_geometry(scene_dictionary: dict) -> FlybyGeometry:
    drone = next(source for source in scene_dictionary["sources"] if source["individual_id"] == DRONE_INDIVIDUAL_ID)
    centroid = np.mean([device["position_m"] for device in scene_dictionary["devices"]], axis=0)
    return FlybyGeometry(
        closest_approach_m=closest_approach_m(drone["trajectory"], centroid),
        speed_mps=trajectory_speed_mps(drone["trajectory"]),
    )


def shared_scene_duration_seconds(scenes: Sequence[FlybyScene]) -> float:
    """The scenes' common duration: the ambient-only scene is every flyby's noise reference."""
    durations = {float(load_scene_dictionary(scene.scenario_path)["duration_s"]) for scene in scenes}
    if len(durations) != 1:
        raise ValueError(f"drone flyby scenes must share one duration, got {sorted(durations)}")
    return durations.pop()


def prepare_flyby_scenes(
    scenes: Sequence[FlybyScene], work_directory: Path, config: DroneFlybyGateConfig
) -> list[PreparedFlybyScene]:
    """Render ``scenes`` (plus the ambient-only reference) and measure audibility."""
    dataset_directory = drone_dataset_directory()
    if not dataset_directory.is_dir():
        raise FlybyDatasetUnavailable(f"drone dataset {dataset_directory} is absent")
    scene_directory = work_directory / SCENE_DIRECTORY_NAME
    rendered_scenes = list(dict.fromkeys([*scenes, AMBIENT_ONLY_SCENE]))
    duration_seconds = shared_scene_duration_seconds(rendered_scenes)
    write_flyby_source_wavs(scene_directory, dataset_directory, duration_seconds, config.assets)
    bundle_paths: dict[FlybyScene, Path] = {}
    companion_paths: dict[FlybyScene, Path] = {}
    for scene in rendered_scenes:
        materialised = materialise_flyby_scene(scene, scene_directory, config.assets)
        bundle_paths[scene] = render_scenario_bundle(
            materialised.scenario_path, materialised.scenario_path.with_suffix(BUNDLE_SUFFIX)
        )
        if materialised.companion_scenario_path is not None:
            companion_paths[scene] = render_scenario_bundle(
                materialised.companion_scenario_path, materialised.companion_scenario_path.with_suffix(BUNDLE_SUFFIX)
            )
    ambient_bundle = load_bundle(bundle_paths[AMBIENT_ONLY_SCENE])
    prepared = []
    for scene in scenes:
        dictionary = load_scene_dictionary(scene.scenario_path)
        is_flyby = scene.kind is FlybySceneKind.FLYBY
        prepared.append(
            PreparedFlybyScene(
                scene=scene,
                bundle_path=bundle_paths[scene],
                sample_rate_hz=int(dictionary["sample_rate_hz"]),
                duration_seconds=duration_seconds,
                geometry=flyby_geometry(dictionary) if is_flyby else None,
                audibility=audibility_timeline(load_bundle(companion_paths[scene]), ambient_bundle, config.audibility)
                if is_flyby
                else None,
            )
        )
    return prepared
