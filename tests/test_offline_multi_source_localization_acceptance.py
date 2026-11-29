"""M7 acceptance: offline localizer + cross-span linking on simulated single-tetra scenes.

Scenes: M5's ``sep_two_birds_060deg`` (real robin + tanager clips, 60 deg apart, birds at node
height) and the probe-D overlap scene ``onset_single_tetra_overlap`` rendered at 48 kHz
(synthetic 2 kHz sweep + 4.2 kHz trill, birds ~10 deg above the node, ground R = 0.5).
Gate per source (M4 ``score_multi_source_trajectories``): tracked, median azimuth error
<= 5 deg, activity IoU >= 0.7, and median great-circle error <= 5 deg -- except in the overlap
scene, where elevation is reported and only bounded at 12 deg: the ground image arrives
~2.6 ms after the direct path, inside every 80 ms onset frame, and pulls the LM-refined
elevation ~8-10 deg low for the sustained sweep and for mid-trill note onsets (probe D; the
same scene with ground off scores 0.7 / 0.3 deg great-circle). Runtime is gated on process CPU
time with 2x headroom over the 0.1 target because the test machine is shared.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from minimappr.config import Settings
from minimappr.core.offline_multi_source_localization import in_memory_audio_blocks, localize_offline_node_sources
from minimappr.core.offline_source_track_linking import OfflineSourceTrack, link_offline_source_tracks
from minimappr.sim.separation.trajectory_scoring import SourceDirectionTrajectory, score_multi_source_trajectories

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAP_SCENARIO = REPO_ROOT / "minimappr-sim" / "scenarios" / "onset_single_tetra_overlap.toml"
SEPARATION_SCENE_ID = "sep_two_birds_060deg"
THREE_BIRD_SCENE_ID = "sep_three_birds"
MOVING_AND_PERCHED_SCENE_ID = "sep_moving_and_perched"
SAME_SPECIES_SCENE_ID = "sep_same_species_pair"
# Held-out scenes whose activity IoU is gated (M7b); the others report it. same_species_pair's second
# sparrow measures ~0.42: its first notes start under the first sparrow's identical song, so their
# onsets are masked and activity only starts at its first unmasked note (onset-anchored activity).
ACTIVITY_GATED_HELD_OUT_SCENES = {MOVING_AND_PERCHED_SCENE_ID}
NANOSECONDS_PER_SECOND = 1e9
PCM16_FULL_SCALE = 32767.0
BLOCK_SAMPLE_COUNT = 4800
RENDER_TIMEOUT_SECONDS = 300.0
TRUTH_TRAJECTORY_STEP_SECONDS = 0.05
MEDIAN_AZIMUTH_GATE_DEG = 5.0
MEDIAN_GREAT_CIRCLE_GATE_DEG = 5.0
GROUND_BIASED_ELEVATION_BOUND_DEG = 12.0
ACTIVITY_IOU_GATE = 0.7
CPU_REAL_TIME_FACTOR_GATE = 0.2
# Scenes whose elevation carries the probe-D ground-image bias (birds above a reflective ground).
GROUND_BIASED_SCENES = {"onset_single_tetra_overlap"}


@dataclass(frozen=True)
class SingleNodeScene:
    name: str
    samples: np.ndarray  # (channels, n)
    sample_rate_hz: int
    audio_start_time_ns: int
    microphone_offsets_m: np.ndarray
    true_trajectories: dict[str, SourceDirectionTrajectory]
    sound_speed_mps: float


def _event_emission_positions(event: dict) -> tuple[np.ndarray, np.ndarray]:
    """Emission times (ns) and positions across an event: its two ends for a static source, and
    for a trajectory source (``sep_moving_and_perched``) every TRUTH_TRAJECTORY_STEP_SECONDS,
    linearly between the waypoints (the simulator's interpolation)."""
    geometry = event.get("geometry") or {}
    if geometry.get("type") != "trajectory":
        position = np.asarray(event["position_m"], dtype=np.float64)
        return np.array([event["start_ns"], event["end_ns"]], dtype=np.float64), np.vstack([position, position])
    waypoint_ns = np.array([point["t_ns"] for point in geometry["waypoints"]], dtype=np.float64)
    waypoints = np.array([point["position_m"] for point in geometry["waypoints"]], dtype=np.float64)
    step_ns = TRUTH_TRAJECTORY_STEP_SECONDS * NANOSECONDS_PER_SECOND
    emission_ns = np.append(np.arange(event["start_ns"], event["end_ns"], step_ns), event["end_ns"])
    positions = np.column_stack([np.interp(emission_ns, waypoint_ns, waypoints[:, axis]) for axis in range(3)])
    return emission_ns, positions


def load_single_node_scene(name: str, bundle_path: Path) -> SingleNodeScene:
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        truth = json.loads(archive.read("ground_truth.json"))
        node = manifest["nodes"][0]
        sample_rate_hz, pcm = wavfile.read(io.BytesIO(archive.read(node["audio_file"])))
    if any(float(value) for value in (node.get("orientation") or {}).values()):
        raise ValueError("scene node must be unrotated (node-local == ENU)")
    offsets = np.asarray(node["sensor_offsets_m"], dtype=np.float64)
    centroid = np.asarray(node["position_m"], dtype=np.float64) + offsets.mean(axis=0)
    sound_speed = float(manifest["environment"]["speed_of_sound_mps"])
    audio_start_ns = int(node["audio_start_time_ns"])
    events: dict[str, list[dict]] = {}
    for event in truth["events"]:
        if not event["is_echo_source"]:
            events.setdefault(event["individual_id"], []).append(event)
    trajectories = {}
    for source_id, source_events in events.items():
        intervals, times, directions = [], [], []
        for event in sorted(source_events, key=lambda item: item["start_ns"]):
            emission_ns, positions = _event_emission_positions(event)
            source_offsets = positions - centroid
            arrival_s = (emission_ns - audio_start_ns) / NANOSECONDS_PER_SECOND + np.linalg.norm(source_offsets, axis=1) / sound_speed
            intervals.append((float(arrival_s[0]), float(arrival_s[-1])))
            times += list(arrival_s)
            directions += list(source_offsets)
        trajectory = SourceDirectionTrajectory.from_enu_positions(
            np.asarray(times), np.asarray(directions), np.zeros(3), tuple(intervals)
        )
        trajectories[source_id] = trajectory
    samples = np.atleast_2d(pcm.T).astype(np.float64) / PCM16_FULL_SCALE
    return SingleNodeScene(name, samples, int(sample_rate_hz), audio_start_ns, offsets, trajectories, sound_speed)


def estimated_trajectory(track: OfflineSourceTrack, audio_start_ns: int) -> SourceDirectionTrajectory:
    times = np.array([(bearing.time_ns - audio_start_ns) / NANOSECONDS_PER_SECOND for bearing in track.bearings])
    return SourceDirectionTrajectory(
        times,
        np.array([bearing.azimuth_deg for bearing in track.bearings]),
        np.array([bearing.elevation_deg for bearing in track.bearings]),
        tuple(
            ((interval.start_ns - audio_start_ns) / NANOSECONDS_PER_SECOND,
             (interval.end_ns - audio_start_ns) / NANOSECONDS_PER_SECOND)
            for interval in track.activity_intervals
        ),
    )


def run_offline_localizer(scene: SingleNodeScene):
    settings = Settings()
    localization = localize_offline_node_sources(
        node_id="tetra-a",
        audio_blocks=in_memory_audio_blocks(
            scene.samples, start_time_ns=scene.audio_start_time_ns, sample_rate_hz=scene.sample_rate_hz,
            block_sample_count=BLOCK_SAMPLE_COUNT,
        ),
        microphone_positions_node_local_m=scene.microphone_offsets_m,
        sample_rate_hz=scene.sample_rate_hz,
        sound_speed_mps=scene.sound_speed_mps,
        base_onset_clustering_config=settings.onset_srp_clustering_config(),
    )
    linking = link_offline_source_tracks(localization)
    estimates = {track.track_id: estimated_trajectory(track, scene.audio_start_time_ns) for track in linking.confirmed_tracks}
    return localization, linking, score_multi_source_trajectories(estimates, scene.true_trajectories)


def render_overlap_scene_48k(directory: Path, seed: int) -> Path:
    from minimappr.sim import sim_scenario_scoring

    scenario = directory / "onset_single_tetra_overlap_48k.toml"
    if not scenario.exists():
        text = OVERLAP_SCENARIO.read_text(encoding="utf-8")
        scenario.write_text(re.sub(r"(?m)^sample_rate_hz\s*=\s*\d+", "sample_rate_hz = 48000", text), encoding="utf-8")
    return sim_scenario_scoring.render_scenario(scenario, directory / f"overlap_48k_seed{seed}.zip", seed=seed)


def render_separation_scene(directory: Path, scene_id: str = SEPARATION_SCENE_ID) -> Path:
    from minimappr.sim.separation.separation_scene_catalog import scene_by_id
    from minimappr.sim.separation.separation_scene_rendering import render_scene_bundle, resolve_sim_binary

    return render_scene_bundle(scene_by_id(scene_id), directory, resolve_sim_binary(), RENDER_TIMEOUT_SECONDS)


def _sim_binary_or_skip() -> None:
    from minimappr.sim.separation.separation_scene_rendering import resolve_sim_binary

    try:
        resolve_sim_binary()
    except FileNotFoundError as error:
        pytest.skip(str(error))


def assert_scene_passes(scene: SingleNodeScene, score, localization) -> None:
    assert not score.unmatched_true_source_ids, f"{scene.name}: untracked sources {score.unmatched_true_source_ids}"
    for pair in score.matched_pairs:
        result = pair.score
        label = f"{scene.name}/{pair.true_source_id}"
        assert result.median_absolute_azimuth_error_deg <= MEDIAN_AZIMUTH_GATE_DEG, (label, result)
        assert result.activity_iou >= ACTIVITY_IOU_GATE, (label, result)
        if scene.name in GROUND_BIASED_SCENES:
            assert result.median_absolute_elevation_error_deg <= GROUND_BIASED_ELEVATION_BOUND_DEG, (label, result)
        else:
            assert result.median_great_circle_error_deg <= MEDIAN_GREAT_CIRCLE_GATE_DEG, (label, result)
    assert localization.cpu_real_time_factor <= CPU_REAL_TIME_FACTOR_GATE, localization.cpu_real_time_factor


@pytest.fixture(scope="module")
def render_directory(tmp_path_factory) -> Path:
    _sim_binary_or_skip()
    return tmp_path_factory.mktemp("m7_offline_scenes")


@pytest.mark.parametrize("seed", [0, 3])
def test_overlap_scene_both_sources_tracked(render_directory: Path, seed: int) -> None:
    scene = load_single_node_scene("onset_single_tetra_overlap", render_overlap_scene_48k(render_directory, seed))
    localization, linking, score = run_offline_localizer(scene)
    assert_scene_passes(scene, score, localization)
    assert score.overall_id_consistency_fraction >= 0.9


def test_two_birds_sixty_degree_scene_both_sources_tracked(render_directory: Path) -> None:
    scene = load_single_node_scene(SEPARATION_SCENE_ID, render_separation_scene(render_directory))
    localization, linking, score = run_offline_localizer(scene)
    assert_scene_passes(scene, score, localization)
    assert score.overall_id_consistency_fraction >= 0.9


def test_three_bird_scene_tracks_every_source(render_directory: Path) -> None:
    """Held-out regression (not an M7 acceptance scene): the robin sings one 1.8 s song inside a
    single span, confirmed by its onsets alone. Directions are gated; activity IoU is not (the
    sparrow's measured 0.48 is a known activity-follow shortfall, reported in the M7 review)."""
    scene = load_single_node_scene(THREE_BIRD_SCENE_ID, render_separation_scene(render_directory, THREE_BIRD_SCENE_ID))
    _, linking, score = run_offline_localizer(scene)
    assert not score.unmatched_true_source_ids, score.unmatched_true_source_ids
    assert len(linking.confirmed_tracks) == len(scene.true_trajectories)
    for pair in score.matched_pairs:
        assert pair.score.median_absolute_azimuth_error_deg <= MEDIAN_AZIMUTH_GATE_DEG, (pair.true_source_id, pair.score)
        assert pair.score.median_great_circle_error_deg <= MEDIAN_GREAT_CIRCLE_GATE_DEG, (pair.true_source_id, pair.score)


@pytest.mark.parametrize("scene_id", [MOVING_AND_PERCHED_SCENE_ID, SAME_SPECIES_SCENE_ID])
def test_held_out_scene_tracks_every_source_once(render_directory: Path, scene_id: str) -> None:
    """M7b: the tanager flying 120 -> 60 deg (~17 deg/s) stays one track (fragment stitching); the same-species
    pair keeps two tracks. Truth for the moving bird follows its waypoints (``_event_emission_positions``)."""
    scene = load_single_node_scene(scene_id, render_separation_scene(render_directory, scene_id))
    _, linking, score = run_offline_localizer(scene)
    assert not score.unmatched_true_source_ids, score.unmatched_true_source_ids
    assert len(linking.confirmed_tracks) == len(scene.true_trajectories), linking.confirmed_tracks
    for pair in score.matched_pairs:
        assert pair.score.median_absolute_azimuth_error_deg <= MEDIAN_AZIMUTH_GATE_DEG, (pair.true_source_id, pair.score)
        if scene_id in ACTIVITY_GATED_HELD_OUT_SCENES:
            assert pair.score.activity_iou >= ACTIVITY_IOU_GATE, (pair.true_source_id, pair.score)
