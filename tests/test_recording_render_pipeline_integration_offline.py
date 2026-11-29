"""R13: the default trajectory source (M7 offline localizer) inside the pipeline, on a real-clip sim scene.

M5's ``sep_two_birds_060deg`` (robin + tanager field clips, one unrotated tetra)
is written through the raw store and rendered with no injected trajectories:
the pipeline must localize both birds itself, render each as an object, and the
encoded bearings (the per-object listener trajectories the third-order encoder
and ADM use) must be within 5 deg of the truth (median, signed azimuth reported).
Skips when the simulator binary is unavailable.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from minimappr.recording_render.object_trajectory_files import load_object_trajectory_document
from minimappr.recording_render.session_manifest import load_session_manifest
from minimappr.sim.separation.trajectory_scoring import SourceDirectionTrajectory, score_multi_source_trajectories
from tests.recording_render_integration_support import (
    FakeRecordingStorage,
    build_pipeline,
    raw_store_session_record,
    write_raw_store,
)
from tests.test_offline_multi_source_localization_acceptance import load_single_node_scene, render_separation_scene

NODE_ID = "tetra-a"
NANOSECONDS_PER_SECOND = 1e9
MEDIAN_AZIMUTH_GATE_DEG = 5.0


def _estimated(document: dict, audio_start_ns: int) -> SourceDirectionTrajectory:
    samples = document["direction_samples"]
    return SourceDirectionTrajectory(
        np.array([(s["time_ns"] - audio_start_ns) / NANOSECONDS_PER_SECOND for s in samples]),
        np.array([s["listener_azimuth_deg"] for s in samples]),
        np.array([s["listener_elevation_deg"] for s in samples]),
        tuple(((i["start_ns"] - audio_start_ns) / NANOSECONDS_PER_SECOND, (i["end_ns"] - audio_start_ns) / NANOSECONDS_PER_SECOND)
              for i in document["activity_intervals"]),
    )


def test_pipeline_localizes_and_renders_both_birds_from_the_raw_store(tmp_path, capsys):
    from minimappr.sim.separation.separation_scene_rendering import resolve_sim_binary

    try:
        resolve_sim_binary()
    except FileNotFoundError as error:
        pytest.skip(str(error))
    scene = load_single_node_scene("sep_two_birds_060deg", render_separation_scene(tmp_path / "scenes"))
    usable = scene.samples.shape[1] - scene.samples.shape[1] % 960
    raw_store_path = tmp_path / "raw" / "rec-offline"
    write_raw_store(raw_store_path, {NODE_ID: scene.samples[:, :usable].astype(np.float32)},
                    start_time_ns=scene.audio_start_time_ns)
    storage = FakeRecordingStorage(node_rows={NODE_ID: {
        "position_m": [0.0, 0.0, 0.0], "orientation": {}, "sensor_offsets_m": scene.microphone_offsets_m.tolist(),
    }})
    record = raw_store_session_record("rec-offline", NODE_ID, tmp_path / "captures", raw_store_path,
                                      usable / scene.sample_rate_hz, start_time_ns=scene.audio_start_time_ns)
    outcome = asyncio.run(build_pipeline(storage).run(record))

    manifest = load_session_manifest(record.manifest_path)
    assert manifest.config_snapshot["render"]["trajectory_provider"] == "offline_onset_localizer"
    assert record.object_count >= 2, manifest.notes
    estimates = {
        entry.source_id: _estimated(load_object_trajectory_document(record.manifest_path.parent / entry.trajectory_file),
                                    scene.audio_start_time_ns)
        for entry in manifest.objects
    }
    assert all(entry.trajectory_origin == "offline_onset_localizer" and not entry.distance_observed for entry in manifest.objects)
    score = score_multi_source_trajectories(estimates, scene.true_trajectories)
    assert not score.unmatched_true_source_ids
    with capsys.disabled():
        for pair in score.matched_pairs:
            print(f"\nR13 offline-localized object [{pair.true_source_id}] median |az| "
                  f"{pair.score.median_absolute_azimuth_error_deg:.2f} deg, median great-circle "
                  f"{pair.score.median_great_circle_error_deg:.2f} deg, activity IoU {pair.score.activity_iou:.2f}")
    for pair in score.matched_pairs:
        assert pair.score.median_absolute_azimuth_error_deg <= MEDIAN_AZIMUTH_GATE_DEG, pair
    assert record.render_status["stems"] == "completed" and record.render_status["adm"] == "completed"
    assert outcome.result.object_count == record.object_count
