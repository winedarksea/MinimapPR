"""R11 acceptance: two tetra nodes, one bird flying from node A to node B (minimappr-sim ``--stems``).

The bird's per-node stems go through the R6 raw store as GPS-PPS-stamped
960-sample frames (node A loses three frames while the bird is beside it),
come back through ``TimelineBlockReader``, and one capsule per node is the mono
stem, placed at that capsule's exact site position (stands in for the R4
extractor, whose stems are distortionless at the capsule centroid; a capsule
*mean* is not a pure delay above ~2 kHz, its comb response depends on the
source direction and biases the lag by up to ~0.7 samples). Nearest-node
selection + alignment render the listener timeline at node A's reference
capsule; ground truth is that capsule's own unquantised stem. Every stretch rendered from the
far node B must match it within 1 sample of cross-correlation lag.
"""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from minimappr.object_render.cross_node_alignment import align_stems_to_listener_timeline, node_time_quality_summary
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    TimedSitePosition,
    listener_pose_for_node,
)
from minimappr.object_render.nearest_node_selection import (
    NearestNodeSelection,
    NodeSelectionReason,
    NodeSelectionSegment,
    node_coverage_from_timeline_blocks,
    select_nearest_node_segments,
)
from minimappr.object_render.source_propagation_timing import (
    NANOSECONDS_PER_SECOND,
    SourcePositionTrack,
    SourcePropagationConfig,
    SourcePropagationModel,
)
from minimappr.recording_store import RawRecordingStoreReader, RawRecordingStoreWriter, TimelineBlockReader
from minimappr.sim.separation.separation_scene_rendering import resolve_sim_binary
from minimappr.sim.separation.stem_bundle import load_stem_bundle
from tests.cross_node_render_test_support import cross_correlation_lag_samples, mono_stem
from tests.recording_store_test_support import FRAME_SAMPLES, append_node_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIP = REPO_ROOT / "tests/fixtures/field_audio/scta_song_xc795439.wav"
SOURCE_ID = "scta-1"
NODE_IDS = ("tetra-a", "tetra-b")
LOST_FRAME_SLOTS_NODE_A = (40, 41, 42)  # 0.80-0.86 s, while the bird is ~5-10 m from A
REFERENCE_CAPSULE_INDEX = 0
LISTENER_WINDOW_SECONDS = (0.05, 3.70)
LAG_WINDOW_SECONDS = 0.1
MAX_ABS_LAG_SAMPLES = 1.0  # plan acceptance
# Measured 0.014 samples worst case (2026-11-29); a regression well inside the acceptance still fails.
REGRESSION_MAX_ABS_LAG_SAMPLES = 0.1

SCENARIO_TOML = f"""
name = "r11_two_node_flyby"
seed = 20261129
duration_s = 4.0
sample_rate_hz = 48000

[site]
origin_lat = 45.0
origin_lon = -93.0
origin_alt_m = 250.0
start_time_ns = 1763700000000000000

[environment]
temperature_c = 18.0
humidity_fraction = 0.6

[ground]
enabled = false

[ambient_noise]
level_db_spl = 20.0

[[devices]]
device_id = "tetra-a"
kind = "sirith_tetra"
position_m = [0.0, 0.0, 1.5]

[[devices]]
device_id = "tetra-b"
kind = "sirith_tetra"
position_m = [60.0, 0.0, 1.5]

[[sources]]
individual_id = "{SOURCE_ID}"
species = "Scarlet Tanager"
label_category = "bird"
position_m = [5.0, 5.0, 3.0]
trajectory = [[0.0, 5.0, 5.0, 3.0], [4.0, 55.0, 5.0, 3.0]]

[[sources.calls]]
start_s = 0.2
level_db_spl_at_1m = 95.0
event_id = "scta-1-call"
generator = {{ kind = "wav_file", path = "{CLIP}", trim_start_s = 0.4, max_duration_s = 3.6 }}
"""


@pytest.fixture(scope="module")
def two_node_scene(tmp_path_factory):
    try:
        binary = resolve_sim_binary()
    except FileNotFoundError as error:
        pytest.skip(str(error))
    if not CLIP.exists():
        pytest.skip(f"{CLIP} missing")
    work = tmp_path_factory.mktemp("r11_sim")
    scenario = work / "two_node.toml"
    scenario.write_text(SCENARIO_TOML)
    bundle_path = work / "two_node.zip"
    subprocess.run([str(binary), "render-bundle", "--scenario", str(scenario), "--out", str(bundle_path),
                    "--stored", "--stems"], check=True, capture_output=True, timeout=120)
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    stems = load_stem_bundle(bundle_path)
    return work, manifest, stems


def _store_bird_stems_as_raw_frames(work, manifest, stems):
    """Per-node bird stems -> R6 raw store frames stamped from each node's packet start time."""
    node_channels = {node["node_id"]: node["channel_sensor_ids"] for node in manifest["nodes"]}
    writer = RawRecordingStoreWriter(session_id="r11", session_directory=work / "raw", node_channel_map=node_channels)
    writer.start()
    rate = int(manifest["nodes"][0]["sample_rate_hz"])
    for node in manifest["nodes"]:
        audio = stems.source_stem(node["node_id"], SOURCE_ID)
        for slot in range(audio.shape[1] // FRAME_SAMPLES):
            if node["node_id"] == "tetra-a" and slot in LOST_FRAME_SLOTS_NODE_A:
                continue
            start_ns = int(node["audio_start_time_ns"]) + slot * FRAME_SAMPLES * NANOSECONDS_PER_SECOND // rate
            frame = audio[:, slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES]
            append_node_frame(writer, node["channel_sensor_ids"], start_ns, frame, time_quality="gps_locked")
    status = writer.close(timeout_seconds=60)
    assert status.state.value == "closed", status
    return RawRecordingStoreReader(work / "raw"), rate


def _render_inputs(work, manifest, stems):
    store, rate = _store_bird_stems_as_raw_frames(work, manifest, stems)
    session_start_ns = int(manifest["time_window"]["start_ns"])
    node_stems, coverages, qualities = {}, {}, {}
    for node_id in NODE_IDS:
        reader = TimelineBlockReader(store.open_node(node_id), timeline_start_time_ns=session_start_ns, block_sample_count=4800)
        blocks = list(reader.blocks())
        coverages[node_id] = node_coverage_from_timeline_blocks(node_id, blocks, timeline=reader.timeline)
        mono = np.concatenate([block.samples[REFERENCE_CAPSULE_INDEX] for block in blocks])
        node_stems[node_id] = mono_stem(node_id, mono, session_start_ns, source_id=SOURCE_ID)
        qualities[node_id] = node_time_quality_summary(store.open_node(node_id))
    poses = {node["node_id"]: _reference_capsule_pose(node) for node in manifest["nodes"]}
    trajectory = stems.source(SOURCE_ID).trajectory_rows_seconds()
    positions = [TimedSitePosition(session_start_ns + int(round(t * NANOSECONDS_PER_SECOND)), (x, y, z)) for t, x, y, z in trajectory]
    propagation = SourcePropagationModel(
        SourcePositionTrack.from_timed_site_positions(positions, reference_time_ns=session_start_ns),
        SourcePropagationConfig(speed_of_sound_mps=float(manifest["environment"]["speed_of_sound_mps"])),
    )
    truth = stems.source_stem("tetra-a", SOURCE_ID)[REFERENCE_CAPSULE_INDEX].astype(np.float64)
    return node_stems, coverages, qualities, poses, propagation, truth, rate, session_start_ns


def _reference_capsule_pose(node: dict) -> NodePose:
    """Scenario nodes are unrotated, so sensor offsets add to the site position directly."""
    assert not any(float(v) for v in (node.get("orientation") or {}).values())
    position = np.add(node["position_m"], node["sensor_offsets_m"][REFERENCE_CAPSULE_INDEX])
    return NodePose(node["node_id"], tuple(float(v) for v in position), None)


def _window_ns(session_start_ns):
    return tuple(session_start_ns + int(s * NANOSECONDS_PER_SECOND) for s in LISTENER_WINDOW_SECONDS)


def _lags_over(aligned, truth, rate, session_start_ns, start_ns, end_ns):
    """Cross-correlation lag per 100 ms window with signal (rms above -40 dB of the truth peak window)."""
    offset = (aligned.start_time_ns - session_start_ns) * rate // NANOSECONDS_PER_SECOND
    window = int(LAG_WINDOW_SECONDS * rate)
    first = (start_ns - aligned.start_time_ns) * rate // NANOSECONDS_PER_SECOND
    last = (end_ns - aligned.start_time_ns) * rate // NANOSECONDS_PER_SECOND
    loudest = max(np.sqrt(np.mean(truth[i : i + window] ** 2)) for i in range(0, truth.size - window, window))
    lags = []
    for index in range(first, last - window + 1, window):
        reference = truth[offset + index : offset + index + window]
        if np.sqrt(np.mean(reference**2)) < loudest * 0.01:
            continue
        lags.append(cross_correlation_lag_samples(reference, aligned.samples[index : index + window]))
    return lags


def test_far_node_stem_aligns_within_one_sample_with_switches_and_gap(two_node_scene, capsys):
    work, manifest, stems = two_node_scene
    node_stems, coverages, qualities, poses, propagation, truth, rate, session_start_ns = _render_inputs(work, manifest, stems)
    listener = listener_pose_for_node(poses["tetra-a"])
    start_ns, end_ns = _window_ns(session_start_ns)
    selection = select_nearest_node_segments(
        source_id=SOURCE_ID, propagation=propagation, node_poses=list(poses.values()), listener_pose=listener,
        node_coverages=coverages, start_time_ns=start_ns, end_time_ns=end_ns,
    )
    assert [(s.node_id, s.reason) for s in selection.segments] == [
        ("tetra-a", NodeSelectionReason.INITIAL_NEAREST),
        ("tetra-b", NodeSelectionReason.CURRENT_NODE_UNAVAILABLE),  # A's lost frames
        ("tetra-a", NodeSelectionReason.CLOSER_NODE_BEYOND_HYSTERESIS),
        ("tetra-b", NodeSelectionReason.CLOSER_NODE_BEYOND_HYSTERESIS),  # flyby past the midpoint
    ]
    aligned = align_stems_to_listener_timeline(
        selection=selection, node_stems=node_stems, node_poses=poses, listener_pose=listener,
        propagation=propagation, node_time_quality=qualities, sample_rate_hz=rate,
    )
    assert aligned.all_used_nodes_gps_pps
    far_node_lags = []
    for segment in selection.segments:
        if segment.node_id == "tetra-b":
            far_node_lags += _lags_over(aligned, truth, rate, session_start_ns, segment.start_time_ns, segment.end_time_ns)
    all_lags = _lags_over(aligned, truth, rate, session_start_ns, start_ns, end_ns)
    # The whole source from the far node only (no selection), the hardest case.
    forced = NearestNodeSelection(SOURCE_ID, listener.listener_id,
                                  (NodeSelectionSegment("tetra-b", start_ns, end_ns, NodeSelectionReason.INITIAL_NEAREST, None),), 1, 0, 0)
    forced_aligned = align_stems_to_listener_timeline(
        selection=forced, node_stems=node_stems, node_poses=poses, listener_pose=listener,
        propagation=propagation, node_time_quality=qualities, sample_rate_hz=rate,
    )
    forced_lags = _lags_over(forced_aligned, truth, rate, session_start_ns, start_ns, end_ns)
    with capsys.disabled():
        for name, lags in (("far-node segments", far_node_lags), ("selected render", all_lags), ("far node only", forced_lags)):
            values = np.array([lag for lag, _ in lags])
            peaks = np.array([peak for _, peak in lags])
            print(f"\nR11 two-node sim [{name}]: windows={values.size} median|lag|={np.median(np.abs(values)):.3f} "
                  f"max|lag|={np.max(np.abs(values)):.3f} samples, min peak corr={peaks.min():.4f}")
        print("R11 segments:", [(s.node_id, s.reason.value, round((s.start_time_ns - session_start_ns) / 1e9, 3)) for s in selection.segments])
        print("R11 capture offsets (s):", [(u.node_id, round(u.minimum_capture_offset_seconds, 5), round(u.maximum_capture_offset_seconds, 5)) for u in aligned.node_usage])
    for lags in (far_node_lags, all_lags, forced_lags):
        assert len(lags) >= 3
        assert max(abs(lag) for lag, _ in lags) <= min(MAX_ABS_LAG_SAMPLES, REGRESSION_MAX_ABS_LAG_SAMPLES)
    assert all(u.outside_stem_sample_count == 0 for u in aligned.node_usage)
