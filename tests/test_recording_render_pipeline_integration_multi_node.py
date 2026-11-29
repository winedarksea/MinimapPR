"""R13: multi-node object stems through the pipeline (built, not gated by acceptance).

Two tetras 40 m apart in one raw store (GPS-stamped frames). Each source is
rendered at both nodes with its true propagation delay to each capsule centroid.
The listener is the recording node A; one source sits next to node B, one next
to A, both with observed (multi-node live-track) site positions. The pipeline
must take the B source from node B, the A source from node A, and place both
stems on A's listener timeline: the B-sourced stem must match the dry signal
delayed by the source-to-A travel time within 1 sample of cross-correlation lag.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np

from minimappr.recording_render.session_manifest import load_session_manifest
from minimappr.spatial_audio.geometry import SPEED_OF_SOUND_MPS
from tests.cross_node_render_test_support import cross_correlation_lag_samples
from tests.recording_render_integration_support import (
    SAMPLE_RATE_HZ,
    FakeRecordingStorage,
    SyntheticNode,
    SyntheticSource,
    build_pipeline,
    dry_source_signals,
    fractional_delay,
    raw_store_session_record,
    render_node_capture,
    site_positioned_trajectory,
    write_raw_store,
)

DURATION_S = 3.6
NODE_A = SyntheticNode("tetra-a", (0.0, 0.0, 1.5))
NODE_B = SyntheticNode("tetra-b", (40.0, 0.0, 1.5), yaw_deg=-30.0)
SOURCES = (
    # After the first 0.5 s minimum dwell of the initial selection (R11 hysteresis).
    SyntheticSource("near-b", (36.0, 4.0, 2.5), ((0.8, 2.0),)),
    SyntheticSource("near-a", (4.0, -3.0, 2.0), ((2.3, 3.4),)),
)
MAX_ABS_LAG_SAMPLES = 1.0
MIN_PEAK_CORRELATION = 0.9


def test_each_positioned_source_comes_from_its_nearest_node_aligned_to_the_listener(tmp_path, capsys):
    dry = dry_source_signals(SOURCES, DURATION_S, seed=21)
    captures = {}
    for node in (NODE_A, NODE_B):
        delays = {s.source_id: node.centroid_distance_m(s.site_position_m) / SPEED_OF_SOUND_MPS for s in SOURCES}
        captures[node.node_id] = render_node_capture(node, SOURCES, dry, seed=21 + len(captures), delays_s=delays)
    raw_store_path = tmp_path / "raw" / "rec-two-node"
    write_raw_store(raw_store_path, captures)
    storage = FakeRecordingStorage(node_rows={NODE_A.node_id: NODE_A.node_row(), NODE_B.node_id: NODE_B.node_row()})
    trajectories = [site_positioned_trajectory(NODE_A, source, DURATION_S) for source in SOURCES]
    record = raw_store_session_record("rec-two-node", NODE_A.node_id, tmp_path / "captures", raw_store_path, DURATION_S)
    outcome = asyncio.run(build_pipeline(storage, trajectories=trajectories).run(record))

    summary = json.loads(outcome.summary_path.read_text())
    segments = {source_id: details["segments"] for source_id, details in summary["multi_node"]["objects"].items()}
    # Over each source's activity the stem comes from its nearest node. (At the session start no
    # node covers what the listener hears from far sources yet: R11 records a "no node" segment.)
    for source, nearest in ((SOURCES[0], NODE_B), (SOURCES[1], NODE_A)):
        start_ns, end_ns = (record.start_time_ns + int(t * 1e9) for t in source.active_spans_s[0])
        active = [s["node_id"] for s in segments[source.source_id] if s["start_time_ns"] < end_ns and s["end_time_ns"] > start_ns]
        assert active == [nearest.node_id], (source.source_id, segments[source.source_id])
    assert all(details["all_used_nodes_gps_pps"] for details in summary["multi_node"]["objects"].values())
    manifest = load_session_manifest(record.manifest_path)
    assert manifest.node_ids == (NODE_A.node_id, NODE_B.node_id)
    near_b = next(entry for entry in manifest.objects if entry.source_id == "near-b")
    assert any(note.startswith("multi_node segments:") and "tetra-b[" in note for note in near_b.gain_notes)
    assert any("do not reproduce the listener capture" in note for note in manifest.notes)

    import soundfile

    lags = {}
    for source in SOURCES:
        entry = next(e for e in manifest.objects if e.source_id == source.source_id)
        stem, rate = soundfile.read(str(record.manifest_path.parent / entry.stem_file))
        assert rate == SAMPLE_RATE_HZ and stem.size == int(DURATION_S * SAMPLE_RATE_HZ)
        delay_samples = NODE_A.centroid_distance_m(source.site_position_m) / SPEED_OF_SOUND_MPS * SAMPLE_RATE_HZ
        expected = fractional_delay(dry[source.source_id], delay_samples)
        start_s, end_s = source.active_spans_s[0]
        window = slice(int((start_s + 0.15) * SAMPLE_RATE_HZ), int((end_s - 0.05) * SAMPLE_RATE_HZ))
        lags[source.source_id] = cross_correlation_lag_samples(expected[window], stem[window])
    with capsys.disabled():
        for source_id, (lag, peak) in lags.items():
            print(f"\nR13 two-node [{source_id}] segments {[(x['node_id'], x['reason']) for x in segments[source_id]]}: lag {lag:+.3f} samples, "
                  f"peak corr {peak:.4f}")
    for source_id, (lag, peak) in lags.items():
        assert abs(lag) <= MAX_ABS_LAG_SAMPLES, (source_id, lag)
        assert peak >= MIN_PEAK_CORRELATION, (source_id, peak)
