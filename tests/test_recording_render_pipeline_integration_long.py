"""R13 acceptance 6 (slow, opt-in): a long simulated session renders without truncation, then re-renders.

Set ``MINIMAPPR_LONG_RECORDING_RENDER_SECONDS`` (1800 = the plan's 30 minutes) to run;
skipped otherwise. Two birds on one tetra call 1.2 s songs every 5 s for the whole
session; the capture streams through the R6 raw store (GPS-stamped frames, a few
lost) and renders with the DEFAULT trajectory source (the offline localizer), then
re-renders from the stored raw audio. Checked: every export spans the full session
(sample-exact), both birds are found, and the process peak RSS is reported (input,
bed and the A-to-B are memmap/chunk bounded; see ``raw_store_audio_source`` and
``chunked_first_order_bed``). Disk: every stem is a full-length WAV, so scratch grows with
objects x duration (the 2026-11-29 30-minute attempt found ~98 offline tracks and passed 28 GB;
run it with >= 40 GB free until stems are cropped/compressed and M7 drops its spurious tracks).
"""

from __future__ import annotations

import asyncio
import os
import resource
import sys
import time

import numpy as np
import pytest
import soundfile

from minimappr.object_render.types import RecordingRenderRequest
from minimappr.recording_render.session_manifest import load_session_manifest
from minimappr.recording_store.raw_store_writer import RawRecordingStoreWriter
from tests.object_render_simulation import CENTRED_POSITIONS_M, band_limited_noise, render_source_to_microphones
from tests.recording_render_integration_support import (
    NANOSECONDS_PER_SECOND,
    SAMPLE_RATE_HZ,
    SENSOR_NOISE_RMS,
    SESSION_START_NS,
    SOURCE_RMS,
    FakeRecordingStorage,
    SyntheticNode,
    build_pipeline,
    raw_store_session_record,
)
from tests.recording_store_test_support import FRAME_SAMPLES, append_node_frame, sensor_ids_for_node

DURATION_ENVIRONMENT_VARIABLE = "MINIMAPPR_LONG_RECORDING_RENDER_SECONDS"
NODE = SyntheticNode("tetra-long", (0.0, 0.0, 1.5))
BIRD_POSITIONS_M = {"long-a": (8.0, 6.0, 2.5), "long-b": (-5.0, -9.0, 1.0)}
CALL_SECONDS = 1.2
CALL_PERIOD_SECONDS = 5.0  # gaps under M7's 8 s link gap: one track per bird
CALL_OFFSETS_SECONDS = {"long-a": 1.0, "long-b": 3.5}
CHUNK_SECONDS = 30.0
LOST_FRAME_EVERY = 5000  # one lost packet per ~100 s
WRITER_QUEUE_HIGH_WATER = 4000


def _session_seconds() -> float:
    value = os.environ.get(DURATION_ENVIRONMENT_VARIABLE)
    if not value:
        pytest.skip(f"set {DURATION_ENVIRONMENT_VARIABLE}=1800 to run the long-session render")
    return float(value)


def _write_long_raw_store(raw_store_path, duration_s: float) -> int:
    """Stream the synthetic session chunk by chunk into the raw store; returns lost frame count."""
    sensor_ids = sensor_ids_for_node(NODE.node_id, 4)
    writer = RawRecordingStoreWriter(session_id="long", session_directory=raw_store_path, node_channel_map={NODE.node_id: sensor_ids})
    writer.start()
    rng = np.random.default_rng(1800)
    chunk_samples = int(CHUNK_SECONDS * SAMPLE_RATE_HZ)
    total_samples = int(duration_s * SAMPLE_RATE_HZ) // FRAME_SAMPLES * FRAME_SAMPLES
    call_samples = int(CALL_SECONDS * SAMPLE_RATE_HZ)
    lost = 0
    for chunk_start in range(0, total_samples, chunk_samples):
        chunk_stop = min(chunk_start + chunk_samples, total_samples)
        chunk = rng.standard_normal((4, chunk_stop - chunk_start)) * SENSOR_NOISE_RMS
        for source_id, position in BIRD_POSITIONS_M.items():
            relative = NODE.centroid_relative_position(position)
            first_call = int(np.ceil((chunk_start / SAMPLE_RATE_HZ - CALL_OFFSETS_SECONDS[source_id] - CALL_SECONDS) / CALL_PERIOD_SECONDS))
            for call in range(max(first_call, 0), 10**9):
                call_start = int((CALL_OFFSETS_SECONDS[source_id] + call * CALL_PERIOD_SECONDS) * SAMPLE_RATE_HZ)
                if call_start >= chunk_stop:
                    break
                song = band_limited_noise(rng, call_samples, 1500.0, 6000.0) * SOURCE_RMS * np.hanning(call_samples)
                rendered = render_source_to_microphones(song, relative, CENTRED_POSITIONS_M)
                first, last = max(call_start, chunk_start), min(call_start + call_samples, chunk_stop)
                if last > first:
                    chunk[:, first - chunk_start : last - chunk_start] += rendered[:, first - call_start : last - call_start]
        chunk = chunk.astype(np.float32)
        for offset in range(0, chunk.shape[1], FRAME_SAMPLES):
            slot = (chunk_start + offset) // FRAME_SAMPLES
            if slot % LOST_FRAME_EVERY == LOST_FRAME_EVERY - 1:
                lost += 1
                continue
            start_ns = SESSION_START_NS + slot * FRAME_SAMPLES * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ
            append_node_frame(writer, sensor_ids, start_ns, chunk[:, offset : offset + FRAME_SAMPLES])
            if slot % 200 == 0:
                while writer.status().queued_sensor_frames > WRITER_QUEUE_HIGH_WATER:
                    time.sleep(0.01)
    status = writer.close(timeout_seconds=600)
    assert status.state.value == "closed", status
    return lost


def _peak_rss_megabytes() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def test_long_session_renders_without_truncation_and_rerenders(tmp_path, capsys):
    duration_s = _session_seconds()
    raw_store_path = tmp_path / "raw" / "rec-long"
    written_at = time.perf_counter()
    lost_frames = _write_long_raw_store(raw_store_path, duration_s)
    write_seconds = time.perf_counter() - written_at
    session_seconds = int(duration_s * SAMPLE_RATE_HZ) // FRAME_SAMPLES * FRAME_SAMPLES / SAMPLE_RATE_HZ
    expected_frames = int(round(session_seconds * SAMPLE_RATE_HZ))
    storage = FakeRecordingStorage(node_rows={NODE.node_id: NODE.node_row()})
    pipeline = build_pipeline(storage)
    record = raw_store_session_record("rec-long", NODE.node_id, tmp_path / "captures", raw_store_path, session_seconds)

    started = time.perf_counter()
    outcome = asyncio.run(pipeline.run(record))
    render_seconds = time.perf_counter() - started
    for export_format in ("adm", "ambix", "stems", "trajectories", "raw"):
        assert record.render_status[export_format] == "completed", (export_format, record.render_errors)
    assert soundfile.info(str(record.ambix_path)).frames == expected_frames
    manifest = load_session_manifest(record.manifest_path)
    exports_dir = record.manifest_path.parent
    assert soundfile.info(str(exports_dir / manifest.bed.bed_file)).frames == expected_frames
    adm_path = next(a.path for a in outcome.result.artifacts if a.export_format == "adm")
    assert soundfile.info(str(adm_path)).frames == expected_frames
    for entry in manifest.objects:
        assert soundfile.info(str(exports_dir / entry.stem_file)).frames == expected_frames
    assert record.object_count >= 2, manifest.notes
    summary_audio = outcome.summary["audio"][0]
    assert summary_audio["uncovered_sample_count"] == lost_frames * FRAME_SAMPLES

    request = RecordingRenderRequest(
        session_id="rec-long", listener_node_id=NODE.node_id, node_ids=(NODE.node_id,),
        start_time_ns=record.start_time_ns, end_time_ns=record.end_time_ns, raw_store_path=raw_store_path,
        work_dir=record.work_dir / "rerender_long", export_formats=("stems", "trajectories"),
        render_backend="python", config=pipeline._object_recording_config, is_rerender=True,
    )
    started = time.perf_counter()
    rerender = asyncio.run(pipeline.rerender(request))
    rerender_seconds = time.perf_counter() - started
    assert {a.export_format: a.status.value for a in rerender.artifacts} == {
        "stems": "completed", "trajectories": "completed", "raw": "completed"
    }
    assert rerender.object_count == record.object_count
    with capsys.disabled():
        print(f"\nR13 long session {session_seconds:.0f} s: raw store write {write_seconds:.0f} s, render {render_seconds:.0f} s "
              f"(RTF {render_seconds / session_seconds:.3f}), re-render {rerender_seconds:.0f} s, objects {record.object_count}, "
              f"lost frames {lost_frames}, peak RSS {_peak_rss_megabytes():.0f} MB")
