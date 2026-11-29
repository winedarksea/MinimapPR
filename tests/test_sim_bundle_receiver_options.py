"""Plan 4K: the simulator's 24-bit receiver and disciplined per-node packet
clock, end to end through the Python side: sim bundle -> ``load_bundle`` ->
replay bridge frames (``replay_frames.py``) -> MMB3 v3 bytes -> the server's
binary decoder.

A 24-bit node replays as firmware wire mode 2 (packed pcm24le + 0x0040
section) carrying the recorded integer codes unchanged, and a drifting node's
packets carry their own per-frame stamps (true time of each frame's first
sample) instead of the flat ``audio_start_time_ns`` timeline. The Rust side
is ``minimappr-sim/tests/bundle_receiver_options.rs``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.binary_ingest import parse_binary_ingest_payload
from minimappr.calibration.bundle import load_bundle
from minimappr.models import NodeType, TimeQuality
from minimappr.sim.replay_frames import (
    PCM24_WIRE_AUDIO_SAMPLE_FORMAT,
    ReplayUploadFraming,
    bundle_node_frames,
    bundle_node_uploads,
)
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable, locate_or_build_sim_binary

RENDER_TIMEOUT_SECONDS = 120
SESSION_START_NS = 1_763_700_000_000_000_000
SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 960
DRIFT_PPM = 20.0
PCM24_STEP = 2.0**-23

SCENARIO_TEMPLATE = """
name = "receiver_options"
seed = 7
duration_s = 2.0
sample_rate_hz = {sample_rate_hz}

[site]
start_time_ns = {session_start_ns}

[bundle]
receiver_bits_per_sample = {bits}
packet_timestamps = "{packet_timestamps}"
packet_frame_samples = {frame_samples}

[ambient_noise]
level_db_spl = 20.0

[[devices]]
device_id = "tetra-a"
kind = "sirith_tetra"
position_m = [0.0, 0.0, 1.5]

[[devices]]
device_id = "tetra-drift"
kind = "sirith_tetra"
position_m = [20.0, 0.0, 1.5]
clock = {{ mode = "fixed", offset_s = 0.0, drift_ppm = {drift_ppm} }}

[[sources]]
individual_id = "wtsp-1"
species = "White-throated Sparrow"
position_m = [10.0, 30.0, 3.0]

[[sources.calls]]
start_s = 0.5
level_db_spl_at_1m = 70.0
generator = {{ kind = "tonal_whistle", note_count = 2, note_duration_s = 0.3 }}
"""


def _render(tmp_path: Path, *, bits: int, packet_timestamps: str) -> Path:
    try:
        sim_binary = locate_or_build_sim_binary()
    except RustBinaryUnavailable as error:
        pytest.skip(f"minimappr-sim unavailable: {error}")
    scenario_path = tmp_path / f"receiver_{bits}_{packet_timestamps}.toml"
    scenario_path.write_text(
        SCENARIO_TEMPLATE.format(
            sample_rate_hz=SAMPLE_RATE_HZ,
            session_start_ns=SESSION_START_NS,
            bits=bits,
            packet_timestamps=packet_timestamps,
            frame_samples=FRAME_SAMPLES,
            drift_ppm=DRIFT_PPM,
        )
    )
    out_path = tmp_path / f"receiver_{bits}_{packet_timestamps}.zip"
    subprocess.run(
        [str(sim_binary), "render-bundle", "--scenario", str(scenario_path), "--out", str(out_path)],
        check=True,
        capture_output=True,
        timeout=RENDER_TIMEOUT_SECONDS,
    )
    return out_path


FRAMING = ReplayUploadFraming(frames_per_upload=4)


def test_24_bit_disciplined_bundle_replays_as_wire_mode_2_with_per_frame_drift_stamps(tmp_path: Path) -> None:
    bundle = load_bundle(_render(tmp_path, bits=24, packet_timestamps="disciplined"))
    for node_id, drift_ppm in (("tetra-a", 0.0), ("tetra-drift", DRIFT_PPM)):
        channels_first, sample_rate_hz = bundle.node_audio(node_id)
        assert sample_rate_hz == SAMPLE_RATE_HZ
        # The WAV is 24-bit: every sample sits on the 2^-23 grid, and quiet
        # ambient audio uses codes finer than one 16-bit step.
        codes = channels_first.astype(np.float64) / PCM24_STEP
        np.testing.assert_allclose(codes, np.round(codes), atol=1e-6)
        assert np.any((np.abs(codes) % 256) != 0)

        frames = bundle_node_frames(bundle, node_id, FRAMING)
        assert all(frame.audio_sample_format == PCM24_WIRE_AUDIO_SAMPLE_FORMAT for frame in frames)
        for frame in frames:
            true_seconds = frame.start_sample_index / (SAMPLE_RATE_HZ * (1.0 + drift_ppm * 1e-6))
            assert frame.start_time_ns == SESSION_START_NS + round(true_seconds * 1e9)

        uploads = bundle_node_uploads(bundle, node_id, FRAMING, node_type=NodeType.SIRITH_TETRA)
        decoded = [parse_binary_ingest_payload(upload.payload) for upload in uploads]
        buffered = [frame for payload in decoded for frame in payload.buffered_frames]
        assert len(buffered) == len(frames)
        for sent, received in zip(frames, buffered, strict=True):
            assert received.audio_sample_format == PCM24_WIRE_AUDIO_SAMPLE_FORMAT
            assert received.frame.start_time_ns == sent.start_time_ns
            # Bit-exact: the server decodes the recorded 24-bit codes.
            np.testing.assert_array_equal(received.decoded_audio, sent.channels_first_samples)

    drift_frames = bundle_node_frames(bundle, "tetra-drift", FRAMING)
    last = drift_frames[-1]
    nominal_ns = SESSION_START_NS + round(last.start_sample_index / SAMPLE_RATE_HZ * 1e9)
    # 20 ppm over ~2 s: packet time ~40 us behind the nominal sample count.
    assert -45_000 < last.start_time_ns - nominal_ns < -35_000


def test_default_bundle_replays_as_legacy_pcm16_on_the_flat_timeline(tmp_path: Path) -> None:
    bundle = load_bundle(_render(tmp_path, bits=16, packet_timestamps="sample_clock"))
    framing = ReplayUploadFraming(
        frames_per_upload=4, legacy_frame_samples=FRAME_SAMPLES, unreported_time_quality=TimeQuality.GPS_LOCKED
    )
    frames = bundle_node_frames(bundle, "tetra-drift", framing)
    assert all(frame.audio_sample_format is None for frame in frames)
    for frame in frames:
        assert frame.start_time_ns == SESSION_START_NS + round(frame.start_sample_index / SAMPLE_RATE_HZ * 1e9)
