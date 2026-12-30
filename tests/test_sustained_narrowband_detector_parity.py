"""Sustained narrowband detector (plan 2B): Python behaviour, and parity with
the live Rust detector through the sidecar ``detector-family-oracle``
(``sustained_narrowband_detector`` case kind) on the same audio."""

from __future__ import annotations

import dataclasses
import json
import subprocess

import numpy as np
import pytest

from minimappr.core.stage1_band_analysis import Stage1ConfigurationError
from minimappr.core.sustained_narrowband_detector import (
    SustainedNarrowbandClosed,
    SustainedNarrowbandDetector,
    SustainedNarrowbandDetectorConfiguration,
    SustainedNarrowbandOpened,
)
from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available

pytestmark = pytest.mark.parity

NOISE_RMS = 1.0e-3
CHANNEL_COUNT = 2
# Python's float64 FFT vs Rust's float32 FFT: per-frame contrast agrees to
# ~1e-3 dB; decisions near a threshold may move by a frame or two.
CONTRAST_TOLERANCE_DB = 0.02
EVENT_TOLERANCE_HOPS = 2


def _scene(sample_rate_hz: int, seconds: float, tone: tuple[float, float, float] | None, seed: int) -> np.ndarray:
    """White noise on every channel plus an optional vibrato tone (start, end, in-band SNR dB)."""
    rng = np.random.default_rng(seed)
    sample_count = int(seconds * sample_rate_hz)
    channels = NOISE_RMS * rng.standard_normal((CHANNEL_COUNT, sample_count))
    if tone is not None:
        start, end, in_band_snr_db = tone
        times = np.arange(sample_count) / sample_rate_hz
        phase = 2 * np.pi * np.cumsum(850.0 + 25.0 * np.sin(2 * np.pi * 5.0 * times)) / sample_rate_hz
        in_band_noise_power = NOISE_RMS**2 * 2700.0 / (sample_rate_hz / 2.0)
        tone_rms = np.sqrt(in_band_noise_power * 10 ** (in_band_snr_db / 10.0))
        active = (times >= start) & (times < end)
        channels = channels + np.where(active, tone_rms * np.sqrt(2.0) * np.sin(phase), 0.0)
    return channels.astype(np.float32)


def _blocks(channels: np.ndarray, block_samples: int, gap_after_block: int | None = None) -> list[tuple[int, np.ndarray]]:
    blocks = []
    offset = 0
    for block_index, start in enumerate(range(0, channels.shape[1], block_samples)):
        blocks.append((start + offset, channels[:, start : start + block_samples]))
        if gap_after_block is not None and block_index == gap_after_block:
            offset = block_samples * 3
    return blocks


def _run_python(sample_rate_hz: int, blocks, configuration=None):
    detector = SustainedNarrowbandDetector(configuration or SustainedNarrowbandDetectorConfiguration(), sample_rate_hz)
    detector.record_frame_diagnostics()
    events = []
    for first_sample_index, block in blocks:
        events.extend(detector.process_block(first_sample_index, block))
    return detector, events


def _event_wire(event) -> dict:
    kind = "opened" if isinstance(event, SustainedNarrowbandOpened) else "closed"
    return {"kind": kind, **dataclasses.asdict(event)}


def _closed(events):
    return [event for event in events if isinstance(event, SustainedNarrowbandClosed)]


def test_python_detects_a_faint_tone_at_any_rate_and_ignores_noise() -> None:
    for sample_rate_hz in (16_000, 44_100, 48_000):
        channels = _scene(sample_rate_hz, 8.0, (3.0, 5.5, 3.0), seed=5)
        _, events = _run_python(sample_rate_hz, _blocks(channels, sample_rate_hz // 50))
        closed = _closed(events)
        assert len(closed) == 1, (sample_rate_hz, events)
        # CUSUM change point: noise just before the call can pull the start a few hundred ms early.
        assert 2.5 <= closed[0].call_start_sample_index / sample_rate_hz <= 3.1
        assert 5.4 <= closed[0].call_end_sample_index / sample_rate_hz <= 5.7
        assert closed[0].band_low_hz <= 850.0 <= closed[0].band_high_hz
        _, noise_events = _run_python(sample_rate_hz, _blocks(_scene(sample_rate_hz, 20.0, None, seed=3), 960))
        assert noise_events == []


def test_python_rejects_a_rate_without_a_usable_band() -> None:
    with pytest.raises(Stage1ConfigurationError):
        SustainedNarrowbandDetector(SustainedNarrowbandDetectorConfiguration(), 400)


PARITY_CASES = [
    # name, rate, seconds, tone, block samples, gap after block, configuration overrides
    ("tone_16k_20ms_blocks", 16_000, 8.0, (3.0, 5.5, 3.0), 320, None, {}),
    ("tone_48k_odd_blocks", 48_000, 6.0, (2.0, 4.5, 6.0), 1_234, None, {}),
    ("tone_44k1", 44_100, 6.0, (2.0, 4.0, 3.0), 882, None, {}),
    ("capped_long_call_16k", 16_000, 9.0, (1.5, 8.5, 10.0), 640, None, {"max_open_seconds": 2.5}),
    ("noise_with_gap_16k", 16_000, 6.0, None, 320, 100, {}),
]


@pytest.mark.skipif(not cargo_is_available(), reason="cargo is required to build the Rust sidecar oracle")
def test_rust_oracle_matches_python_on_the_same_audio() -> None:
    oracle_cases = [{"kind": "sustained_narrowband_default_configuration"}]
    python_runs = []
    for _, sample_rate_hz, seconds, tone, block_samples, gap_after, overrides in PARITY_CASES:
        blocks = _blocks(_scene(sample_rate_hz, seconds, tone, seed=21), block_samples, gap_after)
        configuration = dataclasses.replace(SustainedNarrowbandDetectorConfiguration(), **overrides)
        python_runs.append(_run_python(sample_rate_hz, blocks, configuration))
        oracle_cases.append(
            {
                "kind": "sustained_narrowband_detector",
                "sample_rate_hz": sample_rate_hz,
                "configuration": overrides,
                "record_frame_diagnostics": True,
                "blocks": [
                    {"first_sample_index": first, "channels": block.astype(float).tolist()} for first, block in blocks
                ],
            }
        )
    oracle_cases.append({"kind": "sustained_narrowband_detector", "sample_rate_hz": 400, "blocks": []})
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "detector-family-oracle"],
        input=json.dumps({"cases": oracle_cases}),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    results = json.loads(completed.stdout)["results"]
    assert results[0]["configuration"] == SustainedNarrowbandDetectorConfiguration().to_wire()
    assert "error" in results[-1]
    for case, (detector, python_events), rust in zip(PARITY_CASES, python_runs, results[1:-1]):
        name = case[0]
        assert "error" not in rust, (name, rust)
        assert rust["hop_length_samples"] == detector.stage1.hop_length_samples, name
        assert rust["analysis_window_samples"] == detector.stage1.analysis_window_samples, name
        assert rust["stream_discontinuities"] == detector.stream_discontinuities, name
        python_layouts = [dataclasses.asdict(layout) for layout in detector.band_layouts]
        assert [(row["first_bin"], row["end_bin"]) for row in rust["band_layouts"]] == [
            (row["first_bin"], row["end_bin"]) for row in python_layouts
        ], name
        assert len(rust["frame_diagnostics"]) == len(detector.frame_diagnostics), name
        for rust_frame, python_frame in zip(rust["frame_diagnostics"], detector.frame_diagnostics):
            assert rust_frame["frame_end_sample_index"] == python_frame.frame_end_sample_index, name
            assert abs(rust_frame["contrast_db"] - python_frame.contrast_db) < CONTRAST_TOLERANCE_DB, (name, rust_frame)
        python_wire = [_event_wire(event) for event in python_events]
        assert [event["kind"] for event in rust["events"]] == [event["kind"] for event in python_wire], name
        tolerance_samples = EVENT_TOLERANCE_HOPS * detector.stage1.hop_length_samples
        for rust_event, python_event in zip(rust["events"], python_wire):
            for field_name in ("decision_sample_index", "call_start_sample_index", "call_end_sample_index"):
                if field_name in python_event:
                    assert abs(rust_event[field_name] - python_event[field_name]) <= tolerance_samples, (
                        name,
                        field_name,
                        rust_event,
                        python_event,
                    )
            if "reached_max_open_seconds" in python_event:
                assert rust_event["reached_max_open_seconds"] == python_event["reached_max_open_seconds"], name
    # The cases exercise what they claim.
    capped_events = python_runs[3][1]
    assert any(event.reached_max_open_seconds for event in _closed(capped_events))
    assert python_runs[4][0].stream_discontinuities == 1 and python_runs[4][1] == []
