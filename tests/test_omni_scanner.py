"""ContinuousOmniScanner unit tests with a stub classifier + registry + buffer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from minimappr.classifiers.base import AudioClassifier
from minimappr.core.omni_scanner import ContinuousOmniScanner, OmniScanResult
from minimappr.core.recent_sensor_windows import RecentSensorWindows, SampleStreamPosition
from minimappr.models import ClassificationResult, NodeSpec, NodeType


@dataclass
class _Runtime:
    spec: NodeSpec
    sensor_ids: list[str]


class _StubRegistry:
    def __init__(self, runtimes, sensor_positions=None):
        self._runtimes = runtimes
        self._sensor_positions = sensor_positions or {}

    async def list_nodes(self):
        return self._runtimes

    async def sensor_positions(self):
        return self._sensor_positions


class _StubBuffer:
    """Returns a fixed window for any sensor set."""

    def __init__(self, windows, sample_rate_hz=16000, end_ns=1_000, coverage=None):
        self._windows = windows
        self._coverage = coverage or {}
        self._sr = sample_rate_hz
        self._end_ns = end_ns

    async def get_recent_windows_with_positions_for_sensors(self, sensor_ids, window_seconds):
        available = {sid: self._windows[sid] for sid in sensor_ids if sid in self._windows}
        if not available:
            return None
        coverage = {sid: self._coverage.get(sid, np.ones(len(window), dtype=bool)) for sid, window in available.items()}
        return RecentSensorWindows(
            windows=available,
            coverage=coverage,
            positions={sid: SampleStreamPosition(stream_epoch=1, start_sample_index=0) for sid in available},
            sample_rate_hz=self._sr,
            latest_end_ns=self._end_ns,
        )


class _StubClassifier(AudioClassifier):
    def __init__(self, label="Bird", confidence=0.7):
        self.calls = 0
        self.close_calls = 0
        self._label = label
        self._conf = confidence

    def classify(self, samples, sample_rate_hz):
        self.calls += 1
        return ClassificationResult(
            label=self._label, confidence=self._conf, scores={self._label: self._conf}, features={}
        )

    def close(self):
        self.close_calls += 1

    def cancel_pending(self): ...


class _Settings:
    omni_scan_enabled = True
    omni_scan_interval_seconds = 30.0
    omni_scan_window_seconds = 15.0
    omni_scan_min_rms = 0.01
    # The stub windows are 1 s long, some with gaps.
    omni_scan_shortest_clip_seconds = 0.5
    omni_scan_clearest_channel_gate_enabled = False


def _node(node_id="node-a"):
    return NodeSpec(
        id=node_id,
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 2.0),
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
    )


@pytest.mark.asyncio
async def test_scan_once_uses_normalized_sum_and_retains_loudest_sensor_as_provenance():
    loud = np.full(16000, 0.2, dtype=np.float32)
    quiet = np.full(16000, 0.02, dtype=np.float32)
    windows = {"node-a:ch0": quiet, "node-a:ch1": loud}
    results: list[OmniScanResult] = []

    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), ["node-a:ch0", "node-a:ch1"])]),
        buffer=_StubBuffer(windows),
        sink=lambda r: results.append(r) or _noop(),
    )
    await scanner.scan_once()

    assert len(results) == 1
    assert results[0].sensor_id == "node-a:ch1"  # loudest
    assert np.allclose(results[0].audio, 0.11)  # normalized sum of 0.02 and 0.2
    assert results[0].classification.label == "Bird"
    assert scanner.stats()["scans_completed"] == 1


@pytest.mark.asyncio
async def test_clearest_channel_gate_admits_a_call_the_channel_mean_cancels():
    """Two microphones half a cycle apart: the mean is silent, each channel is not."""
    tone = (0.05 * np.sin(2 * np.pi * 2500.0 * np.arange(16000) / 16000.0)).astype(np.float32)
    windows = {"node-a:ch0": tone, "node-a:ch1": -tone}
    runtimes = [_Runtime(_node(), ["node-a:ch0", "node-a:ch1"])]

    class _ClearestChannel(_Settings):
        omni_scan_clearest_channel_gate_enabled = True

    mean_results: list[OmniScanResult] = []
    mean_scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry(runtimes),
        buffer=_StubBuffer(windows),
        sink=lambda r: mean_results.append(r) or _noop(),
    )
    await mean_scanner.scan_once()
    assert mean_results == [] and mean_scanner.stats()["scans_skipped_rms"] == 1

    clearest_results: list[OmniScanResult] = []
    clearest_scanner = ContinuousOmniScanner(
        settings=_ClearestChannel(),
        classifier=_StubClassifier(),
        registry=_StubRegistry(runtimes),
        buffer=_StubBuffer(windows),
        sink=lambda r: clearest_results.append(r) or _noop(),
    )
    await clearest_scanner.scan_once()
    assert len(clearest_results) == 1
    assert np.array_equal(clearest_results[0].audio, windows[clearest_results[0].sensor_id])


@pytest.mark.asyncio
async def test_rms_gate_skips_quiet_node():
    quiet = np.full(16000, 0.001, dtype=np.float32)
    results = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), ["node-a:ch0"])]),
        buffer=_StubBuffer({"node-a:ch0": quiet}),
        sink=lambda r: results.append(r) or _noop(),
    )
    await scanner.scan_once()
    assert results == []
    assert scanner.stats()["scans_skipped_rms"] == 1


@pytest.mark.asyncio
async def test_no_audio_counts_skip():
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), ["node-a:ch0"])]),
        buffer=_StubBuffer({}),  # no windows -> None
        sink=lambda r: _noop(),
    )
    await scanner.scan_once()
    assert scanner.stats()["scans_skipped_no_audio"] == 1


@pytest.mark.asyncio
async def test_disabled_scanner_does_not_start():
    class _Off(_Settings):
        omni_scan_enabled = False

    scanner = ContinuousOmniScanner(
        settings=_Off(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([]),
        buffer=_StubBuffer({}),
        sink=lambda r: _noop(),
    )
    await scanner.start()
    assert scanner.stats()["running"] is False
    await scanner.stop()


@pytest.mark.asyncio
async def test_stop_closes_classifier_exactly_once():
    classifier = _StubClassifier()
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=classifier,
        registry=_StubRegistry([]),
        buffer=_StubBuffer({}),
        sink=lambda r: _noop(),
    )
    await scanner.start()
    await scanner.stop()
    assert classifier.close_calls == 1

    # Double-stop must be safe and not double-close.
    await scanner.stop()
    assert classifier.close_calls == 2


def _two_mic_half_cycle_windows():
    """5 kHz call half a cycle apart on two mics (mean cancels it) + a 300 Hz tone."""
    t = np.arange(16000) / 16000.0
    low = 0.05 * np.sin(2 * np.pi * 300.0 * t)
    high = 0.05 * np.sin(2 * np.pi * 5000.0 * t)
    windows = {
        "node-a:ch0": (low + high).astype(np.float32),
        "node-a:ch1": (low - 1.2 * high).astype(np.float32),
    }
    # 34.3 mm baseline: alias cutoff ≈ 5 kHz, unsteered crossover ≈ 2.5 kHz.
    positions = {
        "node-a:ch0": np.array([0.0, 0.0, 2.0]),
        "node-a:ch1": np.array([0.0343, 0.0, 2.0]),
    }
    return windows, positions


def _tone_amplitude(signal, freq_hz, sample_rate_hz=16000):
    t = np.arange(signal.size) / sample_rate_hz
    basis = np.column_stack([np.sin(2 * np.pi * freq_hz * t), np.cos(2 * np.pi * freq_hz * t)])
    coefficients, *_ = np.linalg.lstsq(basis, signal.astype(np.float64), rcond=None)
    return float(np.hypot(*coefficients))


@pytest.mark.asyncio
async def test_high_band_comes_from_reference_mic_when_geometry_is_registered():
    windows, positions = _two_mic_half_cycle_windows()
    results: list[OmniScanResult] = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), list(windows))], sensor_positions=positions),
        buffer=_StubBuffer(windows),
        sink=lambda r: results.append(r) or _noop(),
        high_band_reference_mic_enabled=True,
    )
    await scanner.scan_once()

    audio = results[0].audio
    # ch1 carries more 5 kHz energy, so it is the reference above the crossover.
    assert _tone_amplitude(audio, 5000.0) == pytest.approx(0.06, rel=0.02)
    # Below the crossover the normalized sum is unchanged.
    assert _tone_amplitude(audio, 300.0) == pytest.approx(0.05, rel=0.02)
    assert scanner.stats()["high_band_reference_renders"] == 1


@pytest.mark.asyncio
async def test_high_band_reference_flag_off_keeps_channel_mean():
    windows, positions = _two_mic_half_cycle_windows()
    results: list[OmniScanResult] = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), list(windows))], sensor_positions=positions),
        buffer=_StubBuffer(windows),
        sink=lambda r: results.append(r) or _noop(),
        high_band_reference_mic_enabled=False,
    )
    await scanner.scan_once()

    expected_mean = np.mean(np.stack(list(windows.values())), axis=0)
    assert np.allclose(results[0].audio, expected_mean, atol=1e-7)
    assert scanner.stats()["high_band_reference_renders"] == 0


@pytest.mark.asyncio
async def test_missing_geometry_keeps_channel_mean_and_counts_it():
    windows, _ = _two_mic_half_cycle_windows()
    results: list[OmniScanResult] = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), list(windows))]),
        buffer=_StubBuffer(windows),
        sink=lambda r: results.append(r) or _noop(),
        high_band_reference_mic_enabled=True,
    )
    await scanner.scan_once()

    assert np.allclose(results[0].audio, np.mean(np.stack(list(windows.values())), axis=0), atol=1e-7)
    assert scanner.stats()["high_band_reference_skipped_no_geometry"] == 1


async def _noop():
    return None


@pytest.mark.asyncio
async def test_unplaced_node_is_counted_not_silently_skipped():
    unplaced = _node().model_copy(update={"position_m": None})
    classifier = _StubClassifier()
    results: list[OmniScanResult] = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=classifier,
        registry=_StubRegistry([_Runtime(unplaced, ["node-a:ch0"])]),
        buffer=_StubBuffer({"node-a:ch0": np.full(16000, 0.2, dtype=np.float32)}),
        sink=lambda r: results.append(r) or _noop(),
    )
    await scanner.scan_once()

    assert results == [] and classifier.calls == 0
    assert scanner.stats()["scans_skipped_node_position_missing"] == 1


@pytest.mark.asyncio
async def test_listening_audio_conceals_gaps_while_the_classifier_sees_zero_fill():
    tone = (0.2 * np.sin(2 * np.pi * 300.0 * np.arange(16000) / 16000.0)).astype(np.float32)
    gapped = tone.copy()
    gapped[8000:8400] = 0.0  # a 25 ms lost packet, zero-filled as in the canonical buffer
    coverage = np.ones(16000, dtype=bool)
    coverage[8000:8400] = False

    class _RecordingClassifier(_StubClassifier):
        def classify(self, samples, sample_rate_hz):
            self.seen = np.array(samples, copy=True)
            return super().classify(samples, sample_rate_hz)

    classifier = _RecordingClassifier()
    results: list[OmniScanResult] = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=classifier,
        registry=_StubRegistry([_Runtime(_node(), ["node-a:ch0"])]),
        buffer=_StubBuffer({"node-a:ch0": gapped}, coverage={"node-a:ch0": coverage}),
        sink=lambda r: results.append(r) or _noop(),
    )
    await scanner.scan_once()

    assert len(results) == 1
    assert np.all(classifier.seen[8000:8400] == 0.0)
    assert np.all(results[0].audio[8000:8400] == 0.0)
    listening = results[0].listening_audio
    # Micro-fade: the gap's first sample repeats its left neighbour, then fades to silence.
    assert listening[8000] == pytest.approx(results[0].audio[7999], abs=1e-6)
    assert listening[8399] == pytest.approx(results[0].audio[8400], abs=1e-6)
    assert np.array_equal(listening[:8000], results[0].audio[:8000])
    assert scanner.stats()["scans_listening_concealed"] == 1


@pytest.mark.asyncio
async def test_gap_free_window_reuses_the_classified_audio_for_listening():
    loud = np.full(16000, 0.2, dtype=np.float32)
    results: list[OmniScanResult] = []
    scanner = ContinuousOmniScanner(
        settings=_Settings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), ["node-a:ch0"])]),
        buffer=_StubBuffer({"node-a:ch0": loud}),
        sink=lambda r: results.append(r) or _noop(),
    )
    await scanner.scan_once()
    assert results[0].listening_audio is results[0].audio
    assert scanner.stats()["scans_listening_concealed"] == 0
