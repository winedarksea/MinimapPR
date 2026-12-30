"""Reference-mic high band for classifier renders (BEAMFORMED_RENDER_CONTRACT.md §2a).

Pins the Python renders to ``tests/fixtures/classifier_high_band_reference_parity_cases.json``;
the Rust twin (``minimappr-ingest-sidecar/src/birdnet_render/high_band_reference_parity_tests.rs``)
reads the same file. Regenerate with
``MINIMAPPR_REGENERATE_HIGH_BAND_REFERENCE_FIXTURE=1 pytest tests/test_classifier_high_band_reference_parity.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.ambi_atob import SIRITH_MIC_POSITIONS_M
from minimappr.core.beamforming import BandSplitDasRenderer, BandSplitRenderConfig
from minimappr.core.classifier_high_band_reference import (
    render_unsteered_band_split,
    select_steered_reference_channel,
)
from minimappr.spatial_audio.geometry import alias_cutoff_from_positions

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "classifier_high_band_reference_parity_cases.json"
SAMPLE_RATE_HZ = 16_000
SOUND_SPEED_MPS = 343.2
FIXTURE_SAMPLE_COUNT = 512
# Stored precision: inputs are read back identically by both languages; the
# expected output only needs to beat the parity tolerance below.
FIXTURE_DECIMALS = 7
PYTHON_FIXTURE_TOLERANCE = 1e-6

SIRITH = np.asarray(SIRITH_MIC_POSITIONS_M, dtype=np.float64)
# Perpendicular-bisector point of mic0/mic1: both nearest, exact delay tie.
SIRITH_MIC0_MIC1_TIE_STEER = (20.02165, 34.6775, 0.0)


def _point_source_channels(
    mic_positions_m: np.ndarray,
    sources: list[tuple[tuple[float, float, float], list[tuple[float, float]]]],
    n_samples: int,
    per_mic_gain: list[float] | None = None,
    noise_scale: float = 0.002,
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE_HZ
    rng = np.random.default_rng(1717)
    channels = np.zeros((len(mic_positions_m), n_samples), dtype=np.float64)
    for source_position, tones in sources:
        source = np.asarray(source_position, dtype=np.float64)
        for mic_index, mic in enumerate(mic_positions_m):
            tau_s = float(np.linalg.norm(source - mic)) / SOUND_SPEED_MPS
            for amplitude, freq_hz in tones:
                channels[mic_index] += amplitude * np.sin(2.0 * np.pi * freq_hz * (t - tau_s))
    if per_mic_gain is not None:
        channels *= np.asarray(per_mic_gain, dtype=np.float64)[:, None]
    channels += noise_scale * rng.standard_normal(channels.shape)
    return channels


def _render_steered(case: dict) -> tuple[np.ndarray, int | None]:
    channels = np.asarray(case["channels"], dtype=np.float64)
    mic_positions = np.asarray(case["mic_positions_m"], dtype=np.float64)
    enabled = bool(case["high_band_reference_mic_enabled"])
    renderer = BandSplitDasRenderer(
        config=BandSplitRenderConfig(sound_speed_mps=SOUND_SPEED_MPS, high_band_reference_mic_enabled=enabled)
    )
    # Zero-padded ids keep sorted order == channel order.
    sensor_ids = [f"m{i:02d}" for i in range(channels.shape[0])]
    output = renderer.beamform(
        sensor_positions={sid: mic_positions[i] for i, sid in enumerate(sensor_ids)},
        sensor_windows={sid: channels[i] for i, sid in enumerate(sensor_ids)},
        sample_rate_hz=int(case["sample_rate_hz"]),
        steer_position_m=tuple(case["steer_position_m"]),
        sound_speed_mps=SOUND_SPEED_MPS,
    )
    reference_index = None
    if enabled:
        distances = np.linalg.norm(mic_positions - np.asarray(case["steer_position_m"]), axis=1)
        delays = distances / SOUND_SPEED_MPS
        reference_index = select_steered_reference_channel(delays - delays.min())
    return output, reference_index


def _render_case(case: dict) -> tuple[np.ndarray, int | None]:
    if case["kind"] == "steered":
        return _render_steered(case)
    render = render_unsteered_band_split(
        np.asarray(case["channels"], dtype=np.float64),
        np.asarray(case["mic_positions_m"], dtype=np.float64),
        int(case["sample_rate_hz"]),
    )
    return render.samples, render.reference_channel_index


def _case_inputs() -> list[dict]:
    n = FIXTURE_SAMPLE_COUNT
    target = (2.0, 1.0, 0.5)
    tetra_sources = [
        (target, [(0.2, 700.0), (0.15, 5200.0), (0.1, 6400.0)]),
        ((-3.0, -4.0, 0.5), [(0.1, 1200.0), (0.05, 4100.0)]),
    ]
    tetra_channels = _point_source_channels(SIRITH, tetra_sources, n)
    two_mic = np.asarray([[0.0, 0.0, 0.0], [0.12, 0.0, 0.0]], dtype=np.float64)
    cases = [
        {"name": "steered_tetra_reference_mic", "kind": "steered", "mic_positions_m": SIRITH,
         "steer_position_m": target, "channels": tetra_channels, "high_band_reference_mic_enabled": True},
        {"name": "steered_tetra_channel_mean_kill_switch", "kind": "steered", "mic_positions_m": SIRITH,
         "steer_position_m": target, "channels": tetra_channels, "high_band_reference_mic_enabled": False},
        {"name": "steered_tetra_delay_tie_lowest_index", "kind": "steered", "mic_positions_m": SIRITH,
         "steer_position_m": SIRITH_MIC0_MIC1_TIE_STEER,
         "channels": _point_source_channels(SIRITH, [(SIRITH_MIC0_MIC1_TIE_STEER, [(0.2, 900.0), (0.1, 5600.0)])], n),
         "high_band_reference_mic_enabled": True},
        {"name": "steered_two_mic_reference_mic", "kind": "steered", "mic_positions_m": two_mic,
         "steer_position_m": (2.0, 1.0, 0.0),
         "channels": _point_source_channels(two_mic, [((2.0, 1.0, 0.0), [(0.3, 600.0), (0.1, 3000.0)])], n),
         "high_band_reference_mic_enabled": True},
        {"name": "unsteered_tetra_loudest_high_band_mic", "kind": "unsteered", "mic_positions_m": SIRITH,
         "steer_position_m": None,
         "channels": _point_source_channels(SIRITH, [((1.0, -3.0, 1.0), [(0.2, 800.0), (0.1, 5200.0)])], n,
                                            per_mic_gain=[0.6, 0.7, 1.0, 0.8]),
         "high_band_reference_mic_enabled": True},
    ]
    for case in cases:
        case["sample_rate_hz"] = SAMPLE_RATE_HZ
        case["sound_speed_mps"] = SOUND_SPEED_MPS
        case["channels"] = np.round(case["channels"], FIXTURE_DECIMALS).tolist()
        case["mic_positions_m"] = np.asarray(case["mic_positions_m"]).tolist()
        if case["steer_position_m"] is not None:
            case["steer_position_m"] = list(case["steer_position_m"])
    return cases


def _regenerate_fixture() -> None:
    cases = _case_inputs()
    for case in cases:
        output, reference_index = _render_case(case)
        case["expected_samples"] = np.round(output.astype(np.float64), FIXTURE_DECIMALS).tolist()
        case["expected_reference_channel_index"] = reference_index
    FIXTURE_PATH.write_text(json.dumps({"schema": "classifier_high_band_reference_parity_v1", "cases": cases}) + "\n")


if os.environ.get("MINIMAPPR_REGENERATE_HIGH_BAND_REFERENCE_FIXTURE") == "1":
    _regenerate_fixture()


def _fixture_cases() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text())["cases"]


@pytest.mark.parametrize("case", _fixture_cases(), ids=lambda case: case["name"])
def test_python_render_matches_shared_fixture(case: dict) -> None:
    output, reference_index = _render_case(case)
    expected = np.asarray(case["expected_samples"], dtype=np.float64)
    assert output.shape == expected.shape
    assert np.max(np.abs(output.astype(np.float64) - expected)) <= PYTHON_FIXTURE_TOLERANCE
    assert reference_index == case["expected_reference_channel_index"]


def test_fixture_pins_expected_reference_choices() -> None:
    by_name = {case["name"]: case for case in _fixture_cases()}
    # mic2 has the highest per-mic gain in the unsteered case.
    assert by_name["unsteered_tetra_loudest_high_band_mic"]["expected_reference_channel_index"] == 2
    assert by_name["steered_tetra_delay_tie_lowest_index"]["expected_reference_channel_index"] == 0
    assert by_name["steered_tetra_channel_mean_kill_switch"]["expected_reference_channel_index"] is None


def _tone_amplitude(signal: np.ndarray, freq_hz: float) -> float:
    """Least-squares sinusoid amplitude at ``freq_hz`` (exact for on-grid tones)."""
    t = np.arange(signal.size, dtype=np.float64) / SAMPLE_RATE_HZ
    basis = np.column_stack([np.sin(2 * np.pi * freq_hz * t), np.cos(2 * np.pi * freq_hz * t)])
    coefficients, *_ = np.linalg.lstsq(basis, signal.astype(np.float64), rcond=None)
    return float(np.hypot(*coefficients))


def _steered_render(channels: np.ndarray, steer: tuple[float, float, float], enabled: bool) -> np.ndarray:
    return _render_steered({
        "channels": channels, "mic_positions_m": SIRITH, "sample_rate_hz": SAMPLE_RATE_HZ,
        "steer_position_m": steer, "high_band_reference_mic_enabled": enabled,
    })[0]


def test_reference_mic_removes_high_band_comb_that_channel_mean_applies() -> None:
    """A 5 kHz call from near-endfire: the mean loses most of it, one mic keeps it."""
    steer = (0.0, 6.0, 0.0)  # along +y, where mic0 leads mic2 by the full 50 mm
    freq_hz = 5000.0
    channels = _point_source_channels(SIRITH, [(steer, [(0.2, freq_hz)])], 8000, noise_scale=0.0)
    with_reference = _tone_amplitude(_steered_render(channels, steer, True)[1000:7000], freq_hz)
    with_mean = _tone_amplitude(_steered_render(channels, steer, False)[1000:7000], freq_hz)
    # Point source at 6 m: amplitude is unattenuated (no 1/r in the synthesis).
    assert with_reference == pytest.approx(0.2, rel=0.02)
    assert with_mean < 0.7 * with_reference


def test_alias_crossover_stays_seamless_with_reference_mic() -> None:
    """Tones across the crossover ramp keep the coherent level (no notch)."""
    steer = (3.0, 1.0, 0.5)
    cutoff_hz = alias_cutoff_from_positions(SIRITH, SOUND_SPEED_MPS)
    for freq_hz in (cutoff_hz - 250.0, cutoff_hz, cutoff_hz + 250.0):
        freq_hz = round(freq_hz / 2.0) * 2.0  # on the 2 Hz grid of 8000 samples
        channels = _point_source_channels(SIRITH, [(steer, [(0.2, freq_hz)])], 8000, noise_scale=0.0)
        amplitude = _tone_amplitude(_steered_render(channels, steer, True)[1000:7000], freq_hz)
        assert amplitude == pytest.approx(0.2, rel=0.03), freq_hz


def test_unsteered_render_keeps_high_band_the_mean_cancels() -> None:
    """Two mics half a cycle apart at 5 kHz: the mean cancels, the reference does not."""
    mic_positions = np.asarray([[0.0, 0.0, 0.0], [0.0343, 0.0, 0.0]], dtype=np.float64)
    channels = _point_source_channels(
        mic_positions, [((50.0, 0.0, 0.0), [(0.2, 300.0), (0.2, 5000.0)])], 8000, noise_scale=0.0
    )
    render = render_unsteered_band_split(channels, mic_positions, SAMPLE_RATE_HZ)
    mean = channels.mean(axis=0)
    assert _tone_amplitude(mean[1000:7000], 5000.0) < 0.01
    assert _tone_amplitude(render.samples[1000:7000], 5000.0) == pytest.approx(0.2, rel=0.02)
    # Below the crossover the mean (coherent there) is untouched.
    assert _tone_amplitude(render.samples[1000:7000], 300.0) == pytest.approx(
        _tone_amplitude(mean[1000:7000], 300.0), rel=1e-3
    )
