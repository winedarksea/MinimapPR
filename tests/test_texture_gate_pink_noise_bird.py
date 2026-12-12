"""Research record (no behaviour change): does the texture gate flag a pink-noise
burst that a classifier labels as a bird?

The live tetra test played 1 s pink-noise bursts (100-3200 Hz, 20 ms fades, the
``scripts/live_test/tetra_phone_playback.py`` stimulus) and some were labelled as
birds. These cases pin what the gate does today, through the orchestrator, with
a stub classifier that always answers a bird label. Floor = white noise at the
given level relative to the burst RMS; burst centred in the window; 16 kHz.

Findings (2026-12-11, gate defaults contrast < 8 dB AND flatness > 0.2):

* 1 s burst inside a longer window (3 s, 15 s) over a quiet floor: contrast
  equals the burst-to-floor ratio (~20-40 dB) because the median 100 ms frame is
  floor, so the gate never fires (flatness is noise-like, ~0.84, but both must
  hold). Classification and omni-scan windows are this layout.
* Burst-dominated window (window = burst): contrast ~0.3 dB, but the burst is
  band-limited to 3.2 kHz of an 8 kHz Nyquist, so flatness depends on the floor
  above the band: 0.37 at -20 dB (gated), 0.20 at -30 dB and 0.10 at -40 dB
  (not gated: it reads as "tonal").

So the gate as designed (noise-floor-only windows) does not catch a loud
broadband burst over a quiet floor in either layout except a burst-dominated
window over a high floor. Catching it would need a different discriminator
(e.g. flatness measured inside the active band, or on the loud frames only),
not a retuned threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.base import AudioClassifier
from minimappr.models import ClassificationResult
from tests.test_texture_gate import _orchestrator

SAMPLE_RATE_HZ = 16_000
BURST_SECONDS = 1.0
BURST_LOW_HZ = 100.0
BURST_HIGH_HZ = 3200.0
BURST_FADE_SECONDS = 0.020
BURST_PEAK = 0.3
BURST_SEED = 20261207
FLOOR_SEED = 7
BIRD_LABEL = "American Robin"


class _BirdClassifier(AudioClassifier):
    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        del samples, sample_rate_hz
        return ClassificationResult(label=BIRD_LABEL, confidence=0.7, scores={BIRD_LABEL: 0.7}, features={})


def _pink_burst() -> np.ndarray:
    """1/f power in [100, 3200] Hz with raised-cosine fades (the playback stimulus at 16 kHz)."""
    sample_count = int(round(SAMPLE_RATE_HZ * BURST_SECONDS))
    spectrum = np.fft.rfft(np.random.default_rng(BURST_SEED).standard_normal(sample_count))
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / SAMPLE_RATE_HZ)
    in_band = (frequencies >= BURST_LOW_HZ) & (frequencies <= BURST_HIGH_HZ)
    shaping = np.zeros_like(frequencies)
    shaping[in_band] = 1.0 / np.sqrt(frequencies[in_band])
    samples = np.fft.irfft(spectrum * shaping, n=sample_count)
    fade_count = int(round(BURST_FADE_SECONDS * SAMPLE_RATE_HZ))
    fade = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_count))
    samples[:fade_count] *= fade
    samples[-fade_count:] *= fade[::-1]
    return (samples * (BURST_PEAK / float(np.max(np.abs(samples))))).astype(np.float32)


def _window(window_seconds: float, floor_db_below_burst: float) -> np.ndarray:
    burst = _pink_burst()
    burst_rms = float(np.sqrt(np.mean(np.square(burst))))
    floor_rms = burst_rms * 10.0 ** (-floor_db_below_burst / 20.0)
    window = np.random.default_rng(FLOOR_SEED).normal(0.0, floor_rms, int(SAMPLE_RATE_HZ * window_seconds))
    burst_start = (window.size - burst.size) // 2
    window[burst_start : burst_start + burst.size] += burst
    return window.astype(np.float32)


@pytest.mark.parametrize(
    ("window_seconds", "floor_db_below_burst", "expected_gated", "contrast_range_db", "flatness_range"),
    [
        # Layout 1: 1 s burst inside a longer window over a quiet floor.
        (3.0, 20.0, False, (18.0, 22.0), (0.80, 0.88)),
        (3.0, 40.0, False, (38.0, 42.0), (0.80, 0.88)),
        (15.0, 40.0, False, (38.0, 42.0), (0.80, 0.88)),
        # Layout 2: the burst fills the window.
        (1.0, 20.0, True, (0.0, 1.0), (0.33, 0.41)),
        (1.0, 30.0, False, (0.0, 1.0), (0.17, 0.20)),
        (1.0, 40.0, False, (0.0, 1.0), (0.08, 0.12)),
    ],
)
async def test_pink_noise_burst_labelled_as_a_bird_texture_gate_verdict(
    window_seconds: float,
    floor_db_below_burst: float,
    expected_gated: bool,
    contrast_range_db: tuple[float, float],
    flatness_range: tuple[float, float],
) -> None:
    orchestrator = _orchestrator(classifier=_BirdClassifier())
    result = await orchestrator.classify_omni_only(
        reference_signal=_window(window_seconds, floor_db_below_burst),
        sample_rate_hz=SAMPLE_RATE_HZ,
        event_time_ns=1,
    )
    annotation = result.classification.features["texture_gate"]
    assert result.classification.label == BIRD_LABEL
    assert annotation["gated"] is expected_gated
    assert contrast_range_db[0] <= annotation["contrast_db"] <= contrast_range_db[1]
    assert flatness_range[0] <= annotation["flatness"] <= flatness_range[1]
