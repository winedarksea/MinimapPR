"""Quieter, echoing and off-bin alarms: the cases the tone gate used to lose.

The levels are the tone's power against the noise power in the 2.8-3.5 kHz band.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.temporal_alarm import T3_TEMPLATE, T4_TEMPLATE, TemporalAlarmClassifier
from minimappr.classifiers.temporal_alarm_tone_gate import tone_bin_frequencies_hz
from tests.test_temporal_alarm_classifier import SAMPLE_RATE_HZ, _pulse_train

WINDOW_SECONDS = 21.0
NOISE_RMS = 0.003
BAND_LOW_HZ, BAND_HIGH_HZ = 2800.0, 3500.0
CADENCES = [(T3_TEMPLATE, "alarm_t3"), (T4_TEMPLATE, "alarm_t4")]


def _white_noise(seed: int) -> np.ndarray:
    sample_count = round(WINDOW_SECONDS * SAMPLE_RATE_HZ)
    return NOISE_RMS * np.random.default_rng(seed).standard_normal(sample_count)


def _alarm(template, *, tone_hz: float, tone_to_noise_db: float) -> np.ndarray:
    """The cadence sounding through the whole window, at a level relative to ``_white_noise``."""
    cycle_seconds = sum(duration for _, duration in template)
    pulses = _pulse_train(template, reps=round(WINDOW_SECONDS // cycle_seconds) + 1, tone_hz=tone_hz)
    pulses = pulses[: round(WINDOW_SECONDS * SAMPLE_RATE_HZ)]
    in_band_noise_rms = NOISE_RMS * np.sqrt((BAND_HIGH_HZ - BAND_LOW_HZ) / (SAMPLE_RATE_HZ / 2))
    tone_rms = 0.5 / np.sqrt(2.0)  # _pulse_train's amplitude
    return pulses * in_band_noise_rms * 10 ** (tone_to_noise_db / 20.0) / tone_rms


def _with_echo(samples: np.ndarray, decay_to_minus_60_db_seconds: float) -> np.ndarray:
    tail_samples = round(decay_to_minus_60_db_seconds * SAMPLE_RATE_HZ)
    tail = np.random.default_rng(3).standard_normal(tail_samples)
    tail *= 10 ** (-3.0 * np.arange(tail_samples) / tail_samples)
    impulse_response = 0.5 * tail / np.linalg.norm(tail)  # echo 6 dB below the direct sound
    impulse_response[0] += 1.0
    length = samples.size + tail_samples
    return np.fft.irfft(np.fft.rfft(samples, length) * np.fft.rfft(impulse_response, length), length)[: samples.size]


def _label(audio: np.ndarray) -> str:
    return TemporalAlarmClassifier().classify(audio, SAMPLE_RATE_HZ).label


@pytest.mark.parametrize(("template", "label"), CADENCES)
@pytest.mark.parametrize("tone_hz", [2887.5, 3062.5, 3237.5, 3412.5])
def test_no_blind_spots_between_tone_bins(template, label, tone_hz) -> None:
    """Midway between the former 175 Hz spaced bins, 24 dB was lost."""
    assert _label(_white_noise(1) + _alarm(template, tone_hz=tone_hz, tone_to_noise_db=10.0)) == label


def test_tone_bins_follow_the_band_and_frame_length() -> None:
    for band_high_hz, frame_seconds in [(3500.0, 0.02), (4000.0, 0.02), (3500.0, 0.05)]:
        bins = tone_bin_frequencies_hz(2800.0, band_high_hz, frame_seconds)
        assert (bins[0], bins[-1]) == (2800.0, band_high_hz)
        assert np.max(np.diff(bins)) <= 1.0 / frame_seconds + 1e-6


@pytest.mark.parametrize(("template", "label"), CADENCES)
def test_an_alarm_as_loud_as_the_band_noise_is_detected(template, label) -> None:
    for seed in range(5):
        assert _label(_white_noise(seed) + _alarm(template, tone_hz=3080.0, tone_to_noise_db=0.0)) == label


@pytest.mark.parametrize(("template", "label"), CADENCES)
def test_a_background_that_rises_during_the_window_does_not_hide_a_loud_alarm(template, label) -> None:
    noise = _white_noise(2)
    noise[noise.size // 2 :] *= 10 ** (10.0 / 20.0)
    assert _label(noise + _alarm(template, tone_hz=3150.0, tone_to_noise_db=30.0)) == label


@pytest.mark.parametrize(("template", "label"), CADENCES)
def test_a_loud_alarm_with_an_echo_is_detected(template, label) -> None:
    alarm = _with_echo(_alarm(template, tone_hz=3150.0, tone_to_noise_db=40.0), 0.5)
    assert _label(_white_noise(4) + alarm) == label


@pytest.mark.parametrize(("template", "label"), CADENCES)
def test_low_frequency_noise_does_not_count_against_the_tone(template, label) -> None:
    """Wind and traffic: far below the band, 40 dB over the noise in it."""
    seconds = np.arange(round(WINDOW_SECONDS * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    rumble = NOISE_RMS * 100.0 * np.sin(2.0 * np.pi * 150.0 * seconds)
    assert _label(_white_noise(5) + rumble + _alarm(template, tone_hz=3150.0, tone_to_noise_db=10.0)) == label


@pytest.mark.parametrize("template", [T3_TEMPLATE, T4_TEMPLATE])
def test_broadband_bursts_in_an_alarm_cadence_stay_rejected(template) -> None:
    pulses_on = _pulse_train(template, reps=6, tone_hz=0.0, on_kind="noise")[: round(WINDOW_SECONDS * SAMPLE_RATE_HZ)]
    for level in (0.01, 0.1, 1.0):
        assert _label(_white_noise(6) + level * pulses_on) == "unknown"


def test_steady_one_second_beeping_is_not_an_alarm() -> None:
    """A reversing beeper has no long pause between groups."""
    beeper = _pulse_train(((1, 0.5), (0, 0.5)), reps=21, tone_hz=3150.0)
    assert _label(_white_noise(7) + 0.01 * beeper) == "unknown"
