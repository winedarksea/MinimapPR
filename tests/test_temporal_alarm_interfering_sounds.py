"""Alarms beside other intermittent sounds in the tone band, and with uneven pulses."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.temporal_alarm import TemporalAlarmClassifier
from tests.test_temporal_alarm_classifier import SAMPLE_RATE_HZ
from tests.test_temporal_alarm_quiet_and_echoing import CADENCES, WINDOW_SECONDS, _alarm, _label, _white_noise

ALARM_TONE_HZ = 3150.0


def _irregular_chirps(seed: int, *, tone_hz: float, tone_to_noise_db: float, duty: float = 0.15) -> np.ndarray:
    """Chirps of 80-250 ms at random times, at a level relative to ``_white_noise``."""
    random = np.random.default_rng(seed)
    steady_tone = _alarm(((1, WINDOW_SECONDS),), tone_hz=tone_hz, tone_to_noise_db=tone_to_noise_db)
    is_on = np.zeros(steady_tone.size, dtype=bool)
    position_seconds = 0.0
    while position_seconds < WINDOW_SECONDS:
        chirp_seconds = random.uniform(0.08, 0.25)
        is_on[round(position_seconds * SAMPLE_RATE_HZ) : round((position_seconds + chirp_seconds) * SAMPLE_RATE_HZ)] = True
        position_seconds += chirp_seconds + random.exponential(chirp_seconds * (1.0 - duty) / duty)
    return steady_tone * is_on


@pytest.mark.parametrize(("template", "label"), CADENCES)
@pytest.mark.parametrize(
    "chirp_tones_hz", [(3300.0,), (3800.0,), (2800.0, 3500.0, 3900.0)], ids=["near", "high", "three_sounds"]
)
@pytest.mark.parametrize("chirp_level_above_alarm_db", [0.0, 14.0])
def test_chirps_at_another_pitch_do_not_hide_an_alarm(
    template, label, chirp_tones_hz, chirp_level_above_alarm_db
) -> None:
    for seed in range(3):
        audio = _white_noise(seed) + _alarm(template, tone_hz=ALARM_TONE_HZ, tone_to_noise_db=20.0)
        for index, tone_hz in enumerate(chirp_tones_hz):
            audio += _irregular_chirps(
                10 * seed + index, tone_hz=tone_hz, tone_to_noise_db=20.0 + chirp_level_above_alarm_db
            )
        result = TemporalAlarmClassifier().classify(audio, SAMPLE_RATE_HZ)
        assert result.label == label
        assert abs(result.features["tone_hz"] - ALARM_TONE_HZ) <= 50.0


@pytest.mark.parametrize(("template", "label"), CADENCES)
@pytest.mark.parametrize(
    ("pitch_offset_hz", "chirp_level_above_alarm_db"),
    [(-100.0, 0.0), (100.0, 0.0), (-150.0, 14.0), (150.0, 14.0)],
)
def test_a_sound_close_in_pitch_does_not_hide_an_alarm(
    template, label, pitch_offset_hz, chirp_level_above_alarm_db
) -> None:
    """The closest pitches docs/classifier_routing.md calls safe, rounded up to whole tone bins."""
    for seed in range(3):
        audio = _white_noise(seed) + _alarm(template, tone_hz=ALARM_TONE_HZ, tone_to_noise_db=20.0)
        audio += _irregular_chirps(
            seed, tone_hz=ALARM_TONE_HZ + pitch_offset_hz, tone_to_noise_db=20.0 + chirp_level_above_alarm_db
        )
        assert _label(audio) == label


def test_chirps_alone_are_not_an_alarm() -> None:
    for seed in range(10):
        chirps = sum(
            _irregular_chirps(10 * seed + index, tone_hz=tone_hz, tone_to_noise_db=20.0, duty=0.4)
            for index, tone_hz in enumerate((2800.0, 3150.0, 3500.0, 3900.0))
        )
        assert _label(_white_noise(seed) + chirps) == "unknown"


@pytest.mark.parametrize(("template", "label"), CADENCES)
@pytest.mark.parametrize("quieter_by_db", [6.0, 8.0])
def test_an_alarm_whose_first_pulse_is_quieter_is_detected(template, label, quieter_by_db) -> None:
    """6 dB needs the second gate level, 8 dB the third."""
    cycle_seconds = sum(duration for _, duration in template)
    alarm = _alarm(template, tone_hz=ALARM_TONE_HZ, tone_to_noise_db=30.0)
    in_first_pulse = np.arange(alarm.size) / SAMPLE_RATE_HZ % cycle_seconds < 0.75
    alarm[in_first_pulse] *= 10 ** (-quieter_by_db / 20.0)
    assert _label(_white_noise(1) + alarm) == label
