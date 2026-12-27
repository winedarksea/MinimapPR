"""The alarm detector's settings: bands it cannot use, and that each one reaches it."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.classifiers.factory import _build_backend
from minimappr.classifiers.routing import ClassifierSpec
from minimappr.classifiers.temporal_alarm import TemporalAlarmClassifier
from minimappr.config import Settings
from tests.test_temporal_alarm_classifier import SAMPLE_RATE_HZ


@pytest.mark.parametrize(("low_hz", "high_hz"), [(2700.0, 9000.0), (1000.0, 4000.0), (1000.0, 3000.0)])
def test_a_band_too_wide_for_a_reference_frequency_is_rejected(low_hz, high_hz) -> None:
    with pytest.raises(ValueError, match="MINIMAPPR_T3T4_TONE_BAND_HIGH_HZ must be < 3"):
        Settings(t3t4_tone_band_low_hz=low_hz, t3t4_tone_band_high_hz=high_hz)
    with pytest.raises(ValueError, match="below three times its low edge"):
        TemporalAlarmClassifier(tone_band_low_hz=low_hz, tone_band_high_hz=high_hz)


@pytest.mark.parametrize("sample_rate_hz", [8_000, 16_000, 48_000])
def test_the_widest_accepted_band_works(sample_rate_hz) -> None:
    band = {"tone_band_low_hz": 1000.0, "tone_band_high_hz": 2990.0}
    Settings(**{f"t3t4_{name}": value for name, value in band.items()})
    audio = 0.01 * np.random.default_rng(1).standard_normal(5 * sample_rate_hz)
    assert TemporalAlarmClassifier(**band).classify(audio, sample_rate_hz).label == "unknown"


def test_a_band_above_the_sample_rate_is_a_clear_error() -> None:
    """Settings cannot reject it: nodes differ in sample rate."""
    classifier = TemporalAlarmClassifier(tone_band_low_hz=9000.0, tone_band_high_hz=10000.0)
    with pytest.raises(ValueError, match="9000-10000 Hz leaves no reference frequency .* 16000 Hz"):
        classifier.classify(np.zeros(SAMPLE_RATE_HZ), SAMPLE_RATE_HZ)


def test_every_alarm_setting_reaches_the_detector() -> None:
    changed = {
        "min_repeats": 4,
        "min_confidence": 0.61,
        "tone_band_low_hz": 2500.0,
        "tone_band_high_hz": 3900.0,
        "tolerance": 0.11,
        "hysteresis_hi_ratio": 7.0,
        "hysteresis_lo_ratio": 3.0,
        "pulse_level_ratio": 0.23,
    }
    setting_names = {field.name for field in dataclasses.fields(Settings) if field.name.startswith("t3t4_")}
    assert setting_names == {f"t3t4_{name}" for name in changed} | {"t3t4_enabled"}
    settings = Settings(**{f"t3t4_{name}": value for name, value in changed.items()})
    detector = _build_backend(ClassifierSpec(member_id="alarm", backend="t3t4_alarm", min_confidence=None), settings)
    assert {name: getattr(detector, name) for name in changed} == changed
