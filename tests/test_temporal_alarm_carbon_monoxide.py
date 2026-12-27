"""The carbon monoxide signal of NFPA 72 / UL 2034: four 0.1 s beeps, 5 s of silence."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.base import NewAudioClip
from minimappr.classifiers.temporal_alarm import T3_TEMPLATE, T4_TEMPLATE, TemporalAlarmClassifier
from tests.test_omni_scan_alarm_across_reads import _alarm_scanner, _alarms, _stream_with_alarms
from tests.test_temporal_alarm_classifier import SAMPLE_RATE_HZ, _pulse_train
from tests.test_temporal_alarm_quiet_and_echoing import WINDOW_SECONDS, _alarm, _label, _white_noise, _with_echo


def _groups(pulses: int = 4, *, pulse: float = 0.1, gap: float = 0.1, pause: float = 5.0):
    """Cadence template: ``pulses`` beeps, then ``pause`` (the last gap is part of it)."""
    return (*(((1, pulse), (0, gap)) * (pulses - 1)), (1, pulse), (0, pause))


CO_SIGNAL = _groups()


def _window(template, *, tone_to_noise_db: float = 15.0, tone_hz: float = 3150.0, seed: int = 1) -> np.ndarray:
    return _white_noise(seed) + _alarm(template, tone_hz=tone_hz, tone_to_noise_db=tone_to_noise_db)


@pytest.mark.parametrize("scale", [0.91, 1.0, 1.09])
@pytest.mark.parametrize("pause", [4.5, 5.1, 5.5])
def test_co_signal_is_detected_over_the_tolerance_of_the_standard(scale, pause) -> None:
    result = TemporalAlarmClassifier().classify(
        _window(_groups(pulse=0.1 * scale, gap=0.1 * scale, pause=pause)), SAMPLE_RATE_HZ
    )
    assert result.label == "alarm_t4"
    assert result.confidence >= 0.5  # what the temporal_alarm_alert rule asks for
    assert result.features["cycle_seconds"] == pytest.approx(0.7 * scale + pause, abs=0.05)
    assert abs(result.features["tone_hz"] - 3150.0) <= 50.0


def test_co_signal_is_detected_wherever_it_starts_in_the_scan_window() -> None:
    train = _pulse_train(CO_SIGNAL, reps=6, tone_hz=3100.0)
    for offset_seconds in np.arange(0.0, 5.7, 0.7):
        first = round(offset_seconds * SAMPLE_RATE_HZ)
        audio = train[first : first + round(WINDOW_SECONDS * SAMPLE_RATE_HZ)]
        assert _label(_white_noise(2) + 0.01 * audio) == "alarm_t4", offset_seconds


def test_quiet_and_echoing_co_signals_are_detected() -> None:
    for seed in range(4):
        assert _label(_window(CO_SIGNAL, tone_to_noise_db=3.0, seed=seed)) == "alarm_t4"
    assert _label(_white_noise(3) + _with_echo(_window(CO_SIGNAL, tone_to_noise_db=30.0), 0.5)) == "alarm_t4"


@pytest.mark.parametrize(
    "template",
    [
        _groups(3),
        _groups(5),
        _groups(6),
        _groups(4, pause=0.4),  # kitchen timer
        _groups(4, pause=1.5),
        _groups(4, pause=3.5),
        _groups(4, pause=8.0),
        _groups(4, pulse=0.2, gap=0.2),
        _groups(4, pulse=0.05, gap=0.05),
        _groups(1, pause=0.1),  # steady fast beeping
    ],
    ids=["3", "5", "6", "timer", "pause_1.5", "pause_3.5", "pause_8", "slow", "fast", "steady"],
)
def test_other_groups_of_quick_beeps_are_not_a_co_alarm(template) -> None:
    for tone_to_noise_db in (10.0, 30.0):
        assert _label(_window(template, tone_to_noise_db=tone_to_noise_db)) == "unknown"


@pytest.mark.parametrize("pulses", [2, 3, 5, 6])
def test_another_number_of_beeps_at_the_co_period_is_not_a_co_alarm(pulses) -> None:
    same_period_pause = 5.0 + 0.2 * (4 - pulses)
    for seed, tone_hz in enumerate(np.arange(2950.0, 3450.0, 50.0)):
        audio = _window(_groups(pulses, pause=same_period_pause), tone_to_noise_db=20.0, tone_hz=tone_hz, seed=seed)
        assert _label(audio) == "unknown", tone_hz
        assert _label(_with_echo(audio, 0.8)) == "unknown", tone_hz


def test_two_groups_are_not_enough() -> None:
    audio = _white_noise(4)
    two_groups = 0.01 * _pulse_train(CO_SIGNAL, reps=2, tone_hz=3150.0)
    audio[SAMPLE_RATE_HZ : SAMPLE_RATE_HZ + two_groups.size] += two_groups
    assert _label(audio) == "unknown"


def test_broadband_bursts_in_the_co_cadence_are_rejected() -> None:
    bursts = _pulse_train(CO_SIGNAL, reps=4, tone_hz=0.0, on_kind="noise")[: round(WINDOW_SECONDS * SAMPLE_RATE_HZ)]
    for level in (0.01, 0.1, 1.0):
        assert _label(_white_noise(5) + level * bursts) == "unknown"


@pytest.mark.parametrize(("new_from_seconds", "label"), [(11.5, "alarm_t4"), (14.0, "unknown")])
def test_only_a_new_beep_makes_a_co_alarm_news(new_from_seconds, label) -> None:
    """Three groups from 1 s on; the last ends at 13.1 s."""
    window = _white_noise(6)
    alarm = 0.01 * _pulse_train(CO_SIGNAL, reps=3, tone_hz=3150.0)
    window[SAMPLE_RATE_HZ : SAMPLE_RATE_HZ + alarm.size] += alarm
    first_new = round(new_from_seconds * SAMPLE_RATE_HZ)
    audio = NewAudioClip(
        clip=window[first_new:], window=window, window_sample_is_new=np.arange(window.size) >= first_new
    )
    assert TemporalAlarmClassifier().classify_new_audio(audio, SAMPLE_RATE_HZ).label == label


def _beep_groups_starting_at(starts_seconds) -> np.ndarray:
    audio = _white_noise(8)
    group = 0.01 * _pulse_train(_groups(pause=0.1), reps=1, tone_hz=3150.0)
    for start_seconds in starts_seconds:
        first = round(start_seconds * SAMPLE_RATE_HZ)
        audio[first : first + group.size] += group
    return audio


def test_unevenly_repeated_groups_are_not_a_co_alarm() -> None:
    """A bird repeats a phrase less evenly than electronics."""
    assert _label(_beep_groups_starting_at((1.0, 6.7, 12.4))) == "alarm_t4"
    # 0.1 and 0.2 s are one beep and one beep with its gap: the shifted group still partly fits.
    for middle_group_shift_seconds in (0.05, 0.1, 0.15, 0.2, 0.25):
        for sign in (-1.0, 1.0):
            audio = _beep_groups_starting_at((1.0, 6.7 + sign * middle_group_shift_seconds, 12.4))
            assert _label(audio) == "unknown", sign * middle_group_shift_seconds


@pytest.mark.asyncio
@pytest.mark.parametrize("first_scan_after_last_beep_seconds", [-0.05, 0.0, 0.1, 0.3, 0.4, 0.45, 0.5, 0.6, 1.0])
async def test_a_co_alarm_that_stops_around_the_end_of_a_scan_is_reported_once(
    first_scan_after_last_beep_seconds,
) -> None:
    """A group counts only with the quiet after it, which the first scan may not hold yet."""
    three_groups_seconds = 2 * 5.7 + 0.7
    alarm_start_s = 30.0 - first_scan_after_last_beep_seconds - three_groups_seconds
    stream = _stream_with_alarms((alarm_start_s, CO_SIGNAL, 3))
    scanner, results, _bird = _alarm_scanner(stream)
    for read_from_s, read_to_s in ((0, 30), (30, 33), (33, 36)):
        await stream.send(read_from_s, read_to_s)
        await scanner.scan_once()
    assert [label for label, _ in _alarms(results)] == ["alarm_t4"]


@pytest.mark.asyncio
async def test_the_scanner_reports_a_co_alarm() -> None:
    stream = _stream_with_alarms((8.0, CO_SIGNAL, 5))
    scanner, results, _bird = _alarm_scanner(stream)
    await stream.send(0, 30)
    await scanner.scan_once()
    assert _alarms(results) == [("alarm_t4", 30.0)]


@pytest.mark.parametrize("tone_hz", [2900.0, 3725.0, 3900.0])
@pytest.mark.parametrize(("template", "label"), [(T3_TEMPLATE, "alarm_t3"), (CO_SIGNAL, "alarm_t4")])
def test_the_whole_stated_range_of_alarm_sounders_is_heard(tone_hz, template, label) -> None:
    """A maker's data sheet says 3.4 +-0.5 kHz."""
    assert _label(_window(template, tone_hz=tone_hz)) == label


@pytest.mark.parametrize(
    ("template", "label"), [(T3_TEMPLATE, "alarm_t3"), (T4_TEMPLATE, "alarm_t4"), (CO_SIGNAL, "alarm_t4")]
)
def test_an_alarm_that_stops_after_three_cycles_is_detected(template, label) -> None:
    alarm = 0.01 * _pulse_train(template, reps=3, tone_hz=3150.0)
    for start_seconds in (0.5, 2.0, 3.0):
        audio = _white_noise(7)
        first = round(start_seconds * SAMPLE_RATE_HZ)
        audio[first : first + alarm.size] += alarm[: audio.size - first]
        assert _label(audio) == label


@pytest.mark.parametrize(
    "template", [((1, 0.68), (0, 4.5)), ((1, 0.3), (0, 0.1), (1, 0.3), (0, 5.0))], ids=["one_long", "two_long"]
)
def test_long_beeps_with_an_echo_are_not_a_co_alarm(template) -> None:
    """The echo makes a long beep swell and fade, at first glance like quick beeps."""
    for tone_hz in np.arange(2950.0, 3450.0, 25.0):
        audio = _with_echo(_window(template, tone_to_noise_db=30.0, tone_hz=tone_hz), 0.8)
        assert _label(audio) == "unknown", tone_hz
