"""C9: the relative trigger can follow the median channel's frame level
(``trigger_noise_floor_median_channel_level_enabled``) so independent
per-microphone raindrop clicks stop triggering while a source heard on every
microphone still does. Off by default: strongest-channel behaviour unchanged."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.ingest_relative_trigger import NoiseFloorRelativeTrigger, median_channel_rms
from minimappr.sim.synthetic_noise_backgrounds import RAIN_BACKGROUND
from minimappr.sim.trigger_noise_replay import replay_python_trigger_on_noise
from minimappr.utils.audio import trigger_rms

SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 960
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
CHANNEL_COUNT = 4
FLOOR_RMS = 5e-5
# Long enough for several strongest-channel rain false triggers (~73/h) beyond the 30 s startup.
RAIN_REPLAY_SECONDS = 300.0


def _trigger(median_channel: bool) -> NoiseFloorRelativeTrigger:
    settings = Settings(
        trigger_noise_floor_relative_enabled=True, trigger_noise_floor_median_channel_level_enabled=median_channel
    )
    return NoiseFloorRelativeTrigger(settings.relative_trigger_config())


def _observe_frame(trigger: NoiseFloorRelativeTrigger, frame: np.ndarray) -> bool:
    strongest = trigger_rms(frame)
    return trigger.observe("node", trigger.frame_level_rms(frame, strongest), FRAME_SECONDS)


def _noise_frame(rng: np.random.Generator) -> np.ndarray:
    return FLOOR_RMS * rng.standard_normal((CHANNEL_COUNT, FRAME_SAMPLES))


def _constant_frame(levels: list[float]) -> np.ndarray:
    return np.asarray(levels)[:, None] * np.ones((len(levels), FRAME_SAMPLES))


@pytest.mark.parametrize(
    ("levels", "expected_rms"),
    [
        ([3.0], 3.0),  # one channel: itself
        ([1.0, 10.0], 1.0),  # two: the weaker, so a click on one mic cannot lift it
        ([1.0, 10.0, 2.0], 2.0),  # three: the true median
        ([1.0, 10.0, 3.0, 2.0], 2.0),  # four: the lower middle (second weakest)
    ],
)
def test_median_channel_rms_takes_the_lower_middle_channel(levels: list[float], expected_rms: float) -> None:
    assert median_channel_rms(_constant_frame(levels)) == pytest.approx(expected_rms)


def test_one_channel_transient_cannot_move_the_level_on_two_or_three_channels() -> None:
    for channel_count in (2, 3):
        quiet = _constant_frame([1.0] * channel_count)
        clicked = quiet.copy()
        clicked[0] *= 10.0  # +20 dB on one microphone
        assert median_channel_rms(clicked) == pytest.approx(median_channel_rms(quiet))


def test_median_channel_rms_edge_cases() -> None:
    assert median_channel_rms(np.zeros((0, 10))) == 0.0
    with pytest.raises(ValueError):
        median_channel_rms(np.ones(10))


def test_default_level_is_the_callers_strongest_channel() -> None:
    assert Settings().trigger_noise_floor_median_channel_level_enabled is False
    frame = np.ones((CHANNEL_COUNT, FRAME_SAMPLES))
    assert _trigger(median_channel=False).frame_level_rms(frame, 0.123) == 0.123


def test_click_on_one_microphone_is_ignored_but_a_source_on_all_of_them_triggers() -> None:
    rng = np.random.default_rng(5)
    click_frame = _noise_frame(rng)
    click_frame[0, 100:172] += 40 * FLOOR_RMS * np.exp(-np.arange(72) / 24.0)  # one mic's raindrop
    call_frame = _noise_frame(rng) + 4 * FLOOR_RMS * np.sin(2 * np.pi * 2400 * np.arange(FRAME_SAMPLES) / SAMPLE_RATE_HZ)
    for median_channel, click_triggers in ((False, True), (True, False)):
        trigger = _trigger(median_channel)
        assert not any(_observe_frame(trigger, _noise_frame(rng)) for _ in range(int(3.0 / FRAME_SECONDS)))
        assert _observe_frame(trigger, click_frame) is click_triggers
        assert _observe_frame(trigger, call_frame)


def test_rain_replay_median_channel_adds_no_false_triggers_over_the_absolute_gate() -> None:
    settings = Settings()
    config = settings.relative_trigger_config()
    results = {
        name: replay_python_trigger_on_noise(
            name,
            RAIN_BACKGROUND,
            settings,
            relative_enabled=relative,
            short_block_enabled=False,
            replay_seconds=RAIN_REPLAY_SECONDS,
            relative_trigger_config=replace(config, median_channel_level=median),
        )
        for name, relative, median in (
            ("absolute_only", False, False),
            ("strongest_channel", True, False),
            ("median_channel", True, True),
        )
    }
    absolute = results["absolute_only"]
    assert results["strongest_channel"].steady_false_triggers > absolute.steady_false_triggers
    assert results["median_channel"].steady_false_triggers == absolute.steady_false_triggers
    assert results["median_channel"].startup_false_triggers <= results["strongest_channel"].startup_false_triggers
