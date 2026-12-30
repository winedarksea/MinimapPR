"""Impulse detector family (use-case plan 2A): the Python reference of the
shared fixture, the family over real frames, the warm-up seeding fix and its
offline startup-false-trigger measurement."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.config import Settings
from minimappr.core.detector_family_config import SolveSpanPolicy
from minimappr.core.impulse_detector_family import (
    CLASSIFIER_CLIP_END_FEATURE_KEY,
    CLASSIFIER_CLIP_START_FEATURE_KEY,
    DETECTOR_FAMILY_FEATURE_KEY,
    ImpulseDetectorFamily,
    ImpulseFamilyParameters,
    impulse_detection_features,
)
from minimappr.core.ingest_relative_trigger import (
    NoiseFloorRelativeTrigger,
    RelativeTriggerObservation,
    broadband_relatively_loud,
    peak_short_block_rms,
)
from minimappr.core.short_block_excess_decision import ShortBlockExcessDecision
from minimappr.sim.long_range_admission_criteria import modelled_impulse_family
from minimappr.sim.synthetic_noise_backgrounds import RAIN_BACKGROUND
from minimappr.sim.trigger_noise_replay import NOISE_REPLAY_STARTUP_SECONDS, replay_python_trigger_on_noise
from minimappr.utils.audio import trigger_rms
from tests.impulse_detector_family_cases import FIXTURE_PATH, fixture_document
from tests.parity_json_comparison import assert_json_matches

# The noise floor goes through exp(), whose last bit differs between C libraries.
LIBM_ROUNDING_RELATIVE_TOLERANCE = 1e-12

pytestmark = pytest.mark.parity

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
FLOOR_RMS = 1e-4
# 12 dB over the floor in one 5 ms block: the 20 ms frame mean rises only ~7 dB.
CHIP_AMPLITUDE_OVER_FLOOR = 4.0
CHIP_SAMPLES = 80
FRAME_START_NS = 1_700_000_000_000_000_000
# The Wave 2 flip bar (docs/faint_call_admission_results.md: 6 without short blocks).
STARTUP_FALSE_TRIGGERS_MAX = 6


def _impulse_settings() -> Settings:
    return Settings(localization_impulse_family_enabled=True)


def _family() -> ImpulseDetectorFamily:
    return ImpulseDetectorFamily(ImpulseFamilyParameters.from_settings(_impulse_settings()))


def _trigger() -> NoiseFloorRelativeTrigger:
    return NoiseFloorRelativeTrigger(Settings().relative_trigger_config())


def _noise(rng: np.random.Generator) -> np.ndarray:
    return (FLOOR_RMS * rng.standard_normal((4, FRAME_SAMPLES))).astype(np.float32)


def _observe(trigger: NoiseFloorRelativeTrigger, frame: np.ndarray, block_seconds: float):
    return trigger.observe_with_decision(
        "n", trigger_rms(frame), FRAME_SECONDS, peak_short_block_rms(frame, SAMPLE_RATE_HZ, block_seconds)
    )


def _settled(rng: np.random.Generator, family: ImpulseDetectorFamily) -> NoiseFloorRelativeTrigger:
    trigger = _trigger()
    for _ in range(250):
        assert family.evaluate("n", _observe(trigger, _noise(rng), family.parameters.short_block_seconds), _noise(rng), SAMPLE_RATE_HZ, 0) is None
    return trigger


def _chip_frame(rng: np.random.Generator, onset_sample: int) -> np.ndarray:
    frame = _noise(rng)
    frame[:, onset_sample : onset_sample + CHIP_SAMPLES] += (
        FLOOR_RMS * CHIP_AMPLITUDE_OVER_FLOOR * rng.standard_normal((4, CHIP_SAMPLES))
    ).astype(np.float32)
    return frame


def test_python_reference_still_matches_the_shared_fixture() -> None:
    assert_json_matches(
        json.loads(json.dumps(fixture_document())),
        json.loads(FIXTURE_PATH.read_text()),
        "fixture",
        relative_tolerance=LIBM_ROUNDING_RELATIVE_TOLERANCE,
    )


def test_impulse_policy_resolves_onset_centred_tight_window_and_max_over_frames() -> None:
    parameters = ImpulseFamilyParameters.from_settings(_impulse_settings())
    assert parameters.solve_span_policy is SolveSpanPolicy.ONSET_CENTRED
    assert parameters.solve_window_seconds < Settings().localization_window_seconds
    assert parameters.classifier_score_pooling is ClassifierScorePooling.MAX_OVER_FRAMES
    with pytest.raises(ValueError, match="trigger_open_to_close"):
        dataclasses.replace(parameters, solve_span_policy=SolveSpanPolicy.TRIGGER_OPEN_TO_CLOSE)


def test_a_chip_the_frame_dilutes_opens_with_an_onset_centred_solve_and_an_event_clip() -> None:
    rng = np.random.default_rng(3)
    family = _family()
    trigger = _settled(rng, family)
    frame = _chip_frame(rng, onset_sample=160)
    observation = _observe(trigger, frame, family.parameters.short_block_seconds)
    assert observation.short_block_fired and not observation.frame_triggered
    opening = family.evaluate("n", observation, frame, SAMPLE_RATE_HZ, FRAME_START_NS)
    assert opening is not None
    onset_ns = FRAME_START_NS + 10_000_000  # sample 160 at 16 kHz
    assert opening.onset_time_ns == onset_ns
    assert opening.solve_center_time_ns == onset_ns
    assert opening.solve_window_seconds == pytest.approx(0.04)
    assert opening.classifier_clip_start_ns == onset_ns - 100_000_000
    assert opening.classifier_clip_end_ns == onset_ns + 900_000_000
    features = impulse_detection_features(opening)
    assert features[DETECTOR_FAMILY_FEATURE_KEY] == "impulse"
    assert features[CLASSIFIER_CLIP_START_FEATURE_KEY] == opening.classifier_clip_start_ns
    assert features[CLASSIFIER_CLIP_END_FEATURE_KEY] == opening.classifier_clip_end_ns


def test_cooldown_is_per_node_on_trigger_frame_ends_and_forgetting_releases_it() -> None:
    rng = np.random.default_rng(4)
    family = _family()
    trigger = _settled(rng, family)
    block_seconds = family.parameters.short_block_seconds

    def opening_at(frame_index: int, node_id: str = "n"):
        frame = _chip_frame(rng, onset_sample=80)
        return family.evaluate(node_id, _observe(trigger, frame, block_seconds), frame, SAMPLE_RATE_HZ, FRAME_START_NS + frame_index * 20_000_000)

    first = opening_at(0)
    assert first is not None
    family.commit(first)
    assert opening_at(5) is None  # 0.1 s: inside the 0.2 s cooldown
    second = opening_at(15)  # 0.3 s: the volley's next shot
    assert second is not None
    family.forget_node("n")
    assert opening_at(16) is not None


def test_a_loud_frame_is_the_broadband_triggers() -> None:
    rng = np.random.default_rng(6)
    family = _family()
    trigger = _settled(rng, family)
    loud = (FLOOR_RMS * 10.0 * rng.standard_normal((4, FRAME_SAMPLES))).astype(np.float32)
    observation = _observe(trigger, loud, family.parameters.short_block_seconds)
    assert observation.frame_triggered
    assert family.evaluate("n", observation, loud, SAMPLE_RATE_HZ, FRAME_START_NS) is None


def test_warm_up_seeding_keeps_rain_startup_false_triggers_within_the_bar() -> None:
    settings = _impulse_settings()
    replay = replay_python_trigger_on_noise(
        "impulse",
        RAIN_BACKGROUND,
        settings,
        relative_enabled=True,
        short_block_enabled=False,
        replay_seconds=NOISE_REPLAY_STARTUP_SECONDS + 10.0,
        relative_trigger_config=dataclasses.replace(settings.relative_trigger_config(), enabled=True),
        impulse_family=modelled_impulse_family(settings, settings.trigger_short_block_seconds),
    )
    assert replay.startup_false_triggers <= STARTUP_FALSE_TRIGGERS_MAX
    assert replay.startup_impulse_false_triggers <= replay.startup_false_triggers


def test_blocks_measured_for_the_impulse_family_never_open_a_broadband_trigger() -> None:
    fired_block = ShortBlockExcessDecision(
        fired=True, block_level_db=-60.0, floor_db=-80.0, required_excess_db=8.0, warmed_up=True
    )
    block_only = RelativeTriggerObservation(frame_triggered=False, short_block=fired_block)
    assert not broadband_relatively_loud(block_only, relative_enabled=True, short_block_or_enabled=False)
    assert broadband_relatively_loud(block_only, relative_enabled=True, short_block_or_enabled=True)
    assert not broadband_relatively_loud(block_only, relative_enabled=False, short_block_or_enabled=True)
    frame = RelativeTriggerObservation(frame_triggered=True, short_block=None)
    assert broadband_relatively_loud(frame, relative_enabled=True, short_block_or_enabled=False)
    assert not broadband_relatively_loud(None, relative_enabled=True, short_block_or_enabled=True)
