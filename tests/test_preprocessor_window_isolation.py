"""Non-contiguous windows (per-sensor localization windows, classification
clips) must be filtered without carried memory: output depends only on the window."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.audio_processing import (
    create_classification_preprocessor,
    create_localization_preprocessor,
)
from minimappr.audio_processing.chain import AudioProcessingChain, build_preprocessing_chain, register_stage
from minimappr.audio_processing.stages import (
    BandpassFilterStage,
    DCBlockStage,
    HighpassFilterStage,
    LowpassFilterStage,
)
from minimappr.classifiers.preprocessed import PreprocessedClassifier
from minimappr.config import Settings
from minimappr.core.classification import ClassificationOrchestrator
from minimappr.core.fusion_node import FusionNode
from minimappr.models import ClassificationResult

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 4_096


def _window(seed: int, *, offset: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # A DC offset plus loud low-frequency content leaves large biquad memory,
    # so any state leakage into the next window is unmistakable.
    t = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE_HZ
    rumble = 0.8 * np.sin(2 * np.pi * 20.0 * t + seed)
    return (offset + rumble + 0.05 * rng.standard_normal(WINDOW_SAMPLES)).astype(np.float32)


def _localization_chain():
    config = Settings(localization_band_min_hz=300.0).localization_config()
    chain = create_localization_preprocessor(config)
    assert chain is not None
    return chain


@pytest.mark.parametrize(
    "stage_factory",
    [
        lambda: HighpassFilterStage(cutoff_hz=300.0),
        lambda: LowpassFilterStage(cutoff_hz=2_000.0),
        lambda: BandpassFilterStage(low_hz=300.0, high_hz=3_000.0),
        lambda: DCBlockStage(),
    ],
)
def test_same_window_is_bit_identical_regardless_of_prior_input(stage_factory) -> None:
    target = _window(1)
    fresh = stage_factory().process_window(target, SAMPLE_RATE_HZ)

    primed = stage_factory()
    primed.process_window(_window(2, offset=0.7), SAMPLE_RATE_HZ)
    primed.process(_window(3, offset=-0.4), SAMPLE_RATE_HZ)  # streaming state must not leak in
    after_history = primed.process_window(target, SAMPLE_RATE_HZ)

    np.testing.assert_array_equal(after_history, fresh)


def test_window_path_does_not_disturb_streaming_state() -> None:
    first, second = _window(4), _window(5)
    reference = HighpassFilterStage(cutoff_hz=300.0)
    expected_second = (reference.process(first, SAMPLE_RATE_HZ), reference.process(second, SAMPLE_RATE_HZ))[1]

    interleaved = HighpassFilterStage(cutoff_hz=300.0)
    interleaved.process(first, SAMPLE_RATE_HZ)
    interleaved.process_window(_window(6, offset=0.9), SAMPLE_RATE_HZ)
    np.testing.assert_array_equal(interleaved.process(second, SAMPLE_RATE_HZ), expected_second)


def test_window_path_is_causal_sosfilt_from_first_sample_steady_state() -> None:
    from scipy.signal import butter, sosfilt, sosfilt_zi

    target = _window(7, offset=0.5)
    sos = butter(4, 300.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")
    samples64 = target.astype(np.float64)
    expected = sosfilt(sos, samples64, zi=sosfilt_zi(sos) * samples64[0])[0].astype(np.float32)
    np.testing.assert_array_equal(_localization_chain().process_window(target, SAMPLE_RATE_HZ), expected)


def test_localization_sensors_processed_in_alternation_have_no_cross_talk() -> None:
    sensor_windows = {f"node-a:ch{index}": _window(10 + index, offset=0.3 * index) for index in range(4)}
    isolated = {
        sensor_id: _localization_chain().process_window(window, SAMPLE_RATE_HZ)
        for sensor_id, window in sensor_windows.items()
    }

    shared = _localization_chain()
    for _ in range(3):  # three consecutive detections reusing the one chain
        for sensor_id, window in sensor_windows.items():
            np.testing.assert_array_equal(shared.process_window(window, SAMPLE_RATE_HZ), isolated[sensor_id])


def _orchestrator_with(preprocessor) -> ClassificationOrchestrator:
    # Exercise the real clip-conditioning method without the full service graph.
    orchestrator = object.__new__(ClassificationOrchestrator)
    orchestrator._classification_preprocessor = preprocessor
    return orchestrator


def test_classification_clip_does_not_depend_on_previous_clip() -> None:
    config = Settings(pre_classification_highpass_hz=150.0).localization_config()
    clip = _window(20)

    fresh = _orchestrator_with(create_classification_preprocessor(config))
    expected = fresh._prepare_signal_for_classification(clip, SAMPLE_RATE_HZ)

    reused = _orchestrator_with(create_classification_preprocessor(config))
    reused._prepare_signal_for_classification(_window(21, offset=0.8), SAMPLE_RATE_HZ)
    np.testing.assert_array_equal(reused._prepare_signal_for_classification(clip, SAMPLE_RATE_HZ), expected)


class _RecordingClassifier:
    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def classify(self, samples, sample_rate_hz) -> ClassificationResult:
        del sample_rate_hz
        self.seen.append(np.array(samples, copy=True))
        return ClassificationResult(label="x", confidence=0.5)


def test_member_preprocessed_classifier_conditions_each_clip_independently() -> None:
    def make() -> tuple[PreprocessedClassifier, _RecordingClassifier]:
        recorder = _RecordingClassifier()
        chain = build_preprocessing_chain([{"type": "highpass", "cutoff_hz": 200.0, "order": 4}])
        return PreprocessedClassifier(classifier=recorder, preprocessor=chain, profile_name="t"), recorder

    clip = _window(30)
    fresh, fresh_recorder = make()
    fresh.classify(clip, SAMPLE_RATE_HZ)

    reused, reused_recorder = make()
    reused.classify(_window(31, offset=-0.6), SAMPLE_RATE_HZ)
    reused.classify(clip, SAMPLE_RATE_HZ)
    np.testing.assert_array_equal(reused_recorder.seen[-1], fresh_recorder.seen[0])


@pytest.mark.parametrize(
    ("stage", "settled_gain"),
    [
        (HighpassFilterStage(cutoff_hz=300.0), 0.0),
        (LowpassFilterStage(cutoff_hz=2_000.0), 1.0),
        (BandpassFilterStage(low_hz=300.0, high_hz=3_000.0), 0.0),
        (DCBlockStage(), 0.0),
    ],
)
def test_window_path_has_no_onset_step_on_a_dc_offset_window(stage, settled_gain: float) -> None:
    # A constant input is a settled filter: output is the DC gain times the
    # input from sample 0, with no ringing from an implied onset step.
    constant = np.full(WINDOW_SAMPLES, 0.5, dtype=np.float32)
    np.testing.assert_allclose(stage.process_window(constant, SAMPLE_RATE_HZ), 0.5 * settled_gain, atol=1e-5)


@pytest.mark.parametrize("stage", [HighpassFilterStage(cutoff_hz=300.0), DCBlockStage()])
def test_window_path_rejects_multichannel_blocks(stage) -> None:
    with pytest.raises(ValueError, match="1-D"):
        stage.process_window(np.zeros((2, WINDOW_SAMPLES), dtype=np.float32), SAMPLE_RATE_HZ)


class _StreamingOnlyStage:
    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        return samples


def test_chain_rejects_a_stage_without_a_window_path() -> None:
    with pytest.raises(TypeError, match="process_window"):
        AudioProcessingChain([_StreamingOnlyStage()])
    with pytest.raises(TypeError, match="process_window"):
        create_localization_preprocessor(
            Settings(localization_band_min_hz=300.0).localization_config(), extra_stages=[_StreamingOnlyStage()]
        )


def test_register_stage_rejects_a_class_without_a_window_path() -> None:
    with pytest.raises(TypeError, match="process_window"):
        register_stage("streaming_only_test_stage", _StreamingOnlyStage)


def test_fusion_localization_windows_use_the_stateless_path() -> None:
    fusion = object.__new__(FusionNode)
    fusion.localization_config = Settings().localization_config()
    fusion.localization_preprocessor = _localization_chain()
    sensor_windows = {f"node-a:ch{index}": _window(40 + index, offset=0.4 * index) for index in range(3)}
    isolated = {
        sensor_id: _localization_chain().process_window(window, SAMPLE_RATE_HZ)
        for sensor_id, window in sensor_windows.items()
    }
    fusion._condition_localization_windows({"node-b:ch0": _window(50, offset=-0.7)}, SAMPLE_RATE_HZ)
    conditioned = fusion._condition_localization_windows(sensor_windows, SAMPLE_RATE_HZ)
    for sensor_id, window in conditioned.items():
        np.testing.assert_array_equal(window, isolated[sensor_id])
