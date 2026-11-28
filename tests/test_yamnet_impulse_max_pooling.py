"""A single impulse in a long clip is labelled only under max_over_frames.

Real bundled YAMNet (skips without tensorflow). The clip is synthetic: a
20 s low noise floor with one 250 ms exponentially decaying broadband burst,
the shape of a distant gunshot (no gunshot recordings ship with the repo).
Mean pooling buries it under the noise floor's 40 frames; max pooling keeps
YAMNet's "Gunshot, gunfire" frame score.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.score_pooling import ClassifierScorePoolingRequest, classifier_score_pooling_scope
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling

pytest.importorskip("tensorflow")

SAMPLE_RATE_HZ = 16_000
CLIP_SECONDS = 20.0
IMPULSE_ONSET_SECONDS = 10.0
IMPULSE_SECONDS = 0.25
IMPULSE_DECAY_SECONDS = 0.03
NOISE_FLOOR_RMS = 0.002
IMPULSE_PEAK = 0.8
GUNSHOT_CLASS = "Gunshot, gunfire"
# Measured 0.60 under max pooling; well clear of the mean's top-5 floor.
GUNSHOT_MAX_POOLED_SCORE_FLOOR = 0.3
IMPULSE_FAMILY_LABELS = {GUNSHOT_CLASS, "Cap gun", "Explosion", "Whip", "Burst, pop", "Artillery fire", "Machine gun"}


@pytest.fixture(scope="module")
def yamnet_classifier():
    from minimappr.classifiers.yamnet import YAMNetClassifier

    try:
        classifier = YAMNetClassifier()
    except RuntimeError as exc:
        pytest.skip(f"YAMNet unavailable: {exc}")
    yield classifier
    classifier.close()


def _clip_with_one_impulse() -> np.ndarray:
    generator = np.random.default_rng(7)
    clip = generator.normal(0.0, NOISE_FLOOR_RMS, int(CLIP_SECONDS * SAMPLE_RATE_HZ))
    impulse_samples = int(IMPULSE_SECONDS * SAMPLE_RATE_HZ)
    decay = np.exp(-(np.arange(impulse_samples) / SAMPLE_RATE_HZ) / IMPULSE_DECAY_SECONDS)
    burst = generator.normal(0.0, 1.0, impulse_samples) * decay
    onset = int(IMPULSE_ONSET_SECONDS * SAMPLE_RATE_HZ)
    clip[onset : onset + impulse_samples] += IMPULSE_PEAK * burst / np.max(np.abs(burst))
    return clip.astype(np.float32)


def test_impulse_is_found_by_max_over_frames_and_lost_by_mean(yamnet_classifier) -> None:
    clip = _clip_with_one_impulse()
    mean_result = yamnet_classifier.classify(clip, SAMPLE_RATE_HZ)
    assert mean_result.label not in IMPULSE_FAMILY_LABELS
    assert GUNSHOT_CLASS not in mean_result.scores
    assert "score_pooling_applied" not in mean_result.features  # default scope: unchanged output

    request = ClassifierScorePoolingRequest(ClassifierScorePooling.MAX_OVER_FRAMES, include_segment_rows=True)
    with classifier_score_pooling_scope(request):
        max_result = yamnet_classifier.classify(clip, SAMPLE_RATE_HZ)
    assert max_result.features["score_pooling_applied"] == "max_over_frames"
    assert max_result.label in IMPULSE_FAMILY_LABELS
    assert max_result.scores.get(GUNSHOT_CLASS, 0.0) >= GUNSHOT_MAX_POOLED_SCORE_FLOOR

    # The timed rows put the impulse-family label at the impulse.
    impulse_rows = [row for row in max_result.features["segment_rows"] if row["label"] in IMPULSE_FAMILY_LABELS]
    assert impulse_rows
    assert all(
        row["start_seconds"] <= IMPULSE_ONSET_SECONDS + IMPULSE_SECONDS and row["end_seconds"] >= IMPULSE_ONSET_SECONDS
        for row in impulse_rows
    )
