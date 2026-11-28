"""Plan 3E: the drone head's short-clip rule on real drone / ambient clips.

Skips without the local git-ignored dataset (``MINIMAPPR_DRONE_DATASET_DIR``,
default the main checkout's ``drone_dataset/wav``) or the YAMNet backend.
Small samples: the bars are loose; ``python -m
minimappr.sim.drone_head_short_clip_benchmark`` prints the full table. The
drone head was trained on this data, so the numbers are optimistic.
"""

from __future__ import annotations

import pytest

from minimappr.sim.drone_flyby_gate_config import drone_dataset_directory
from minimappr.sim.drone_head_short_clip_benchmark import (
    DatasetClipSource,
    ShortClipBenchmarkConfig,
    build_real_embedder_and_heads,
    clip_set_builders,
    score_clip_sets,
)

SAMPLE_CONFIG = ShortClipBenchmarkConfig(short_clip_count=120, survey_clip_count=6, mixed_snrs_db=(0.0,))
SHORT_CLIP_RULE_MIN_DRONE_RECALL = 0.8
SHORT_CLIP_RULE_MAX_AMBIENT_DRONE_RATE = 0.02
SURVEY_MIN_DRONE_RECALL = 0.9


@pytest.fixture(scope="module")
def clip_set_scores():
    dataset_directory = drone_dataset_directory()
    if not (dataset_directory / "drone").is_dir() or not (dataset_directory / "ambient").is_dir():
        pytest.skip(f"drone dataset absent at {dataset_directory}")
    pytest.importorskip("tensorflow")
    pytest.importorskip("onnxruntime")
    from minimappr.config import Settings

    try:
        embed, heads = build_real_embedder_and_heads(Settings())
    except (RuntimeError, FileNotFoundError) as exc:
        pytest.skip(f"real YAMNet / drone head unavailable: {exc}")
    source = DatasetClipSource(dataset_directory, SAMPLE_CONFIG)
    scores = score_clip_sets(embed, heads, clip_set_builders(source, SAMPLE_CONFIG))
    return {score.name: score for score in scores}, list(heads)


def test_short_clips_have_four_yamnet_frames_and_surveys_many(clip_set_scores) -> None:
    scores, _rules = clip_set_scores
    assert scores["drone_short"].frame_count == 4
    assert scores["drone_survey"].frame_count > 50


def test_short_clip_rule_keeps_drone_recall_and_cuts_ambient_false_positives(clip_set_scores) -> None:
    scores, (fraction_only, short_clip_rule) = clip_set_scores
    assert scores["drone_short"].drone_rate_by_rule[short_clip_rule] >= SHORT_CLIP_RULE_MIN_DRONE_RECALL
    ambient = scores["ambient_short"]
    assert ambient.drone_rate_by_rule[short_clip_rule] <= SHORT_CLIP_RULE_MAX_AMBIENT_DRONE_RATE
    # The rule only ever removes labels: never more false positives than the fraction vote.
    assert ambient.drone_rate_by_rule[short_clip_rule] <= ambient.drone_rate_by_rule[fraction_only]
    assert ambient.other_positive_rate_by_rule[short_clip_rule] <= ambient.other_positive_rate_by_rule[fraction_only]


def test_survey_length_behaviour_is_unchanged_by_the_short_clip_rule(clip_set_scores) -> None:
    scores, (fraction_only, short_clip_rule) = clip_set_scores
    for name in ("drone_survey", "ambient_survey"):
        assert scores[name].drone_rate_by_rule[short_clip_rule] == scores[name].drone_rate_by_rule[fraction_only]
    assert scores["drone_survey"].drone_rate_by_rule[short_clip_rule] >= SURVEY_MIN_DRONE_RECALL
    assert scores["ambient_survey"].drone_rate_by_rule[short_clip_rule] == 0.0
