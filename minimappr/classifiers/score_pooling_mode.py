"""How a classifier turns per-frame / per-segment scores into one result.

Mirrors ``minimappr-core/src/detector_families/classifier_score_pooling.rs``.
Mean pooling over a long render dilutes a 30 ms gunshot or a 2 s call; an
impulse clip wants the frame maximum, a chorus one row per segment so each
label stays bound to its time. Plan package 1D implements the pooling itself
(``classifiers/score_pooling.py``); this module is only the vocabulary.
"""

from __future__ import annotations

from enum import StrEnum


class ClassifierScorePooling(StrEnum):
    # Today's behaviour: scores averaged over the whole clip.
    MEAN = "mean"
    # Each class keeps its highest frame score (short transients).
    MAX_OVER_FRAMES = "max_over_frames"
    # One scored row per classifier segment, with its time span.
    PER_SEGMENT = "per_segment"


DEFAULT_CLASSIFIER_SCORE_POOLING = ClassifierScorePooling.MEAN
