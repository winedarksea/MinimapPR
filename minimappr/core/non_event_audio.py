"""Labels that name no event: their entry is kept, their audio is not.

The list is reviewed by hand and stays short. Left out on purpose: speech, vehicles,
"Noise", "Environmental noise", "Hiss", rain, rustling and anything else that may be the
best guess for a faint animal call or for a sound someone may want to look up.

A listed label saves no audio even when it is only the ranked guess of a classifier that
was not sure. What does save it: another classifier found something in the same clip, the
clip is a coyote candidate, or an animal class scored ``non_event_animal_min_score``
beside the label. Faint calls lose the top place to wind first.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from typing import Any

from minimappr.classifiers.birdnet_v3_label_migration import YAMNET_CLASS_MAP_PATH
from minimappr.classifiers.coyote_score import COYOTE_LABEL, coyote_score_from_features
from minimappr.core.setting_spec import SettingSpec

DEFAULT_NON_EVENT_ANIMAL_MIN_SCORE = 0.2

NON_EVENT_AUDIO_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "non_event_animal_min_score", float, DEFAULT_NON_EVENT_ANIMAL_MIN_SCORE, True,
        "Silence, wind and plain scenes keep their audio when an animal class scores at least this. "
        "Above 1 = animal scores never keep it.",
    ),
)

NON_EVENT_LABELS = frozenset({
    "silence",
    "white noise",
    "pink noise",
    "static",
    "wind",
    "wind noise (microphone)",
    "inside, small room",
    "inside, large room or hall",
    "inside, public space",
    "outside, urban or manmade",
    "outside, rural or natural",
})
_NOTHING_FOUND_LABELS = frozenset({"", "unknown", "ambient", "no_drone"})


def _normalized(label: object) -> str:
    return str(label or "").strip().lower()


def non_event_audio_setting_errors(values) -> list[str]:
    if values.non_event_animal_min_score >= 0.0:
        return []
    return ["non_event_animal_min_score: must be >= 0"]


@lru_cache(maxsize=1)
def animal_labels() -> frozenset[str]:
    """The animal branch of YAMNet's class map, which lists its sound tree in order.

    The sound category ``wildlife`` is too narrow for this: it goes by words in the name, so
    it has "Bird" and "Animal" but neither "Howl" nor "Owl".
    """
    with YAMNET_CLASS_MAP_PATH.open(newline="", encoding="utf-8") as handle:
        labels = [_normalized(row["display_name"]) for row in csv.DictReader(handle)]
    return frozenset(labels[labels.index("animal") : labels.index("whale vocalization") + 1])


def is_non_event(
    label: str,
    scores: dict[str, float],
    classification_features: dict[str, Any],
    *,
    coyote_candidate_min_score: float,
    animal_min_score: float,
) -> bool:
    if _normalized(label) not in NON_EVENT_LABELS:
        return False
    coyote_score = coyote_score_from_features(classification_features)
    if coyote_score is not None and coyote_score >= coyote_candidate_min_score:
        return False
    # An ensemble prefixes a member's labels with ``<member_id>:``. The drone head's coyote is no
    # name in the animal branch: the coyote score has decided about it.
    if any(
        score >= animal_min_score and _normalized(scored_label).rpartition(":")[2] in animal_labels()
        for scored_label, score in scores.items()
    ):
        return False
    return not any(
        _is_a_finding(found, coyote_was_scored=coyote_score is not None)
        for found in _labels_of_all_classifiers(classification_features)
    )


def _is_a_finding(label: str, *, coyote_was_scored: bool) -> bool:
    if label == COYOTE_LABEL and coyote_was_scored:
        return False  # the drone head's; the score, too low for a candidate, says otherwise
    return label not in _NOTHING_FOUND_LABELS and label not in NON_EVENT_LABELS


def _labels_of_all_classifiers(classification_features: dict[str, Any]) -> list[str]:
    """What each ensemble member and each chained stage said, the winner's label included."""
    return [
        _normalized(entry.get("label"))
        for key, entries in classification_features.items()
        if key == "ensemble" or key.rpartition(":")[2] == "chain"
        for entry in (entries if isinstance(entries, list) else [])
        if isinstance(entry, dict)
    ]
