"""Labels that name no event: their entry is kept, their audio is not.

The list is reviewed by hand and stays short. Left out on purpose: speech, vehicles,
"Noise", "Environmental noise", "Hiss", rain, rustling and anything else that may be the
best guess for a faint animal call or for a sound someone may want to look up.

A listed label saves no audio even when it is only the ranked guess of a classifier that
was not sure. What does save it: another classifier found something in the same clip, or
the clip is a coyote candidate.
"""

from __future__ import annotations

from typing import Any

from minimappr.classifiers.coyote_score import COYOTE_LABEL, coyote_score_from_features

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


def is_non_event(label: str, classification_features: dict[str, Any], *, coyote_candidate_min_score: float) -> bool:
    if _normalized(label) not in NON_EVENT_LABELS:
        return False
    coyote_score = coyote_score_from_features(classification_features)
    if coyote_score is not None and coyote_score >= coyote_candidate_min_score:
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
