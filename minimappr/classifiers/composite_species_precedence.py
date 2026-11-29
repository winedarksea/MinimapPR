"""Species-over-generic label precedence for the composite classifier.

YAMNet's AudioSet ontology has coarse bird/animal parent classes ("Bird",
"Chirp, tweet", "Animal") that often out-score BirdNET's species confidence on
the same clip (YAMNet is very sure *something* is a bird). Winner-take-all then
labels a chorus "Bird" and throws away the species BirdNET named above its own
threshold, which is the information a bird detection exists to carry. When a
species classifier has named a species, a generic YAMNet bird/animal label must
not win over it.

Non-bird audio is unaffected: BirdNET abstains ("unknown") there, and the rule
only fires when the would-be winner is one of the generic labels below.
Both ingest paths use this module (the sidecar classifies through the Python
helper's composite), so there is no Rust mirror.
"""

from __future__ import annotations

from minimappr.classifiers.base import ClassificationResult
from minimappr.classifiers.birdnet_two_threshold import detection_is_below_display_threshold
from minimappr.core.birdnet_label_categories import (
    BIRDNET_V24_NON_SPECIES_CLASS_CATEGORIES,
    WILDLIFE_CATEGORY,
    birdnet_vocabulary_category,
)

# YAMNet class-map display names (yamnet_class_map.csv, AudioSet ontology) that
# say "bird" or "animal" without naming a species: the Animal / Wild animals
# parents and the whole Bird subtree. Domestic animals (Dog, Cat, Fowl, ...) and
# insects/frogs are excluded: BirdNET's vocabulary does not refine them into
# bird species, so they are not "less specific versions" of its answer.
YAMNET_GENERIC_BIRD_AND_ANIMAL_LABELS: frozenset[str] = frozenset(
    {
        "Animal",
        "Wild animals",
        "Bird",
        "Bird vocalization, bird call, bird song",
        "Chirp, tweet",
        "Squawk",
        "Pigeon, dove",
        "Coo",
        "Crow",
        "Caw",
        "Owl",
        "Hoot",
        "Bird flight, flapping wings",
    }
)

_NORMALIZED_GENERIC_LABELS = frozenset(label.strip().lower() for label in YAMNET_GENERIC_BIRD_AND_ANIMAL_LABELS)

# Feature key recording which generic label a species displaced (provenance).
SPECIES_PRECEDENCE_FEATURE_KEY = "species_precedence_over_generic_label"


def is_generic_bird_or_animal_label(label: str | None) -> bool:
    return label is not None and label.strip().lower() in _NORMALIZED_GENERIC_LABELS


def is_species_classifier_species_label(result: ClassificationResult) -> bool:
    """True when ``result`` is a BirdNET result naming an animal species.

    The member's own label is already thresholded (BirdNET reports "unknown"
    below its threshold), so any wildlife-vocabulary label here cleared it --
    except a two-threshold member's sub-display-threshold species, which has
    not cleared the configured threshold and does not qualify. Neither do
    BirdNET's non-species sound classes ("Dog", "Engine", "Gun", ...).
    """
    if detection_is_below_display_threshold(result.features):
        return False
    if birdnet_vocabulary_category(result) != WILDLIFE_CATEGORY:
        return False
    return result.label.strip().lower() not in BIRDNET_V24_NON_SPECIES_CLASS_CATEGORIES


__all__ = [
    "SPECIES_PRECEDENCE_FEATURE_KEY",
    "YAMNET_GENERIC_BIRD_AND_ANIMAL_LABELS",
    "is_generic_bird_or_animal_label",
    "is_species_classifier_species_label",
]
