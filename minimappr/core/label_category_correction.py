"""Start-up correction of ``labels`` rows filed by the old substring fallback.

Every detection persists its label's category, and the table is reloaded into
the taxonomy at start, so ("Carnatic music", "vehicle") would outlive the
whole-word fallback (``core/label_name_category_words.py``).
"""

from __future__ import annotations

import csv

from minimappr.classifiers.yamnet_model import yamnet_model_asset_directory
from minimappr.core.birdnet_label_categories import WILDLIFE_CATEGORY, known_birdnet_animal_species_labels
from minimappr.core.label_name_category_words import UNKNOWN_CATEGORY, category_for_label_name_words

OPERATOR_REVIEW_LABEL_SOURCE = "review"

# The fallback as it was, frozen: it identifies the rows it wrote. Do not extend.
_OLD_SUBSTRING_TOKENS_BY_CATEGORY = (
    ("wildlife", ("bird", "wild", "animal", "canid", "feline", "dog", "cat", "hawk", "coyote")),
    ("human", ("speech", "voice", "shout", "scream", "human", "talk")),
    ("vehicle", ("engine", "machine", "car", "truck", "vehicle", "drone", "aircraft")),
    ("security", ("gun", "glass", "alarm", "fire", "explosion", "impulse", "siren")),
)


def old_substring_fallback_category(label: str) -> str:
    value = label.strip().lower()
    for category, tokens in _OLD_SUBSTRING_TOKENS_BY_CATEGORY:
        if any(token in value for token in tokens):
            return category
    return UNKNOWN_CATEGORY


def _yamnet_label_keys() -> frozenset[str]:
    class_map_path = yamnet_model_asset_directory() / "assets" / "yamnet_class_map.csv"
    with class_map_path.open(newline="", encoding="utf-8") as handle:
        return frozenset(row["display_name"].strip().lower() for row in csv.DictReader(handle))


async def correct_persisted_name_fallback_label_categories(storage, taxonomy_provider) -> list[str]:
    """Re-file rows whose stored category is the old fallback's answer and differs
    from today's; returns their names. Idempotent.

    Left alone: rows an operator reviewed or configured, BirdNET species
    (``correct_persisted_birdnet_species_label_categories`` files those), and
    wildlife rows outside YAMNet's vocabulary: BirdNET files species as wildlife
    itself, so for those the old answer does not show who wrote the row.
    Historical ``detections.label_category`` values are left as recorded.
    """
    birdnet_species_labels = known_birdnet_animal_species_labels()
    yamnet_labels = _yamnet_label_keys()
    candidate_rows = []
    for row in await storage.list_labels():
        name, category = str(row["name"]), str(row["category"]).strip().lower()
        label_key = name.strip().lower()
        if (
            row["source"] == OPERATOR_REVIEW_LABEL_SOURCE
            or category != old_substring_fallback_category(name)
            or category == category_for_label_name_words(name)
            or taxonomy_provider.configured_category_for_label(name) is not None
            or label_key in birdnet_species_labels
            or (category == WILDLIFE_CATEGORY and label_key not in yamnet_labels)
        ):
            continue
        candidate_rows.append(row)
    if not candidate_rows:
        return []
    # Rows written before upsert_label kept the review source read as the classifier's.
    reviewed_label_categories = await storage.list_reviewed_label_categories()
    corrected_label_names: list[str] = []
    for row in candidate_rows:
        if (row["name"], str(row["category"]).strip().lower()) in reviewed_label_categories:
            continue
        await storage.upsert_label(
            name=row["name"],
            category=category_for_label_name_words(row["name"]),
            source=row["source"],
            created_ns=row["created_ns"],
        )
        corrected_label_names.append(row["name"])
    return corrected_label_names
