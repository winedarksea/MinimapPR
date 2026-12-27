"""The one list of voice labels, and the copy of it that the frontend is built with."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import minimappr
from minimappr.core.voice_label_names import (
    HUMAN_CATEGORY_LABELS_WITHOUT_VOICE,
    VOICE_LABEL_CATEGORIES,
    VOICE_LABELS,
)

REPOSITORY = Path(__file__).resolve().parent.parent
YAMNET_CLASSES = Path(minimappr.__file__).parent / "assets/yamnet/assets/yamnet_class_map.csv"
# The classes from "Speech" to "Humming", and those among the crowds and the music.
FIRST_AND_LAST_CLASS_OF_THE_VOICE = (0, 32)
# YAMNet gives these names to animals as well.
SHARED_WITH_ANIMALS = {
    "bellow", "whoop", "laughter", "baby laughter", "giggle", "snicker", "belly laugh", "chuckle, chortle",
    "crying, sobbing", "baby cry, infant cry", "whimper", "wail, moan", "sigh",
}


def test_every_yamnet_class_of_the_human_voice_is_judged() -> None:
    with YAMNET_CLASSES.open(newline="") as file:
        classes = {int(row["index"]): row["display_name"].lower() for row in csv.DictReader(file)}
    first, last = FIRST_AND_LAST_CLASS_OF_THE_VOICE
    of_the_voice = {classes[index] for index in range(first, last + 1)}
    assert of_the_voice - VOICE_LABELS == SHARED_WITH_ANIMALS


def test_the_frontend_is_built_with_the_same_names() -> None:
    copy = json.loads((REPOSITORY / "minimappr-frontend/src/voice_labels.json").read_text())
    assert copy == {
        "voice_labels": sorted(VOICE_LABELS),
        "voice_label_categories": sorted(VOICE_LABEL_CATEGORIES),
        "human_category_labels_without_voice": sorted(HUMAN_CATEGORY_LABELS_WITHOUT_VOICE),
    }, "write the lists above into minimappr-frontend/src/voice_labels.json"
