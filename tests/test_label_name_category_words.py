"""Name fallback of the taxonomy: whole words, not substrings.

"Carnatic music" contains "car" and "Shuffling cards" contains "car", so both
used to be vehicles. The full YAMNet table is pinned: a label not listed here
must resolve to ``unknown``.
"""

from __future__ import annotations

import pytest

from minimappr.classifiers.yamnet import _parse_class_map_csv
from minimappr.classifiers.yamnet_model import yamnet_model_asset_directory
from minimappr.core.taxonomy import RuntimeTaxonomyProvider, label_category_for_name

YAMNET_CLASS_COUNT = 521

YAMNET_LABELS_BY_NAME_CATEGORY: dict[str, frozenset[str]] = {
    "human": frozenset({
        "Speech", "Child speech, kid speaking", "Speech synthesizer", "Shout", "Children shouting",
        "Screaming", "Hubbub, speech noise, speech babble",
    }),
    "wildlife": frozenset({
        "Animal", "Domestic animals, pets", "Dog", "Whimper (dog)", "Cat", "Caterwaul",
        "Livestock, farm animals, working animals", "Cattle, bovinae", "Wild animals",
        "Roaring cats (lions, tigers)", "Bird", "Bird vocalization, bird call, bird song",
        "Bird flight, flapping wings", "Canidae, dogs, wolves",
    }),
    "vehicle": frozenset({
        "Vehicle", "Boat, Water vehicle", "Motor vehicle (road)", "Car",
        "Vehicle horn, car horn, honking", "Car alarm", "Car passing by", "Race car, auto racing", "Truck",
        "Air horn, truck horn", "Ice cream truck, ice cream van", "Emergency vehicle",
        "Police car (siren)", "Fire engine, fire truck (siren)", "Railroad car, train wagon", "Aircraft",
        "Aircraft engine", "Jet engine", "Fixed-wing aircraft, airplane", "Engine",
        "Light engine (high frequency)", "Medium engine (mid frequency)", "Heavy engine (low frequency)",
        "Engine knocking", "Engine starting", "Drum machine", "Sewing machine",
    }),
    "security": frozenset({
        "Fire", "Ambulance (siren)", "Alarm", "Alarm clock", "Siren", "Civil defense siren",
        "Smoke detector, smoke alarm", "Fire alarm", "Explosion", "Gunshot, gunfire", "Artillery fire",
        "Cap gun", "Machine gun", "Fireworks", "Firecracker", "Glass",
    }),
}


def _yamnet_labels() -> list[str]:
    class_map_path = yamnet_model_asset_directory() / "assets" / "yamnet_class_map.csv"
    return _parse_class_map_csv(class_map_path.read_text(encoding="utf-8"))


def test_every_yamnet_label_resolves_to_its_reviewed_category() -> None:
    labels = _yamnet_labels()
    assert len(labels) == YAMNET_CLASS_COUNT
    reviewed_category_by_label = {
        label: category for category, names in YAMNET_LABELS_BY_NAME_CATEGORY.items() for label in names
    }
    assert set(reviewed_category_by_label) <= set(labels)
    provider = RuntimeTaxonomyProvider()
    misfiled = {
        label: (reviewed_category_by_label.get(label, "unknown"), provider.category_for_label(label))
        for label in labels
        if provider.category_for_label(label) != reviewed_category_by_label.get(label, "unknown")
    }
    assert misfiled == {}


@pytest.mark.parametrize(
    ("label", "category"),
    [
        # Separators, digits and joined spellings used by the detectors, HASS and custom heads.
        ("smoke_alarm", "security"),
        ("alarm_t3", "security"),
        ("alarm_t4", "security"),
        ("glass_break", "security"),
        ("GlassBreak", "security"),
        ("SmokeDetectorAlarm", "security"),  # Not a listed joined spelling: needs the camelCase split.
        ("glassbreak", "security"),
        ("gunshot", "security"),
        ("gun_shot", "security"),
        ("shotgun-blast", "security"),
        ("Gunshot_and_gunfire", "security"),
        ("impulse", "security"),
        ("sirens", "security"),
        ("explosions", "security"),
        ("speech_like", "human"),
        ("human_voice", "human"),
        ("voices", "human"),
        ("people talking", "human"),
        ("Human non-vocal", "human"),
        ("bird_like", "wildlife"),
        ("dog_bark", "wildlife"),
        ("gray catbird", "wildlife"),
        ("red-tailed hawk", "wildlife"),
        ("machine_hum", "vehicle"),
        ("machine_guns", "security"),
        ("car_horn", "vehicle"),
        ("cars", "vehicle"),
        ("engine_idling", "vehicle"),
        ("drone", "vehicle"),
        # Substrings that are not the word.
        ("scarlet tanager", "unknown"),
        ("cardboard box", "unknown"),
        ("begun", "unknown"),
        ("stalking", "unknown"),
        ("education", "unknown"),
        ("sirith", "unknown"),
        ("", "unknown"),
    ],
)
def test_name_fallback_matches_whole_words(label: str, category: str) -> None:
    assert label_category_for_name(label) == category
