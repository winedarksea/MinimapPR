"""Category implied by the words of a label's name (the taxonomy's last resort).

Matches whole words: as substrings, "car" filed "Carnatic music" and "Shuffling
cards" under vehicle. Whole words lose plurals and joined spellings, so those
are listed. ``security`` and ``human`` drive alerts: add the joined spelling
here before a model starts emitting one.
"""

from __future__ import annotations

import re

UNKNOWN_CATEGORY = "unknown"

# First category with a matching word wins, so the order is part of the
# contract: "Car alarm" and "Fire engine, fire truck (siren)" are vehicles.
CATEGORY_WORDS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "wildlife",
        frozenset(
            "bird birds birdsong birdsongs birdcall birdcalls "
            "wild wildlife wildfowl wildcat wildcats wildebeest animal animals "
            "canid canids canidae feline felines coyote coyotes "
            "dog dogs bulldog bulldogs sheepdog sheepdogs "
            "cat cats bobcat bobcats polecat polecats catfish caterwaul caterwauling cattle "
            "flycatcher flycatchers gnatcatcher gnatcatchers oystercatcher oystercatchers "
            "hawk hawks goshawk goshawks nighthawk nighthawks sparrowhawk sparrowhawks".split()
        ),
    ),
    (
        "human",
        frozenset(
            "speech speeches voice voices voiced shout shouts shouted shouting "
            "scream screams screamed screaming human humans talk talks talked talking talker talkers".split()
        ),
    ),
    (
        "vehicle",
        frozenset(
            "engine engines machine machines machinery vehicle vehicles drone drones aircraft aircrafts "
            "car cars racecar racecars railcar railcars streetcar streetcars motorcar motorcars "
            "truck trucks firetruck firetrucks".split()
        ),
    ),
    (
        "security",
        frozenset(
            "gun guns gunshot gunshots gunfire gunfight gunblast handgun handguns shotgun shotguns "
            "machinegun machineguns airgun airguns "
            "glass glasses glassbreak glassbreaking alarm alarms smokealarm firealarm siren sirens "
            "fire fires fired firework fireworks firecracker firecrackers firearm firearms "
            "campfire bonfire wildfire wildfires backfire crossfire "
            "explosion explosions impulse impulses".split()
        ),
    ),
)
# Words that mean something else together than in the category order above: "machine" alone is a vehicle.
CATEGORY_WORD_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    ("security", frozenset({"machine", "gun"})),
    ("security", frozenset({"machine", "guns"})),
)
# English joins any qualifier onto "bird" (hummingbird, blackbird, tailorbird).
WILDLIFE_WORD_ENDINGS = ("bird", "birds")

_WORD_PATTERN = re.compile(r"[^\W\d_]+")
# "GlassBreak": custom model labels are joined this way.
_CAMEL_CASE_BOUNDARY_PATTERN = re.compile(r"(?<=[a-z])(?=[A-Z])")


def words_in_label_name(label: str) -> frozenset[str]:
    """Lower-cased words, split on underscores, digits, punctuation and camelCase."""
    return frozenset(_WORD_PATTERN.findall(_CAMEL_CASE_BOUNDARY_PATTERN.sub(" ", label).lower()))


def category_for_label_name_words(label: str) -> str:
    words = words_in_label_name(label)
    if any(word.endswith(WILDLIFE_WORD_ENDINGS) for word in words):
        return "wildlife"
    for category, word_group in CATEGORY_WORD_GROUPS:
        if word_group <= words:
            return category
    for category, category_words in CATEGORY_WORDS:
        if not category_words.isdisjoint(words):
            return category
    return UNKNOWN_CATEGORY
