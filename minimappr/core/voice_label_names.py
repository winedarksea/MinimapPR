"""Which labels are people's voices, for lists that must not offer speech.

Categories alone do not tell: the taxonomy files chainsaws and music under ``human``
too, and "Conversation" under ``unknown``. A ``human`` label that is not known to be
something else counts as a voice, so a new model's name for speech is left out.
"""

from __future__ import annotations

from minimappr.core.birdnet_label_categories import (
    BIRDNET_V3_SOUND_SOURCE_CLASS_CATEGORIES,
    BIRDNET_V24_NON_SPECIES_CLASS_CATEGORIES,
    HUMAN_CATEGORY,
)

VOICE_LABEL_CATEGORIES = frozenset({"speech", "person", HUMAN_CATEGORY})

_BIRDNET_VOICE_LABELS = frozenset({"human vocal", "human non-vocal", "human whistle"})

# Filed as ``human`` because people cause them.
HUMAN_CATEGORY_LABELS_WITHOUT_VOICE = (
    frozenset(
        label
        for vocabulary in (BIRDNET_V24_NON_SPECIES_CLASS_CATEGORIES, BIRDNET_V3_SOUND_SOURCE_CLASS_CATEGORIES)
        for label, category in vocabulary.items()
        if category == HUMAN_CATEGORY
    )
    - _BIRDNET_VOICE_LABELS
)

# YAMNet classes in which words can be heard, lower-cased. Laughter, crying, "Whoop" and
# "Bellow" are not here: YAMNet gives those names to animals as well, coyotes among them.
VOICE_LABELS = _BIRDNET_VOICE_LABELS | {
    "speech", "child speech, kid speaking", "conversation", "narration, monologue", "babbling", "speech synthesizer",
    "shout", "yell", "children shouting", "screaming", "whispering", "singing", "child singing", "synthetic singing",
    "chant", "chatter", "crowd", "hubbub, speech noise, speech babble", "children playing",
}
