"""Generic bird/animal labels and bird entities (Wave 1 review, bird chorus gate).

A YAMNet "Bird" / "Animal" bout (BirdNET abstained on that clip) says the same
thing about a bird as a species bout, only less: it must neither open a second
entity beside the species entity of the bird it came from, nor keep a species
entity it joined labelled "Bird". With ``generic_label_absorption_enabled``:

* a generic-labelled detection may absorb into any entity (species or
  generic), and a species detection into a generic-labelled entity; the
  spatial and time gates are unchanged;
* an entity's top label is its best species when it has one, else its best
  generic label.

The generic set is the composite's (``composite_species_precedence``). Gated by
``onset_attribution_enabled`` (a Wave 1 bird flag) so default runs are unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping

from minimappr.classifiers.composite_species_precedence import is_generic_bird_or_animal_label
from minimappr.core.bird_entity_model import BirdEntityRecord


def label_may_join_entity(
    entity: BirdEntityRecord, label: str, *, min_species_belief: float, generic_label_absorption_enabled: bool
) -> bool:
    """Species half of the absorption test (see module docstring)."""
    if entity.believes_label(label, min_species_belief):
        return True
    if not generic_label_absorption_enabled:
        return False
    return is_generic_bird_or_animal_label(label) or is_generic_bird_or_animal_label(entity.species_top_label)


def top_label_of_belief(belief: Mapping[str, float], *, generic_label_absorption_enabled: bool) -> tuple[str, float]:
    """The belief's top label: the best species over any generic label when enabled."""
    candidates = belief
    if generic_label_absorption_enabled:
        species_only = {label: p for label, p in belief.items() if not is_generic_bird_or_animal_label(label)}
        candidates = species_only or belief
    top_label, top_probability = max(candidates.items(), key=lambda item: item[1])
    return top_label, float(top_probability)


__all__ = ["label_may_join_entity", "top_label_of_belief"]
