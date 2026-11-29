"""Generic YAMNet bird/animal labels join species entities (Wave 1 review)."""

from __future__ import annotations

from bird_entity_helpers import ROBIN, TANAGER, observation, sequential_registry

from minimappr.config import Settings


def test_generic_then_species_bout_of_one_bird_is_one_entity_labelled_with_the_species() -> None:
    registry = sequential_registry(generic_label_absorption_enabled=True)
    first = registry.observe(observation(at_s=0.0, label="Bird", confidence=0.95))
    second = registry.observe(observation(at_s=3.0, label=ROBIN, confidence=0.5))
    assert second.entity.entity_id == first.entity.entity_id
    assert second.entity.species_top_label == ROBIN
    third = registry.observe(observation(at_s=6.0, label="Animal", confidence=0.99))
    assert third.entity.entity_id == first.entity.entity_id
    assert third.entity.species_top_label == ROBIN


def test_two_species_still_open_two_entities() -> None:
    registry = sequential_registry(generic_label_absorption_enabled=True)
    robin = registry.observe(observation(at_s=0.0, label=ROBIN))
    tanager = registry.observe(observation(at_s=1.0, label=TANAGER))
    assert robin.entity.entity_id != tanager.entity.entity_id


def test_disabled_keeps_generic_and_species_entities_apart() -> None:
    registry = sequential_registry(generic_label_absorption_enabled=False)
    generic = registry.observe(observation(at_s=0.0, label="Bird", confidence=0.95))
    species = registry.observe(observation(at_s=3.0, label=ROBIN, confidence=0.5))
    assert generic.entity.entity_id != species.entity.entity_id


def test_setting_follows_onset_attribution() -> None:
    assert not Settings().entity_reporting_config().generic_label_absorption_enabled
    assert Settings(onset_attribution_enabled=True).entity_reporting_config().generic_label_absorption_enabled
