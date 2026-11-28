"""Wave 3 integration: consumers of the 'aerial' category (plan 3D) keep working
when ``tracking_aerial_category_enabled`` moves drones out of 'vehicle'."""

from __future__ import annotations

from minimappr.classifiers.base import ClassificationResult
from minimappr.config import Settings
from minimappr.core.aerial_track_category import AERIAL_LABEL_CATEGORY, hass_detection_classes_with_aerial
from minimappr.core.classification import _resolve_label_category
from minimappr.core.hass.discovery import detection_device_class
from minimappr.core.taxonomy import RuntimeTaxonomyProvider


def _birdnet_v3_aircraft_result() -> ClassificationResult:
    return ClassificationResult(
        label="aircraft",
        confidence=0.9,
        features={
            "model": "birdnet_v3",
            "raw_species": "Aircraft_Aircraft",
            "scientific_name": "Aircraft",
            "taxon_group": "Anthropogenic",
        },
    )


def test_birdnet_aircraft_files_under_aerial_only_with_the_flag() -> None:
    result = _birdnet_v3_aircraft_result()
    assert _resolve_label_category(result, RuntimeTaxonomyProvider()) == "vehicle"
    enabled_provider = RuntimeTaxonomyProvider(aerial_category_enabled=True)
    assert _resolve_label_category(result, enabled_provider) == AERIAL_LABEL_CATEGORY


def test_birdnet_ground_vehicle_classes_stay_vehicle_with_the_flag() -> None:
    engine = ClassificationResult(
        label="engine",
        confidence=0.9,
        features={"model": "birdnet_v3", "scientific_name": "Engine", "taxon_group": "Anthropogenic"},
    )
    assert _resolve_label_category(engine, RuntimeTaxonomyProvider(aerial_category_enabled=True)) == "vehicle"


def test_hass_detection_classes_gain_aerial_next_to_vehicle_only_with_the_flag() -> None:
    defaults = Settings().hass_detection_classes
    assert Settings().hass_config().detection_classes == tuple(defaults)
    enabled = Settings(tracking_aerial_category_enabled=True).hass_config().detection_classes
    assert enabled == (*defaults, AERIAL_LABEL_CATEGORY)
    # An operator list without vehicle, or already naming aerial, is left alone.
    assert hass_detection_classes_with_aerial(("security",), aerial_category_enabled=True) == ("security",)
    assert hass_detection_classes_with_aerial(("vehicle", "aerial"), aerial_category_enabled=True) == (
        "vehicle",
        "aerial",
    )


def test_hass_aerial_sensor_uses_the_motion_device_class_like_vehicle() -> None:
    assert detection_device_class(AERIAL_LABEL_CATEGORY) == detection_device_class("vehicle") == "motion"
