"""Launch-env defaults for a settings object without a key come from
``Settings``' own defaults, not literals mirrored in ``ingest_sidecar_runtime``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from minimappr.config import Settings
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment


def test_min_localization_confidence_default_is_the_settings_default() -> None:
    settings_double = SimpleNamespace(ingest_spool_dir=Path("/tmp/spool"))
    environment = build_ingest_sidecar_environment(
        settings_double, default_classifier_command_json_builder=lambda _settings: None
    )
    assert environment["MINIMAPPR_MIN_LOCALIZATION_CONFIDENCE"] == str(Settings().min_localization_confidence)


def test_min_localization_confidence_is_forwarded_from_settings() -> None:
    environment = build_ingest_sidecar_environment(
        Settings(min_localization_confidence=0.37), default_classifier_command_json_builder=lambda _settings: None
    )
    assert environment["MINIMAPPR_MIN_LOCALIZATION_CONFIDENCE"] == "0.37"
