"""Environment the full app is started with for replay benchmarks and e2e tests.

Two ingest backends share one base: the app launching and supervising the
real Rust sidecar (``FULL_APP_BASE_ENVIRONMENT``), or the app's own Python
direct ingest with the sidecar off (``DIRECT_INGEST_BASE_ENVIRONMENT``).
Settings are read by ``Settings.from_env()`` when the app's lifespan starts,
so the environment must be in place before ``TestClient(app)`` is entered;
``scoped_environment`` sets it and restores the previous values afterwards
(usable with or without pytest's ``monkeypatch``).

Also here: the deterministic stub classifiers (a constant-answer helper
process for the sidecar, ``ConstantBirdClassifier`` for direct ingest) and
the site environment derived from a calibration bundle's manifest.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.classifiers.base import AudioClassifier
from minimappr.models import ClassificationResult

MEBIBYTE = 1024 * 1024
FAKE_CLASSIFIER_LABEL = "winter wren"
FAKE_CLASSIFIER_CONFIDENCE = 0.91
FAKE_CLASSIFIER_RUNNER_UP_LABEL = "sparrow"
FAKE_CLASSIFIER_RUNNER_UP_CONFIDENCE = 0.04

# Sidecar budgets small enough for a test box; shared by both launch modes.
SIDECAR_TEST_BUDGET_ENVIRONMENT = {
    "MINIMAPPR_SIDECAR_TOTAL_JOURNAL_BUDGET_BYTES": str(32 * MEBIBYTE),
    "MINIMAPPR_SIDECAR_ADMISSION_RESERVE_BYTES": str(4 * MEBIBYTE),
    "MINIMAPPR_SIDECAR_DERIVED_CACHE_BUDGET_BYTES": str(16 * MEBIBYTE),
    "MINIMAPPR_SIDECAR_DERIVED_CACHE_ADMISSION_RESERVE_BYTES": str(2 * MEBIBYTE),
}

# Full-app settings: hybrid beamformed classification through the sidecar, a
# trigger that fires on any signal and no cooldown. Tests override per scene.
FULL_APP_BASE_ENVIRONMENT = {
    "MINIMAPPR_INGEST_STORAGE_MODE": "journal",
    "MINIMAPPR_DIRECT_INGEST_ENABLED": "false",
    "MINIMAPPR_INGEST_SIDECAR_ENABLED": "true",
    "MINIMAPPR_SIDECAR_ALLOW_NON_TMPFS_JOURNAL": "true",
    "MINIMAPPR_BIRDNET_ENABLED": "true",
    "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE": "beamformed",
    "MINIMAPPR_LOCALIZATION_ALGORITHM": "srp_phat",
    "MINIMAPPR_LOCALIZATION_STRATEGY": "fixed",
    "MINIMAPPR_LOCALIZATION_BAND_MIN_HZ": "300.0",
    "MINIMAPPR_LOCALIZATION_BAND_MAX_HZ": "3500.0",
    "MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED": "true",
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": "30.0",
    "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS": "32.0",
    "MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M": "0.05",
    "MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M": "0.3",
    "MINIMAPPR_DEFAULT_TEMPERATURE_C": "20.0",
    "MINIMAPPR_DEFAULT_HUMIDITY": "0.5",
    "MINIMAPPR_INGEST_SPOOL_POLL_INTERVAL_SECONDS": "0.05",
    "MINIMAPPR_TRIGGER_RMS": "0.000001",
    "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": "0",
    "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS": "0.02",
    "MINIMAPPR_FUSION_WORKER_COUNT": "1",
    "MINIMAPPR_SNIPPET_RETENTION_SECONDS": "0",
    "MINIMAPPR_REPORTING_WINDOW_SECONDS": "1.0",
    "MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON": "",
    **SIDECAR_TEST_BUDGET_ENVIRONMENT,
}

# The sidecar base settings, with ingest routed to the app itself. Spool mode
# with a parked consumer: binary uploads are processed inline by the request.
DIRECT_INGEST_BASE_ENVIRONMENT = {
    **FULL_APP_BASE_ENVIRONMENT,
    "MINIMAPPR_DIRECT_INGEST_ENABLED": "true",
    "MINIMAPPR_INGEST_SIDECAR_ENABLED": "false",
    "MINIMAPPR_INGEST_STORAGE_MODE": "spool",
    "MINIMAPPR_INGEST_SPOOL_POLL_INTERVAL_SECONDS": "3600",
}


PERSISTED_CONFIG_OVERRIDES_FILE_NAME = "config_overrides.yml"


@contextmanager
def without_persisted_config_overrides() -> Iterator[None]:
    """``Settings.from_env()`` in the gate process reads shipped defaults plus
    the environment only (an empty overrides file; read-only use)."""
    with scoped_environment({"MINIMAPPR_CONFIG_PATH": os.devnull}):
        yield


def app_storage_environment(work_directory: Path) -> dict[str, str]:
    """Fresh DB, snippet, artifact, training and spool paths under ``work_directory``."""
    return {
        "MINIMAPPR_DB_PATH": str(work_directory / "replay_app.db"),
        "MINIMAPPR_SNIPPET_DIR": str(work_directory / "snippets"),
        "MINIMAPPR_LARGE_ARTIFACT_DIR": str(work_directory / "artifacts"),
        "MINIMAPPR_TRAINING_DATASET_DIR": str(work_directory / "training"),
        "MINIMAPPR_INGEST_SPOOL_DIR": str(work_directory / "spool"),
        # Persisted overrides beat env vars in Settings.from_env() and default
        # to the cwd-relative data/config.yml: a replay must not inherit the
        # checkout it is launched from, nor let that file mask an override.
        "MINIMAPPR_CONFIG_PATH": str(work_directory / PERSISTED_CONFIG_OVERRIDES_FILE_NAME),
    }


def bundle_site_environment(bundle: CalibrationBundle) -> dict[str, str]:
    """Site origin, coordinate mode and air state of the bundle, so the app's
    ENU frame is the one the bundle's positions and ground truth are in."""
    site = bundle.manifest["site"]
    origin = site["origin"]
    environment = bundle.manifest.get("environment") or {}
    site_environment = {
        "MINIMAPPR_SITE_ORIGIN_SOURCE": "manual",
        "MINIMAPPR_SITE_ORIGIN_LAT": repr(float(origin["lat"])),
        "MINIMAPPR_SITE_ORIGIN_LON": repr(float(origin["lon"])),
        "MINIMAPPR_SITE_ORIGIN_ALT_M": repr(float(origin.get("alt_m", 0.0))),
        "MINIMAPPR_COORDINATE_MODE": str(site.get("coordinate_mode", "flat")),
    }
    if environment.get("temperature_c") is not None:
        site_environment["MINIMAPPR_DEFAULT_TEMPERATURE_C"] = repr(float(environment["temperature_c"]))
    if environment.get("humidity_fraction") is not None:
        site_environment["MINIMAPPR_DEFAULT_HUMIDITY"] = repr(float(environment["humidity_fraction"]))
    return site_environment


@contextmanager
def scoped_environment(environment: Mapping[str, str]) -> Iterator[None]:
    """Set ``environment`` in ``os.environ`` and restore every touched name on exit."""
    previous = {name: os.environ.get(name) for name in environment}
    try:
        os.environ.update(environment)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def write_fake_sidecar_classifier_helper(directory: Path) -> Path:
    """A classifier helper process that always answers ``FAKE_CLASSIFIER_LABEL``."""
    helper_path = directory / "fake_sidecar_classifier_helper.py"
    response_scores = {
        FAKE_CLASSIFIER_LABEL: FAKE_CLASSIFIER_CONFIDENCE,
        FAKE_CLASSIFIER_RUNNER_UP_LABEL: FAKE_CLASSIFIER_RUNNER_UP_CONFIDENCE,
    }
    helper_path.write_text(
        "\n".join(
            [
                "import json",
                "import sys",
                "",
                "for line in sys.stdin:",
                "    if not line.strip():",
                "        continue",
                "    request = json.loads(line)",
                "    response = {",
                '        "request_id": request["request_id"],',
                f"        \"label\": {FAKE_CLASSIFIER_LABEL!r},",
                f"        \"label_confidence\": {FAKE_CLASSIFIER_CONFIDENCE!r},",
                f"        \"scores\": {response_scores!r},",
                "    }",
                '    sys.stdout.write(json.dumps(response) + "\\n")',
                "    sys.stdout.flush()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return helper_path


class ConstantBirdClassifier(AudioClassifier):
    """Direct-ingest twin of the fake sidecar helper: the same label for every clip."""

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        del samples, sample_rate_hz
        return ClassificationResult(
            label=FAKE_CLASSIFIER_LABEL,
            confidence=FAKE_CLASSIFIER_CONFIDENCE,
            scores={FAKE_CLASSIFIER_LABEL: FAKE_CLASSIFIER_CONFIDENCE},
            features={},
        )
