"""Records what the real API answers for the scene in ``ux_fixture_scene``.

The answers are the JSON files the browser harness serves (``minimappr-frontend/tests/ux/fixtures``).
``test_ux_fixture_contract.py`` compares them with a fresh recording, so a changed model or route
cannot leave the browser tests running on payloads the server no longer sends. Rewrite the files with
``UX_FIXTURES_UPDATE=1 python -m pytest tests/test_ux_fixture_contract.py``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from minimappr.main import app
from tests.ux_fixture_scene import (
    SCENE_NOW_NS,
    SCENE_REVIEWS,
    SITE_ORIGIN,
    live_scene_detections,
    past_scene_detections,
    scene_alerts,
    scene_entities,
    scene_nodes,
    scene_tracks,
    scene_zone_occupancy,
    scene_zones,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "minimappr-frontend" / "tests" / "ux" / "fixtures"

LIVE_LIST_SECONDS = 600.0
SCENE_ENVIRONMENT = {
    "MINIMAPPR_INGEST_SIDECAR_ENABLED": "false",
    "MINIMAPPR_INGEST_BACKEND": "python",
    "MINIMAPPR_ENTITY_REPORTING_ENABLED": "true",
    "MINIMAPPR_COORDINATE_MODE": "geodetic",
    "MINIMAPPR_SITE_ORIGIN_SOURCE": "manual",
    "MINIMAPPR_SITE_ORIGIN_LAT": str(SITE_ORIGIN.lat),
    "MINIMAPPR_SITE_ORIGIN_LON": str(SITE_ORIGIN.lon),
    "MINIMAPPR_SITE_ORIGIN_ALT_M": str(SITE_ORIGIN.alt_m),
    # Keeps the past calls, made for the Analysis pages, out of the live list.
    "MINIMAPPR_COP_DETECTIONS_MAX_AGE_SECONDS": str(LIVE_LIST_SECONDS),
}

# File name -> address. Recorded and compared value for value.
RECORDED_ROUTES = {
    "nodes": "/api/v1/nodes?limit=64",
    "tracks": "/api/v1/tracks?limit=100",
    "detections": "/api/v1/detections?limit=50",
    "alerts": "/api/v1/alerts?limit=50",
    "zones": "/api/v1/zones",
    "overlays": "/api/v1/overlays",
    "omni_detection_summary": "/api/v1/nodes/omni-detection-summary",
    "transcripts": "/api/v1/transcripts?limit=50",
    "known_labels": "/api/v1/labels",
    "analytics_classifiers": "/api/v1/analytics/classifiers",
    "analytics_labels": "/api/v1/analytics/labels?window=7d",
    "analytics_label_detail": "/api/v1/analytics/labels/American%20Robin?window=30d&recent_limit=50&tz=America/Chicago",
    "analytics_daily": "/api/v1/analytics/daily?end=2026-06-10T15:00:00Z&hours=24&tz=America/Chicago",
    "analytics_heatmap": "/api/v1/analytics/heatmap?window=7d&bin=0.0001&max_bins=5000",
    "analytics_detections": "/api/v1/analytics/detections?window=7d&limit=50&tz=America/Chicago",
    "review_queue": "/api/v1/review/queue?limit=50",
}


def seed_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "scene.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    for name, value in SCENE_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(time, "time_ns", lambda: SCENE_NOW_NS)


async def _store_scene(storage: Any) -> None:
    for spec, last_seen_ns in scene_nodes():
        await storage.upsert_node(spec, last_seen_ns, spec.position_geo)
    for track in scene_tracks():
        await storage.upsert_track(track)
    detections = [*live_scene_detections(), *past_scene_detections()]
    for label in sorted({detection.label for detection in detections}):
        await storage.upsert_label(name=label, category="wildlife", source="birdnet", created_ns=SCENE_NOW_NS)
    for detection in detections:
        await storage.insert_detection(detection, detection.snippet_path, None)
    for review in SCENE_REVIEWS:
        await storage.update_detection_review(
            detection_id=review.detection_id, review_state=review.review_state, review_label_id=None,
            review_label=review.review_label, review_label_category="wildlife" if review.review_label else None,
            review_notes=review.review_notes, promote_to_training=False, training_example_kind=None,
            review_updated_ns=SCENE_NOW_NS,
        )
    for alert in scene_alerts():
        await storage.insert_alert(**alert)
    for zone in scene_zones():
        await storage.upsert_zone(
            zone_id=zone.id, name=zone.name, zone_type=zone.zone_type.value, polygon_geo=zone.polygon_geo,
            properties=zone.properties, created_ns=SCENE_NOW_NS,
        )


def record_scene(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Every fixture by file name, as the server answers now."""
    seed_environment(monkeypatch, tmp_path)
    recorded: dict[str, Any] = {"clock": {"now_ns": SCENE_NOW_NS}}
    with TestClient(app) as client:
        client.portal.call(_store_scene, app.state.storage)
        for name, address in RECORDED_ROUTES.items():
            answer = client.get(address)
            assert answer.status_code == 200, f"{address}: {answer.status_code} {answer.text[:300]}"
            recorded[name] = answer.json()
        for name in ("config", "cop/status", "fusion/status"):
            answer = client.get(f"/api/v1/{name}")
            assert answer.status_code == 200, f"{name}: {answer.text[:300]}"
            recorded[name.replace("/", "_")] = answer.json()
    # The test's own temporary directory; the only value here that differs on every run.
    recorded["config"]["classifier_routing_config_path"] = "data/classifier_routing.json"
    # These two live in the running node's memory, not in the database.
    recorded["entities"] = scene_entities().model_dump(mode="json")
    recorded["zone_occupancy"] = [state.model_dump(mode="json") for state in scene_zone_occupancy()]
    return recorded


def fixture_text(value: Any) -> str:
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
