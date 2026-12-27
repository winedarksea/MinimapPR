"""A stored-call builder and an HTTP client for the tests of the Analysis routes."""

from __future__ import annotations

import itertools
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from minimappr.config import Settings
from minimappr.main import app
from minimappr.models import DetectionEvent, GeoPoint
from minimappr.storage.db import Storage

NOW_NS = int(datetime(2026, 12, 20, 18, 30, tzinfo=timezone.utc).timestamp()) * 1_000_000_000
MINUTE_NS = 60 * 1_000_000_000
_next_number = itertools.count()


@asynccontextmanager
async def analysis_client(monkeypatch, tmp_path: Path) -> AsyncIterator[tuple[httpx.AsyncClient, Storage]]:
    """The app on an empty database, with the clock stopped at ``NOW_NS``."""
    storage = Storage(tmp_path / "analysis.db")
    await storage.initialize()
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "analysis.db"))
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "combined")
    monkeypatch.setattr(app.state, "storage", storage, raising=False)
    monkeypatch.setattr(app.state, "settings", Settings.from_env(), raising=False)
    monkeypatch.setattr(time, "time_ns", lambda: NOW_NS)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, storage
    finally:
        await storage.close()


async def store_call(
    storage: Storage,
    label: str = "American Robin",
    *,
    minutes_ago: float = 10.0,
    category: str = "bird",
    score: float = 0.9,
    modality: str = "localized",
    geo: tuple[float, float] | None = (45.0, -93.0),
    review: tuple[str, str | None] | None = None,
    **feature_summary: Any,
) -> str:
    """Stores a call and, with ``review=(state, label)``, a person's decision. Returns its id."""
    detection_id = f"call-{next(_next_number):05d}"
    heard_ns = NOW_NS - round(minutes_ago * MINUTE_NS)
    await storage.insert_detection(
        DetectionEvent(
            id=detection_id, timestamp_ns=heard_ns, toa_ns=heard_ns, tor_ns=heard_ns, reporting_modality=modality,
            position_m=(1.0, 2.0, 0.0), position_geo=GeoPoint(lat=geo[0], lon=geo[1], alt_m=0.0) if geo else None,
            confidence=0.9, gdop=1.0, label=label, label_category=category, label_confidence=score,
            reference_sensor="mic-1:ch0", feature_summary=feature_summary,
        ),
        snippet_path=None,
        snippet_expires_ns=None,
    )
    if review is not None:
        await review_call(storage, detection_id, *review)
    return detection_id


async def review_call(storage: Storage, detection_id: str, state: str, label: str | None = None) -> None:
    await storage.update_detection_review(
        detection_id=detection_id, review_state=state, review_label_id=None, review_label=label,
        review_label_category="reviewed bird" if label else None, review_notes=None, promote_to_training=False,
        training_example_kind=None, review_updated_ns=NOW_NS,
    )


async def answer_of(client: httpx.AsyncClient, route: str, **params: Any) -> dict[str, Any]:
    answer = await client.get(f"/api/v1/analytics/{route}", params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def all_pages(client: httpx.AsyncClient, **params: Any) -> list[dict[str, Any]]:
    pages = [await answer_of(client, "detections", **params)]
    while pages[-1]["next_cursor"] is not None:
        pages.append(await answer_of(client, "detections", **params, cursor=pages[-1]["next_cursor"]))
    return pages


def ids_of(pages: list[dict[str, Any]]) -> list[str]:
    return [detection["id"] for page in pages for detection in page["detections"]]
