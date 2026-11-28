"""Plan 3A end to end: a localized fix reaches /ws/live as a flat ``track_update``
only when ``live_track_publishing_enabled``."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from minimappr.core.localized_render_handoff_hooks import SOLVE_ORIGIN_PYTHON_INGEST
from minimappr.main import app
from tests.test_position_observation_pipeline import _localized_product

MAX_WS_MESSAGES_BEFORE_SENTINEL = 50
SENTINEL_EVENT_TYPE = "test_sentinel_3a"


def _configure_env(monkeypatch, tmp_path: Path, *, publishing_enabled: bool) -> None:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    monkeypatch.setenv("MINIMAPPR_LIVE_TRACK_PUBLISHING_ENABLED", "true" if publishing_enabled else "false")
    monkeypatch.setenv("MINIMAPPR_LIVE_TRACK_PROVISIONAL_TRACKS_VISIBLE_ENABLED", "true")


async def _observe_one_fix() -> None:
    pipeline = app.state.fusion_node._localization_seam_collaborators.position_observation_sink
    await pipeline.observe_localized_solve(
        localized_product=_localized_product(candidate_id="evt-ws-3a", position_m=(12.0, 4.0, 2.0)),
        reporting_modality="localized",
        solve_origin=SOLVE_ORIGIN_PYTHON_INGEST,
    )
    await pipeline.drain()
    await pipeline._live_track_publisher.flush()
    # Everything published before this is already on the socket ahead of it.
    await app.state.live_hub.broadcast({"type": SENTINEL_EVENT_TYPE})


def _messages_until_sentinel(websocket) -> list[dict]:
    received = []
    for _ in range(MAX_WS_MESSAGES_BEFORE_SENTINEL):
        message = websocket.receive_json()
        if message.get("type") == SENTINEL_EVENT_TYPE:
            return received
        received.append(message)
    raise AssertionError("sentinel never reached /ws/live")


def test_fix_reaches_ws_live_as_flat_track_update_when_enabled(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, publishing_enabled=True)
    with TestClient(app) as client, client.websocket_connect("/ws/live") as websocket:
        client.portal.call(_observe_one_fix)
        track_updates = [m for m in _messages_until_sentinel(websocket) if m.get("type") == "track_update"]
    [update] = track_updates
    assert update["provisional"] is True
    assert update["position_m"] == [12.0, 4.0, 2.0]
    assert update["track_id"].startswith("trk-")
    assert "track" not in update


def test_nothing_new_on_ws_live_when_disabled(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path, publishing_enabled=False)
    with TestClient(app) as client, client.websocket_connect("/ws/live") as websocket:
        client.portal.call(_observe_one_fix)
        received_types = {m.get("type") for m in _messages_until_sentinel(websocket)}
    assert "track_update" not in received_types and "track_removed" not in received_types
