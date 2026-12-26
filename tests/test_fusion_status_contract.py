"""``GET /api/v1/fusion/status`` sends everything ``FusionNode.status()`` reports."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from minimappr.api.plain_json_values import plain_json_value
from minimappr.main import app
from minimappr.models import FusionStatusResponse


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "status.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    with TestClient(app, raise_server_exceptions=False) as opened:
        yield opened


def test_the_response_model_declares_every_key_the_node_reports(client) -> None:
    """FastAPI drops an undeclared key without a word: that is how the drought warning was lost."""
    reported = client.portal.call(app.state.fusion_node.status)
    assert set(reported) == set(FusionStatusResponse.model_fields)
    assert set(client.get("/api/v1/fusion/status").json()) == set(reported)


def test_a_drought_reaches_the_client(client) -> None:
    assert client.get("/api/v1/fusion/status").json()["health"]["active_drought"] is False
    now_ns = time.monotonic_ns()
    app.state.fusion_node._metrics.last_trigger_enqueue_ns = time.time_ns()
    app.state.fusion_node._detection_progress.detection_emitted(now_ns=now_ns - 120 * 1_000_000_000)
    quiet = client.get("/api/v1/fusion/status").json()["health"]
    assert quiet["active_drought"] is False, "a trigger without a detection alone is no stop"
    for worker_number in range(len(app.state.fusion_node._localization_workers)):
        app.state.fusion_node._detection_progress.item_started(
            stage_name="localization", item_id=f"stuck-{worker_number}", now_ns=now_ns - 90 * 1_000_000_000
        )

    status = client.get("/api/v1/fusion/status").json()

    assert status["health"]["active_drought"] is True
    assert status["health"]["detection_stop_reason"] == "triggers_not_processed"
    assert status["health"]["seconds_since_last_emission"] >= 120.0
    assert isinstance(status["buffer_state"], list)
    assert status["trigger_funnel"].keys() == app.state.fusion_node._ingest_processor.trigger_funnel_snapshot().keys()
    assert isinstance(status["omni_scanner"]["enabled"], bool)


def test_odd_numbers_and_keys_do_not_break_the_status(client, monkeypatch) -> None:
    node = app.state.fusion_node
    reported = client.portal.call(node.status)
    reported["trigger_funnel"] = {7: {("node", 1): np.int64(3)}}
    reported["omni_scanner"] = {"peak": math.inf, "rms": np.float32("nan"), "excess_db": np.float32(1.5)}
    reported["buffer_state"] = [{"sensor_id": "a", "end_time_ns": np.int64(9)}]
    reported["health"]["seconds_since_last_emission"] = math.nan

    async def odd_status() -> dict:
        return reported

    monkeypatch.setattr(node, "status", odd_status)
    answer = client.get("/api/v1/fusion/status")

    assert answer.status_code == 200
    status = answer.json()
    assert status["trigger_funnel"] == {"7": {"('node', 1)": 3}}
    assert status["omni_scanner"] == {"peak": None, "rms": None, "excess_db": 1.5}
    assert status["buffer_state"] == [{"sensor_id": "a", "end_time_ns": 9}]
    assert status["health"]["seconds_since_last_emission"] is None


def test_plain_values_pass_unchanged() -> None:
    value = {"a": [1, 2.5, None, True, "x"], "b": {"c": []}}
    assert plain_json_value(value) == value
