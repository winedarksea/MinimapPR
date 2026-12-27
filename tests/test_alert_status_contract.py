"""Alert statuses: the list filter, the open count, and the move away from ``escalated``."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.main import app
from minimappr.storage.db import Storage

SECOND_NS = 1_000_000_000
ALERT_COLUMNS = "id, timestamp_ns, rule_id, destination, priority, status, updated_ns, payload_json"


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    with TestClient(app) as opened:
        yield opened


def _store_alert(client: TestClient, alert_id: str, status: str, *, age_seconds: float = 0.0) -> None:
    async def insert() -> None:
        await app.state.storage.insert_alert(
            alert_id=alert_id, timestamp_ns=time.time_ns() - int(age_seconds * SECOND_NS), rule_id="r",
            detection_id=None, track_id=None, destination="cop", priority="normal", status=status, payload={},
        )

    client.portal.call(insert)


def _listed_ids(client: TestClient, **params: object) -> list[str]:
    answer = client.get("/api/v1/alerts", params=params)
    assert answer.status_code == 200, answer.text
    return [alert["id"] for alert in answer.json()]


def test_an_old_open_alert_is_found_behind_many_newer_dismissed_ones(client) -> None:
    _store_alert(client, "old-open", "sent", age_seconds=86_400)
    for index in range(60):
        _store_alert(client, f"dismissed-{index}", "dismissed", age_seconds=index)

    assert "old-open" not in _listed_ids(client, limit=50)
    assert _listed_ids(client, limit=50, status=["sent", "action_failed"]) == ["old-open"]


def test_several_statuses_are_merged_newest_first_and_then_limited(client) -> None:
    for index, status in enumerate(["sent", "action_failed", "sent", "acknowledged", "action_failed", "dismissed"]):
        _store_alert(client, f"{index}-{status}", status, age_seconds=index)

    asked = ["action_failed", "sent", "sent"]  # A repeated status must not repeat rows.
    assert _listed_ids(client, status=asked) == ["0-sent", "1-action_failed", "2-sent", "4-action_failed"]
    assert _listed_ids(client, status=asked, limit=2) == ["0-sent", "1-action_failed"]
    assert len(_listed_ids(client)) == 6


@pytest.mark.parametrize("status", ["nonsense", "escalated", "", "sent,action_failed"])
def test_an_unknown_status_is_refused_for_the_list_and_for_a_change(client, status: str) -> None:
    _store_alert(client, "a1", "sent")
    assert client.get("/api/v1/alerts", params={"status": status}).status_code == 422
    assert client.get("/api/v1/alerts", params={"status": ["sent", status]}).status_code == 422
    assert client.patch("/api/v1/alerts/a1", params={"status": status}).status_code == 422
    assert _listed_ids(client, status="sent") == ["a1"]


def test_a_person_cannot_report_a_failure_of_the_rule(client) -> None:
    """``action_failed`` says what became of the rule's own action, which only the server knows."""
    _store_alert(client, "a1", "sent")
    refused = client.patch("/api/v1/alerts/a1", params={"status": "action_failed", "reason": "forged"})
    assert refused.status_code == 422
    assert "action_failed" in refused.json()["detail"]
    [alert] = client.get("/api/v1/alerts").json()
    assert (alert["status"], alert["payload"]) == ("sent", {})
    for status in ("acknowledged", "dismissed", "sent"):
        assert client.patch("/api/v1/alerts/a1", params={"status": status}).status_code == 200


def test_the_open_count_is_the_open_list_and_drops_at_once(client) -> None:
    _store_alert(client, "old-open", "sent", age_seconds=86_400)
    _store_alert(client, "old-failed", "action_failed", age_seconds=86_400)
    _store_alert(client, "new-dismissed", "dismissed", age_seconds=5)
    _store_alert(client, "new-acknowledged", "acknowledged", age_seconds=5)

    def counts() -> tuple[int, int]:
        status = client.get("/api/v1/cop/status").json()
        return status["open_alerts"], status["recent_alert_count"]

    assert counts() == (2, 2)
    for alert_id in _listed_ids(client, status=["sent", "action_failed"]):
        client.patch(f"/api/v1/alerts/{alert_id}", params={"status": "dismissed"})
    assert counts() == (0, 2)


# Stored payload -> what the row becomes.
ESCALATED_ROWS = {
    "raised": ({"error": "RuntimeError: boom"}, "action_failed"),
    "refused": ({"delivered": False, "failure_class": "not_calibrated"}, "action_failed"),
    "class-only": ({"failure_class": "timeout"}, "action_failed"),
    "undelivered": ({"delivered": False}, "action_failed"),
    "failed-then-escalated": ({"error": "x", "operator_reason": "operator escalation from COP triage"}, "action_failed"),
    "by-operator": ({"operator_reason": "operator escalation from COP triage"}, "sent"),
    "empty": ({}, "sent"),
    # A camera that did its job stores ``failure_class: null``.
    "delivered-camera": ({"delivered": True, "skipped": False, "failure_class": None}, "sent"),
    # A routine skip was never a failure; a person escalated it afterwards.
    "skipped-camera": ({"delivered": False, "skipped": True, "failure_class": "superseded"}, "sent"),
    "error-in-the-rule-text": ({"payload": {"error": "words of the rule"}}, "sent"),
}


async def _migrated(db_path: Path) -> list[tuple]:
    storage = Storage(db_path)
    await storage.initialize()
    await storage.close()
    with sqlite3.connect(db_path) as db:
        return db.execute(f"SELECT {ALERT_COLUMNS} FROM alerts ORDER BY id").fetchall()


async def test_escalated_rows_become_failed_or_open_and_nothing_else_changes(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    await _migrated(db_path)
    rows = {alert_id: ("escalated", json.dumps(payload)) for alert_id, (payload, _) in ESCALATED_ROWS.items()}
    rows["unreadable"] = ("escalated", "{not json")
    rows["a-list"] = ("escalated", "[1]")
    for status in ("sent", "acknowledged", "dismissed"):
        rows[f"other-{status}"] = (status, json.dumps({"error": "kept", "delivered": False}))
    # More than one batch.
    rows |= {f"bulk-{index:04}": ("escalated", '{"error":"x"}') for index in range(1_203)}
    with sqlite3.connect(db_path) as db:
        db.executemany(
            f"INSERT INTO alerts ({ALERT_COLUMNS}) VALUES (?, 5, 'r', 'cop', 'high', ?, 7, ?)",
            [(alert_id, status, payload) for alert_id, (status, payload) in rows.items()],
        )

    first = await _migrated(db_path)

    status_by_id = {row[0]: row[5] for row in first}
    expected = {alert_id: status for alert_id, (_, status) in ESCALATED_ROWS.items()}
    expected |= {"unreadable": "sent", "a-list": "sent"}
    expected |= {f"other-{status}": status for status in ("sent", "acknowledged", "dismissed")}
    expected |= {alert_id: "action_failed" for alert_id in rows if alert_id.startswith("bulk-")}
    assert status_by_id == expected
    assert {row[0]: (row[1], row[6], row[7]) for row in first} == {
        alert_id: (5, 7, payload) for alert_id, (_, payload) in rows.items()
    }
    assert await _migrated(db_path) == first


async def test_the_status_queries_use_the_status_index(tmp_path: Path) -> None:
    db_path = tmp_path / "plan.db"
    await _migrated(db_path)
    with sqlite3.connect(db_path) as db:
        plan = db.execute(
            "EXPLAIN QUERY PLAN SELECT COUNT(1) FROM alerts WHERE status IN ('sent', 'action_failed')"
        ).fetchall()
    assert "idx_alerts_status_ts" in str(plan)
