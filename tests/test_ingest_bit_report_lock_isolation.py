"""A node's own overflow report must not hold up the answer to its audio.

The report is written because the node's queue overflowed. Waiting for the
write lock there stalls the next upload and makes the node drop more.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from minimappr.core.ingest_metadata_writer import IngestMetadataWriter
from minimappr.main import app
from minimappr.utils.audio import encode_pcm16le_b64
from tests.test_http_api import _binary_frame, _binary_ingest_payload, _configure_env

NODE_ID = "binary-node-1"
# Far under the 5 s route timeout that ends the wait on the unfixed route.
ANSWER_BUDGET_SECONDS = 2.0
FRAME_SAMPLES = 256


def _post_batch(client: TestClient, *, sequence: int, queue_overflows: int):
    silence = np.zeros((1, FRAME_SAMPLES), dtype=np.float32)
    frame = _binary_frame(
        silence,
        start_time_ns=time.time_ns(),
        sequence=sequence,
        start_sample_index=sequence * FRAME_SAMPLES,
        queue_overflows=queue_overflows,
    )
    return client.post(
        "/api/v1/ingest/binary",
        content=_binary_ingest_payload([frame]),
        headers={"content-type": "application/octet-stream"},
    )


@contextmanager
def _write_lock_held(client: TestClient):
    holding, release = client.portal.call(asyncio.Event), client.portal.call(asyncio.Event)

    async def hold() -> None:
        async with app.state.storage.begin_batch():
            holding.set()
            await release.wait()

    holder = client.portal.start_task_soon(hold)
    client.portal.call(holding.wait)
    try:
        yield
    finally:
        client.portal.call(release.set)
        holder.result(timeout=5.0)


def _json_frame(sequence: int) -> dict:
    return {
        "start_time_ns": time.time_ns(),
        "sample_rate_hz": 16_000,
        "channels": 1,
        "encoding": "pcm16le",
        "samples_b64": encode_pcm16le_b64(np.zeros((1, FRAME_SAMPLES), dtype=np.float32)),
        "sequence": sequence,
    }


@pytest.mark.parametrize("route", ["frame", "store-forward"])
def test_json_audio_is_answered_while_the_write_lock_is_held(monkeypatch, tmp_path: Path, route: str) -> None:
    _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    node = {
        "id": "json-node",
        "node_type": "point",
        "position_m": [0.0, 0.0, 0.0],
        "sensor_offsets_m": [[0.0, 0.0, 0.0]],
        "capabilities": ["audio"],
    }

    def post(sequence: int):
        # The environment entry gives the frame something to save.
        item = {"frame": _json_frame(sequence), "environment": {"temperature_c": 20.0}}
        body = {"node": node, **item} if route == "frame" else {"node": node, "buffered_frames": [item]}
        return client.post(f"/api/v1/ingest/{route}", json=body)

    with TestClient(app) as client:
        assert post(0).status_code == 200
        with _write_lock_held(client):
            started_s = time.monotonic()
            response = post(1)
            assert response.status_code == 200, response.text
            assert time.monotonic() - started_s < ANSWER_BUDGET_SECONDS


def test_batch_with_new_overflows_is_answered_while_the_write_lock_is_held(monkeypatch, tmp_path: Path) -> None:
    db_path = _configure_env(monkeypatch, tmp_path, snippet_retention_seconds=0)
    live_events: list[dict] = []

    with TestClient(app) as client:
        assert _post_batch(client, sequence=0, queue_overflows=0).status_code == 200
        app.state.live_hub.subscribe("bit-test", live_events.append)
        with _write_lock_held(client):
            for sequence in (1, 2, 3):
                started_s = time.monotonic()
                response = _post_batch(client, sequence=sequence, queue_overflows=sequence)
                assert response.status_code == 200, response.text
                assert response.json()["accepted_frames"] == 1
                assert time.monotonic() - started_s < ANSWER_BUDGET_SECONDS
            # Live state and the live event do not wait for the row.
            assert NODE_ID in client.get("/api/v1/bit/failures").json()
            assert [event["type"] for event in live_events if event["type"] == "bit_report"] == ["bit_report"] * 3

    # Shutdown saved what was still waiting: each report its own row, in order.
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute("SELECT results_json FROM bit_reports ORDER BY rowid").fetchall()
    assert [f"({total} total since boot)" in row[0] for total, row in enumerate(rows, start=1)] == [True] * 3


class _RecordingStorage:
    def __init__(self) -> None:
        self.saved: list[str] = []
        self.failing_ids: set[str] = set()

    async def insert_bit_report(self, **report) -> None:
        if report["report_id"] in self.failing_ids:
            raise RuntimeError("disk full")
        self.saved.append(report["report_id"])


def _row(report_id: str, node_id: str = NODE_ID) -> dict:
    return {"report_id": report_id, "node_id": node_id}


async def test_full_report_queue_drops_the_oldest_and_says_so(caplog) -> None:
    storage = _RecordingStorage()
    writer = IngestMetadataWriter(storage, pending_bit_report_limit=3)
    with caplog.at_level(logging.WARNING):
        for index in range(5):
            writer.queue_bit_report(_row(str(index)))
        assert await writer.drain(5.0)
    assert storage.saved == ["2", "3", "4"]
    assert writer.snapshot()["dropped_bit_reports"] == 2
    messages = [record.getMessage() for record in caplog.records]
    # Once when dropping starts, once with the total: not a line per report.
    assert len(messages) == 2 and "2" in messages[1]


async def test_failed_report_is_logged_and_later_reports_are_still_saved(caplog) -> None:
    storage = _RecordingStorage()
    storage.failing_ids = {"a"}
    writer = IngestMetadataWriter(storage, pending_bit_report_limit=8)
    with caplog.at_level(logging.WARNING):
        writer.queue_bit_report(_row("a"))
        writer.queue_bit_report(_row("b"))
        assert await writer.drain(5.0)
    assert storage.saved == ["b"]
    assert "disk full" in caplog.text and NODE_ID in caplog.text
    assert writer.snapshot()["failed_writes"] == 1


async def test_reports_of_a_deleted_node_are_discarded() -> None:
    storage = _RecordingStorage()
    writer = IngestMetadataWriter(storage, pending_bit_report_limit=8)
    writer.queue_bit_report(_row("gone"))
    writer.queue_bit_report(_row("kept", node_id="other-node"))
    writer.discard_node(NODE_ID)
    assert await writer.drain(5.0)
    assert storage.saved == ["kept"]
