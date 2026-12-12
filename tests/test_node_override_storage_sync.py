"""Split-process node override pickup: API PATCH -> shared SQLite -> running ingest registry."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from minimappr import main
from minimappr.core.node_override_application import merged_orientation_override
from minimappr.core.node_override_storage_sync import NodeOverrideStorageSync
from minimappr.core.node_registry import NodeRegistry
from minimappr.main import app
from minimappr.storage.db import Storage
from minimappr.storage.node_registry_sync_queries import NodeRegistrySyncRow
from tests.node_registry_sync_fixtures import RecordingNodeLifecycle
from tests.tetra_geometry_fixtures import (
    TETRA_SENSOR_OFFSETS_M,
    expected_sensor_positions,
    positions_match,
    tetra_node_spec,
)

NODE_ID = "tetra-under-test"
NODE_POSITION_M = (5.0, -2.0, 1.0)
FAST_POLL_INTERVAL_SECONDS = 0.05
# Generous bound for a loaded CI box; the measured pickup is about one poll interval.
PROPAGATION_DEADLINE_SECONDS = 2.0
PATCHED_GEOMETRY = expected_sensor_positions(NODE_ID, NODE_POSITION_M, 104.0, TETRA_SENSOR_OFFSETS_M)
PATCH_BODY = {
    "overrides": {
        "orientation": {"yaw_deg": 104.0, "pitch_deg": 0.0, "roll_deg": 0.0},
        "sensor_offsets_m": [list(offset) for offset in TETRA_SENSOR_OFFSETS_M],
    }
}


class _RecordingOverrideSource:
    def __init__(self, rows: dict) -> None:
        self.rows = rows
        self.reads = 0
        self.fail_next = False

    async def list_node_registry_sync_rows(self) -> dict[str, NodeRegistrySyncRow]:
        self.reads += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("database is locked")
        return {node_id: NodeRegistrySyncRow(overrides=overrides) for node_id, overrides in self.rows.items()}


@pytest.mark.asyncio
async def test_sync_once_applies_only_changed_rows() -> None:
    registry = NodeRegistry()
    await registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), last_seen_ns=1)
    source = _RecordingOverrideSource({NODE_ID: PATCH_BODY["overrides"]})
    sync = NodeOverrideStorageSync(
        storage=source, registry=registry, node_lifecycle=RecordingNodeLifecycle(registry), poll_interval_seconds=1.0
    )

    assert await sync.sync_once() == [NODE_ID]
    assert await sync.sync_once() == []
    assert positions_match(await registry.sensor_positions(), PATCHED_GEOMETRY)


@pytest.mark.asyncio
async def test_sync_loop_survives_a_failed_read() -> None:
    registry = NodeRegistry()
    await registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), last_seen_ns=1)
    source = _RecordingOverrideSource({NODE_ID: PATCH_BODY["overrides"]})
    source.fail_next = True
    sync = NodeOverrideStorageSync(
        storage=source, registry=registry, node_lifecycle=RecordingNodeLifecycle(registry), poll_interval_seconds=0.01
    )

    task = asyncio.create_task(sync.run_forever())
    try:
        deadline = time.monotonic() + PROPAGATION_DEADLINE_SECONDS
        while not positions_match(await registry.sensor_positions(), PATCHED_GEOMETRY):
            assert time.monotonic() < deadline, "sync loop died after a failed read"
            await asyncio.sleep(0.01)
    finally:
        task.cancel()
    assert source.reads >= 2


def test_non_positive_poll_interval_is_rejected() -> None:
    with pytest.raises(ValueError):
        NodeOverrideStorageSync(
            storage=_RecordingOverrideSource({}),
            registry=NodeRegistry(),
            node_lifecycle=RecordingNodeLifecycle(NodeRegistry()),
            poll_interval_seconds=0.0,
        )


class _IngestProcessStandIn:
    """A registry + override sync on its own event loop and SQLite connection, like the ingest process."""

    def __init__(self, db_path: Path) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()
        self.registry = NodeRegistry()
        self._storage = Storage(db_path)
        self._task: asyncio.Future | None = None

    def call(self, coroutine, timeout_seconds: float = 10.0):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout_seconds)

    async def _start(self) -> None:
        await self._storage.initialize()
        await self.registry.load_overrides(await self._storage.list_node_overrides())
        await self.registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), last_seen_ns=1)
        sync = NodeOverrideStorageSync(
            storage=self._storage,
            registry=self.registry,
            node_lifecycle=RecordingNodeLifecycle(self.registry),
            poll_interval_seconds=FAST_POLL_INTERVAL_SECONDS,
        )
        self._task = asyncio.ensure_future(sync.run_forever())

    async def _stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self._storage.close()

    def start(self) -> None:
        self.call(self._start())

    def stop(self) -> None:
        self.call(self._stop())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5.0)
        self.loop.close()


def _configure_role_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db_path: Path, role: str) -> None:
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", role)
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(db_path))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_FEDERATION_ENABLED", "false")


async def _seed_node_row(db_path: Path) -> None:
    storage = Storage(db_path)
    await storage.initialize()
    try:
        await storage.insert_node_registration(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M))
    finally:
        await storage.close()


def _wait_for_geometry(read_positions, expected: dict) -> float:
    started = time.monotonic()
    while not positions_match(read_positions(), expected):
        assert time.monotonic() - started < PROPAGATION_DEADLINE_SECONDS, "override never reached the ingest registry"
        time.sleep(0.005)
    return time.monotonic() - started


def test_api_patch_reaches_a_running_ingest_registry_without_restart(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "split.db"
    _configure_role_env(monkeypatch, tmp_path, db_path, "api")
    asyncio.run(_seed_node_row(db_path))
    ingest = _IngestProcessStandIn(db_path)
    ingest.start()
    try:
        with TestClient(app) as client:
            response = client.patch(f"/api/v1/nodes/{NODE_ID}", json=PATCH_BODY)
            assert response.status_code == 200, response.text
            propagation_seconds = _wait_for_geometry(
                lambda: ingest.call(ingest.registry.sensor_positions()), PATCHED_GEOMETRY
            )
        assert propagation_seconds < PROPAGATION_DEADLINE_SECONDS
    finally:
        ingest.stop()


def test_a_yaw_only_patch_keeps_the_stored_pitch_and_roll(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "yaw-only.db"
    _configure_role_env(monkeypatch, tmp_path, db_path, "api")
    asyncio.run(_seed_node_row(db_path))
    with TestClient(app) as client:
        full = {"overrides": {"orientation": {"yaw_deg": 98.5, "pitch_deg": 3.0, "roll_deg": -2.0}}}
        assert client.patch(f"/api/v1/nodes/{NODE_ID}", json=full).status_code == 200

        response = client.patch(f"/api/v1/nodes/{NODE_ID}", json={"overrides": {"orientation": {"yaw_deg": 104.0}}})

        assert response.status_code == 200, response.text
        assert response.json()["orientation"] == {"yaw_deg": 104.0, "pitch_deg": 3.0, "roll_deg": -2.0}


def test_a_first_yaw_only_override_keeps_the_reported_pitch_and_roll() -> None:
    merged = merged_orientation_override(None, {"yaw_deg": 0.0, "pitch_deg": 1.5, "roll_deg": 0.5}, {"yaw_deg": 104.0})

    assert merged == {"yaw_deg": 104.0, "pitch_deg": 1.5, "roll_deg": 0.5}


async def _task_names() -> set[str]:
    return {task.get_name() for task in asyncio.all_tasks()}


@pytest.mark.parametrize(("process_role", "expect_sync"), [("ingest", True), ("combined", False)])
def test_only_the_split_ingest_role_runs_the_override_sync(
    monkeypatch, tmp_path: Path, process_role: str, expect_sync: bool
) -> None:
    db_path = tmp_path / f"{process_role}.db"
    _configure_role_env(monkeypatch, tmp_path, db_path, process_role)
    monkeypatch.setenv("MINIMAPPR_NODE_OVERRIDE_SYNC_INTERVAL_SECONDS", str(FAST_POLL_INTERVAL_SECONDS))
    monkeypatch.setattr(main, "_build_runtime_classifier", lambda settings: SimpleNamespace(close=lambda: None))
    asyncio.run(_seed_node_row(db_path))
    with TestClient(app) as client:
        assert ("node-override-sync" in client.portal.call(_task_names)) is expect_sync
        if not expect_sync:
            return
        # A write from another process's connection reaches this process's live registry.
        registry: NodeRegistry = app.state.registry
        client.portal.call(registry.upsert, tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), 1)

        async def api_process_write() -> None:
            storage = Storage(db_path)
            await storage.initialize()
            try:
                await storage.set_node_overrides(NODE_ID, PATCH_BODY["overrides"])
            finally:
                await storage.close()

        threading_result: list[BaseException] = []
        writer = threading.Thread(target=lambda: _run_capturing(api_process_write, threading_result))
        writer.start()
        writer.join(timeout=10.0)
        assert not threading_result, threading_result
        _wait_for_geometry(lambda: client.portal.call(registry.sensor_positions), PATCHED_GEOMETRY)


def _run_capturing(coroutine_function, errors: list[BaseException]) -> None:
    try:
        asyncio.run(coroutine_function())
    except BaseException as exc:  # noqa: BLE001 - surfaced by the test's assertion
        errors.append(exc)
