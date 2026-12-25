"""Shared by the effector tests: a mock camera, a manager on a real database, detections and tracks."""

from __future__ import annotations

import time
from pathlib import Path

from minimappr.core.effectors.base import EffectorCapabilities, EffectorCommand, ExecutionResult
from minimappr.core.effectors.registry import EffectorManager, EffectorManagerConfig
from minimappr.models import DetectionEvent, NodeCapability, NodeSpec, NodeType, TimeQuality, TrackState
from minimappr.storage.db import Storage


class MockCameraDriver:
    def __init__(self) -> None:
        self.executed: list[EffectorCommand] = []
        self.armed = False
        self.snapshots: list[Path] = []
        self.state = "idle"

    async def connect(self) -> None:
        return None

    async def get_capabilities(self) -> EffectorCapabilities:
        return EffectorCapabilities(movement_strategies=["AbsoluteMove"], selected_movement_strategy="AbsoluteMove")

    async def arm(self, *, zone_id: str | None = None) -> bool:
        self.armed = True
        return True

    async def disarm(self) -> bool:
        self.armed = False
        return True

    async def execute(self, command: EffectorCommand) -> ExecutionResult:
        self.executed.append(command)
        return ExecutionResult(status="COMPLETED")

    async def get_status(self) -> dict:
        return {"state": self.state, "armed": self.armed, "pan_deg": 1.0, "tilt_deg": 2.0}

    async def snapshot(self, *, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"jpeg-bytes")
        self.snapshots.append(dest_path)
        return dest_path


def ptz_node_spec(node_id: str, *, host: str | None = "192.168.1.50") -> NodeSpec:
    transport = {"host": host} if host is not None else {}
    return NodeSpec(
        id=node_id,
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        capabilities=[NodeCapability.PTZ_CAMERA],
        transport=transport,
    )


async def register_ptz_node(
    manager: EffectorManager,
    storage: Storage,
    node_id: str,
    *,
    host: str | None = "192.168.1.50",
) -> None:
    await storage.insert_node_registration(ptz_node_spec(node_id, host=host), last_seen_ns=time.time_ns())
    row = await storage.get_node_by_id(node_id)
    assert row is not None
    await manager.register_node(row)


async def effector_manager(
    tmp_path: Path,
    *,
    min_slew_interval_seconds: float = 3.0,
    status_poll_interval_seconds: float = 3600.0,
    slew_dwell_seconds: float = 10.0,
) -> tuple[EffectorManager, Storage, list[dict]]:
    storage = Storage(tmp_path / "effectors.db")
    await storage.initialize()
    events: list[dict] = []

    async def _live_callback(payload: dict) -> None:
        events.append(payload)

    config = EffectorManagerConfig(
        snapshot_dir=tmp_path / "snapshots",
        min_slew_interval_seconds=min_slew_interval_seconds,
        status_poll_interval_seconds=status_poll_interval_seconds,
        slew_dwell_seconds=slew_dwell_seconds,
    )
    manager = EffectorManager(storage=storage, live_callback=_live_callback, config=config)
    return manager, storage, events


def heard_detection(**fields) -> DetectionEvent:
    """A localized detection heard just now."""
    heard_ns = time.time_ns()
    return DetectionEvent(
        **{
            "id": "det-1",
            "timestamp_ns": heard_ns,
            "time_quality": TimeQuality.GPS_LOCKED,
            "source_node_id": "mic-1",
            "position_m": (1.0, 2.0, 0.0),
            "confidence": 0.9,
            "gdop": 1.0,
            "label": "human",
            "label_category": "human",
            "label_confidence": 0.9,
            "reference_sensor": "mic-1:ch0",
            **fields,
        }
    )


def heard_track(**fields) -> TrackState:
    heard_ns = time.time_ns()
    return TrackState(
        **{"id": "trk-1", "first_seen_ns": heard_ns, "last_seen_ns": heard_ns, "position_m": (3.0, 4.0, 0.0), **fields}
    )


async def insert_alert(storage: Storage, alert_id: str) -> str:
    return await storage.insert_alert(
        alert_id=alert_id, timestamp_ns=time.time_ns(), rule_id="look", detection_id=None, track_id=None,
        destination="effector", priority="normal", status="sent", payload={"action_type": "cue"},
    )


async def stored_alert(storage: Storage, alert_id: str) -> dict:
    return next(alert for alert in await storage.list_alerts(limit=100) if alert["id"] == alert_id)
