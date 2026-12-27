"""Per-camera runtime state for ``EffectorManager``, and driver selection."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minimappr.core.effectors.april_tag_survey import TagSighting
from minimappr.core.effectors.base import Effector
from minimappr.core.effectors.follow_session import FollowSession
from minimappr.core.effectors.ptz_calibration_record import CALIBRATION_CONFIG_KEY
from minimappr.core.effectors.ptz_movement import MovementState
from minimappr.core.effectors.onvif_ptz import OnvifPtzDriver
from minimappr.core.effectors.reolink_http import ReolinkHttpClient
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from minimappr.core.effectors.shared_live_frame import SharedLiveFrame
from minimappr.models import NodeOrientation, NodeSafetyConfig, PtzStatus, Vec3

logger = logging.getLogger(__name__)

DEFAULT_PTZ_DRIVER = "onvif"
REOLINK_PTZ_DRIVER = "reolink"


@dataclass(slots=True)
class PtzNodeSpec:
    id: str
    position_m: Vec3 | None
    orientation: NodeOrientation
    transport: dict[str, Any]
    metadata: dict[str, Any]
    properties: dict[str, Any]
    safety: NodeSafetyConfig
    capability_config: dict[str, Any] = field(default_factory=dict)

    @property
    def height_above_ground_m(self) -> float | None:
        value = (self.capability_config.get("ptz_camera") or {}).get("height_above_ground_m")
        return float(value) if isinstance(value, (int, float)) else None

    @property
    def secrets(self) -> tuple[str, ...]:
        """Values that must never appear in a log line."""
        return (str(self.transport.get("password") or ""),)


@dataclass(slots=True)
class PtzRuntime:
    spec: PtzNodeSpec
    driver: Effector | None = None
    # Last answer from the camera. Readers use this copy, so a slow or hung
    # camera never delays a node list or a status broadcast.
    camera_status: PtzStatus | None = None
    # Questions for it are numbered, because a slow answer can come after that to a later one.
    last_status_question: int = 0
    last_answered_status_question: int = 0
    armed: bool = False
    movement: MovementState = field(default_factory=MovementState)
    # Set once the node is detached, so a connect still in flight is discarded.
    shut_down: bool = False
    connecting: bool = False
    connect_failure_reason: str | None = None
    next_connect_attempt_monotonic: float = 0.0
    connect_retry_delay_seconds: float = 0.0
    consecutive_status_failures: int = 0
    last_slew_ns: int | None = None
    active_track_id: str | None = None
    home_return_task: asyncio.Task[None] | None = None
    # The running one, or the last one, to say why it ended. ``movement.follow`` decides who may aim.
    latest_follow: FollowSession | None = None
    live_frame: SharedLiveFrame | None = None
    # Recorded for the next calibration, by tag number. A restart forgets them.
    tag_sightings: dict[int, TagSighting] = field(default_factory=dict)
    tag_sightings_count_epoch: object | None = None
    background_tasks: set[asyncio.Task[None]] = field(default_factory=set)

    @property
    def slewing(self) -> bool:
        return self.movement.is_moving

    def seconds_until_next_slew(self, default_interval_seconds: float) -> float:
        """What is left of the rate limit; 0 or less when a slew may start."""
        if self.last_slew_ns is None:
            return 0.0
        own_interval_seconds = self.spec.safety.min_action_interval_seconds
        interval_seconds = own_interval_seconds if own_interval_seconds is not None else default_interval_seconds
        return interval_seconds - (time.time_ns() - self.last_slew_ns) / 1_000_000_000

    def apply_settings_to(self, driver: Effector) -> None:
        """Give a driver the saved position, orientation and calibration."""
        if hasattr(driver, "update_pose"):
            driver.update_pose(self.spec.position_m, self.spec.orientation)
        if hasattr(driver, "apply_calibration"):
            driver.apply_calibration(self.spec.position_m, self.spec.capability_config.get(CALIBRATION_CONFIG_KEY))

    def cancel_home_return(self) -> None:
        task, self.home_return_task = self.home_return_task, None
        if task is not None:
            task.cancel()

    def current_status(self) -> PtzStatus:
        follow = self.latest_follow.status() if self.latest_follow is not None else None
        if self.driver is None or self.camera_status is None:
            return PtzStatus(
                node_id=self.spec.id,
                state="offline",
                armed=self.armed,
                failure_reason=self.connect_failure_reason,
                follow=follow,
            )
        return self.camera_status.model_copy(
            update={
                "armed": self.armed,
                "follow": follow,
                "state": "slewing" if self.slewing else self.camera_status.state,
                "active_track_id": self.camera_status.active_track_id or self.active_track_id,
            }
        )


def ptz_spec_from_node_row(row: dict[str, Any]) -> PtzNodeSpec:
    return PtzNodeSpec(
        id=row["id"],
        position_m=tuple(row["position_m"]) if row.get("position_m") else None,
        orientation=NodeOrientation.model_validate(row.get("orientation") or {}),
        transport=dict(row.get("transport") or {}),
        metadata=dict(row.get("metadata") or {}),
        properties=dict(row.get("properties") or {}),
        safety=NodeSafetyConfig.model_validate(row.get("safety") or {}),
        capability_config=dict(row.get("capability_config") or {}),
    )


def build_ptz_driver(spec: PtzNodeSpec, *, snapshot_dir: Path) -> Effector | None:
    transport = spec.transport or {}
    host = transport.get("host")
    if not host:
        logger.warning("ptz node %s has no transport.host; driver not created", spec.id)
        return None
    port = int(transport.get("port", 80))
    username = str(transport.get("username", ""))
    password = str(transport.get("password", ""))
    driver_name = str(transport.get("driver") or DEFAULT_PTZ_DRIVER)
    if driver_name == REOLINK_PTZ_DRIVER:
        return ReolinkPtzDriver(
            effector_id=spec.id,
            client=ReolinkHttpClient(host=host, port=port, username=username, password=password),
        )
    if driver_name != DEFAULT_PTZ_DRIVER:
        logger.warning("ptz node %s names an unknown transport.driver; driver not created", spec.id)
        return None
    return OnvifPtzDriver(
        effector_id=spec.id,
        host=host,
        port=port,
        username=username,
        password=password,
        camera_pos=spec.position_m or (0.0, 0.0, 0.0),
        camera_orientation=spec.orientation,
        snapshot_dir=snapshot_dir,
        rtsp_url=transport.get("rtsp_url"),
    )
