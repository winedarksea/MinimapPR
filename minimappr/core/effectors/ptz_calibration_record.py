"""The saved calibration of one camera, and whether it still applies."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from minimappr.core.effectors.ptz_mount_calibration import MountModel
from minimappr.models import Vec3

logger = logging.getLogger(__name__)

# Own key in a node's ``capability_config``.
CALIBRATION_CONFIG_KEY = "ptz_calibration"
_SAME_POSITION_M = 0.01
_SAME_ZOOM_COUNTS = 5


@dataclass(frozen=True, slots=True)
class CameraPictureSettings:
    """The RLC-823S1 needs both on to show an upright picture when it stands on its base."""

    flipped: bool
    mirrored: bool

    @property
    def camera_is_upside_down(self) -> bool:
        """Assumes flip was set to make the picture upright; off suits a hanging camera."""
        return not self.flipped

    def picture_point_as_mounted(self, x: float, y: float) -> tuple[float, float]:
        """The point in a picture whose right is the camera's pan right and whose up is its base's up."""
        return (x if self.mirrored else 1.0 - x, y if self.flipped else 1.0 - y)


@dataclass(frozen=True, slots=True)
class PtzCalibration:
    mount: MountModel
    camera_position_m: Vec3
    zoom_counts: int
    picture: CameraPictureSettings
    created_ns: int
    # What the fit said about itself, shown to the user as is.
    report: dict[str, Any] = field(default_factory=dict)
    # The motor count was seen to shift. Kept here because a reconnect or a restart does
    # not undo that; only a passed check or a new calibration does.
    motor_count_shifted: bool = False

    def to_config(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_config(cls, value: Any) -> "PtzCalibration | None":
        if not value:
            return None
        try:
            position = tuple(float(axis) for axis in value["camera_position_m"])
            mount = MountModel(**value["mount"])
            angles = (mount.heading_deg, mount.tilt_offset_deg, mount.lean_about_east_deg, mount.lean_about_north_deg)
            if len(position) != 3 or not all(math.isfinite(number) for number in (*position, *angles)):
                raise ValueError("not a position and four angles")
            return cls(
                mount=mount,
                camera_position_m=position,
                zoom_counts=int(value["zoom_counts"]),
                picture=CameraPictureSettings(**value["picture"]),
                created_ns=int(value["created_ns"]),
                report=dict(value.get("report") or {}),
                motor_count_shifted=bool(value.get("motor_count_shifted")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("saved camera calibration is unusable and is ignored: %s", exc)
            return None

    def outdated_by(self, *, position_m: Vec3 | None, picture: CameraPictureSettings | None) -> list[str]:
        """Changes that make every aim wrong; aiming is refused while there are any."""
        reasons = []
        if position_m is None or math.dist(position_m, self.camera_position_m) > _SAME_POSITION_M:
            reasons.append("camera_position")
        if picture is not None and picture.flipped != self.picture.flipped:
            reasons.append("flip")
        if picture is not None and picture.mirrored != self.picture.mirrored:
            reasons.append("mirror")
        return reasons

    def zoom_differs(self, zoom_counts: int) -> bool:
        """The picture center wanders a little with zoom: worth saying, not worth refusing."""
        return abs(zoom_counts - self.zoom_counts) > _SAME_ZOOM_COUNTS
