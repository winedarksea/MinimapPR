"""A room with AprilTags, drawn as a PTZ camera with a known mount would see it."""

from __future__ import annotations

import math

import cv2
import numpy as np

from minimappr.core.effectors.ptz_mount_calibration import MountModel, direction_to, unit_direction

_WIDTH, _HEIGHT = 1920, 1080
_TAG_PIXELS = 400
DEGREES_PER_COUNT = 0.225


class TagScene:
    def __init__(
        self, mount: MountModel, camera_m, tags_m: dict[int, tuple], *, tag_size_m: float = 0.16, view_deg: float = 73.1
    ) -> None:
        self.half_width = math.tan(math.radians(view_deg / 2.0))
        self.mount, self.camera_m, self.tags_m, self.tag_size_m = mount, np.array(camera_m, float), tags_m, tag_size_m

    def looks_along(self, pan_counts: int, tilt_counts: int) -> np.ndarray:
        return self.mount.site_direction(pan_counts * DEGREES_PER_COUNT, _elevation_deg(tilt_counts))

    def aim_error_deg(self, pan_counts: int, tilt_counts: int, point_m) -> float:
        wanted, _ = direction_to(tuple(self.camera_m), point_m)
        return math.degrees(math.acos(min(1.0, float(self.looks_along(pan_counts, tilt_counts) @ wanted))))

    def counts_near(self, point_m) -> tuple[int, int]:
        """Where a person would leave the camera: the point is in view but off center."""
        direction, _ = direction_to(tuple(self.camera_m), point_m)
        pan, elevation = self.mount.pan_and_elevation(direction)
        return round((pan + 14.0) / DEGREES_PER_COUNT) % 1600, round(460 - (90.0 - elevation + 6.0) / DEGREES_PER_COUNT)

    def jpeg(self, pan_counts: int, tilt_counts: int) -> bytes:
        forward = self.looks_along(pan_counts, tilt_counts)
        right = self.mount.rotation() @ unit_direction(pan_counts * DEGREES_PER_COUNT + 90.0, 0.0)
        up = np.cross(right, forward)
        picture = np.full((_HEIGHT, _WIDTH), 170, np.uint8)
        for tag_id, center in self.tags_m.items():
            sight = np.array(center, float) - self.camera_m
            if sight @ forward <= 0.1:
                continue
            tag_right = np.cross(sight, [0.0, 0.0, 1.0])
            tag_right /= np.linalg.norm(tag_right)
            # The printed sheet: the tag and one white cell around it.
            half = self.tag_size_m / 2.0 * 10.0 / 8.0
            corners = [
                sight + half * (across * tag_right + np.array([0.0, 0.0, upward]))
                for across, upward in ((-1, 1), (1, 1), (1, -1), (-1, -1))
            ]
            if any(corner @ forward <= 0.05 for corner in corners):
                continue
            pixels = np.float32([self._pixel(corner, forward, right, up) for corner in corners])
            sheet = _sheet(tag_id)
            edge = sheet.shape[0]
            warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [edge, 0], [edge, edge], [0, edge]]), pixels)
            shape = (_WIDTH, _HEIGHT)
            drawn = cv2.warpPerspective(sheet, warp, shape, flags=cv2.INTER_AREA)
            covered = cv2.warpPerspective(np.full_like(sheet, 255), warp, shape)
            picture = np.where(covered > 127, drawn, picture)
        return cv2.imencode(".jpg", picture)[1].tobytes()

    def _pixel(self, offset, forward, right, up) -> tuple[float, float]:
        depth = offset @ forward
        return (
            _WIDTH / 2 * (1 + offset @ right / depth / self.half_width),
            _HEIGHT / 2 - _WIDTH / 2 * (offset @ up / depth / self.half_width),
        )


def _elevation_deg(tilt_counts: int) -> float:
    return 90.0 - (460 - tilt_counts) * DEGREES_PER_COUNT


def _sheet(tag_id: int) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(dictionary, tag_id, _TAG_PIXELS)
    return cv2.copyMakeBorder(tag, *[_TAG_PIXELS // 8] * 4, cv2.BORDER_CONSTANT, value=255)
