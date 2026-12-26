"""Finds printed AprilTags (36h11) in the camera's stills and centers each one.

Stills stay in memory. OpenCV is imported on first use; it is in the
``effector`` extra.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Protocol

from minimappr.core.effectors.ptz_mount_calibration import CalibrationError
from minimappr.core.effectors.reolink_http import ReolinkPosition


@dataclass(frozen=True, slots=True)
class TagSurveyConfig:
    # Of the longer picture side, for the whole outline. The detector's default (0.03)
    # misses a 16 cm tag beyond about 17 m in a 4K still.
    smallest_outline_fraction: float = 0.01
    # A tag this near the middle (fraction of the width or height) needs no centering:
    # a 5% error in the assumed view angle is then under 0.2 degrees.
    centered_fraction: float = 0.05
    # Stills lag the camera's movement.
    still_delay_seconds: float = 0.8
    still_attempts: int = 3
    at_rest_counts: int = 1
    # The first turn from the picture's edge lands off center when the assumed view
    # angle is wrong; each further one starts nearer the middle, where that matters less.
    centering_attempts: int = 4


@dataclass(frozen=True, slots=True)
class SeenTag:
    tag_id: int
    # Fractions of the picture from its top left corner.
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class TagSighting:
    """Where the camera pointed, and where in its picture the tag was."""

    tag: SeenTag
    position: ReolinkPosition


@dataclass(frozen=True, slots=True)
class TagSurveyResult:
    sightings: list[TagSighting]
    # Seen, but out of the camera's reach or lost after centering.
    missed_tag_ids: list[int]


class SurveyCamera(Protocol):
    async def position(self) -> ReolinkPosition: ...

    async def full_still(self) -> bytes: ...

    def counts_facing(self, position: ReolinkPosition, x_fraction: float, y_fraction: float) -> tuple[int, int]: ...

    async def turn_to_counts(self, pan_counts: int, tilt_counts: int) -> None: ...

    def can_reach(self, tilt_counts: int) -> bool: ...


def find_april_tags(jpeg: bytes, config: TagSurveyConfig | None = None) -> list[SeenTag]:
    try:
        import cv2
        import numpy as np
    except ImportError:
        raise CalibrationError("opencv_not_installed") from None
    config = config or TagSurveyConfig()
    picture = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise CalibrationError("bad_picture")
    parameters = cv2.aruco.DetectorParameters()
    parameters.minMarkerPerimeterRate = config.smallest_outline_fraction
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    outlines, tag_ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(picture)
    height, width = picture.shape
    tags = []
    for outline, tag_id in zip(outlines, [] if tag_ids is None else tag_ids.ravel()):
        x, y = _crossing_of_diagonals(outline[0])
        tags.append(SeenTag(int(tag_id), x / width, y / height))
    seen_ids = [tag.tag_id for tag in tags]
    # The same tag twice is a reflection or a second printout: neither can be trusted.
    return sorted((tag for tag in tags if seen_ids.count(tag.tag_id) == 1), key=lambda tag: tag.x)


def _crossing_of_diagonals(corners) -> tuple[float, float]:
    """The tag's true center even when seen at a slant, unlike the corners' average."""
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = ((float(x), float(y)) for x, y in corners)
    first, second = (cx - ax, cy - ay), (dx - bx, dy - by)
    denominator = first[0] * second[1] - first[1] * second[0]
    if math.isclose(denominator, 0.0):
        return (ax + bx + cx + dx) / 4.0, (ay + by + cy + dy) / 4.0
    along = ((bx - ax) * second[1] - (by - ay) * second[0]) / denominator
    return ax + along * first[0], ay + along * first[1]


async def survey_tags_in_view(camera: SurveyCamera, config: TagSurveyConfig | None = None) -> TagSurveyResult:
    """Center every tag now in the picture, one after another, and record each.

    Runs inside a movement, so Stop cancels it and ``turn_to_counts`` stops the camera.
    """
    config = config or TagSurveyConfig()
    start, seen = await _tags_at_rest(camera, config)
    if not seen:
        raise CalibrationError("no_tags_seen")
    sightings, missed, out_of_reach = [], [], []
    for tag in seen:
        pan_counts, tilt_counts = camera.counts_facing(start, tag.x, tag.y)
        if not camera.can_reach(tilt_counts):
            out_of_reach.append(tag.tag_id)
            continue
        sighting: TagSighting | None = TagSighting(tag, start)
        if len(seen) > 1 or not _is_centered(tag, config):
            sighting = await _center(camera, TagSighting(tag, start), config)
        if sighting is None:
            missed.append(tag.tag_id)
        else:
            sightings.append(sighting)
    if not sightings:
        raise CalibrationError("tags_lost_after_centering" if missed else "tags_out_of_reach")
    return TagSurveyResult(sightings, missed + out_of_reach)


async def _center(camera: SurveyCamera, sighting: TagSighting, config: TagSurveyConfig) -> TagSighting | None:
    for _ in range(config.centering_attempts):
        pan_counts, tilt_counts = camera.counts_facing(sighting.position, sighting.tag.x, sighting.tag.y)
        if not camera.can_reach(tilt_counts):
            return None
        await camera.turn_to_counts(pan_counts, tilt_counts)
        seen_again = await _look_for(camera, sighting.tag.tag_id, config)
        if seen_again is None:
            return None
        sighting = seen_again
        found = sighting.tag
        if _is_centered(found, config):
            return sighting
    return None


async def _look_for(camera: SurveyCamera, tag_id: int, config: TagSurveyConfig) -> TagSighting | None:
    """More than one still: right after a move the picture can still be late or out of focus."""
    for _ in range(config.still_attempts):
        position, seen = await _tags_at_rest(camera, config)
        found = next((tag for tag in seen if tag.tag_id == tag_id), None)
        if found is not None:
            return TagSighting(found, position)
    return None


async def _tags_at_rest(camera: SurveyCamera, config: TagSurveyConfig) -> tuple[ReolinkPosition, list[SeenTag]]:
    """Tags in a still, and the position it was taken at: read before and after, and equal."""
    for _ in range(config.still_attempts):
        await asyncio.sleep(config.still_delay_seconds)
        before = await camera.position()
        jpeg = await camera.full_still()
        after = await camera.position()
        if (
            abs(after.pan_counts - before.pan_counts) <= config.at_rest_counts
            and abs(after.tilt_counts - before.tilt_counts) <= config.at_rest_counts
        ):
            return after, await asyncio.to_thread(find_april_tags, jpeg, config)
    raise CalibrationError("camera_not_at_rest")


def _is_centered(tag: SeenTag, config: TagSurveyConfig) -> bool:
    return abs(tag.x - 0.5) <= config.centered_fraction and abs(tag.y - 0.5) <= config.centered_fraction
