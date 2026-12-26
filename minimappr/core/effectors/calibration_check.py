"""Checks a saved calibration against the tags it was made with."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from minimappr.core.effectors.april_tag_survey import SeenTag, TagSurveyConfig, tags_at_rest
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.closed_loop_slew import PAN_AXIS
from minimappr.core.effectors.ptz_calibration_record import PtzCalibration
from minimappr.core.effectors.ptz_mount_calibration import unit_direction
from minimappr.core.effectors.reolink_http import ReolinkPosition
from minimappr.models import Vec3

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CalibrationCheckConfig:
    # Above the fit's own error and the lens model's error at the picture's edge.
    largest_shift_deg: float = 4.0


def calibration_tag_offsets(calibration: PtzCalibration) -> dict[int, Vec3]:
    """Tags the calibration was made with, relative to the camera."""
    origin = (0.0, 0.0, 0.0) if calibration.report.get("relative_to_camera") else calibration.camera_position_m
    return {
        int(tag["tag_id"]): tuple(value - start for value, start in zip(tag["position_m"], origin))
        for tag in calibration.report.get("tags", [])
    }


async def check_against_tags(
    driver, calibration: PtzCalibration, *, config: CalibrationCheckConfig | None = None, survey: TagSurveyConfig | None = None
) -> ExecutionResult:
    """Compare a tag's direction with the calibration's. Turns to a tag only if none is in view."""
    config, survey = config or CalibrationCheckConfig(), survey or TagSurveyConfig()
    offsets = calibration_tag_offsets(calibration)
    if not offsets:
        return ExecutionResult(status="REJECTED", failure_class="calibration_has_no_tags")
    position, seen = await tags_at_rest(driver, survey)
    if not any(tag.tag_id in offsets for tag in seen):
        facing = [driver.counts_at(*_expected_angles(calibration, offset)) for offset in offsets.values()]
        reachable = [counts for counts in facing if driver.can_reach(counts[1])]
        if not reachable:
            return ExecutionResult(status="REJECTED", failure_class="tags_out_of_reach")
        await driver.turn_to_counts(
            *min(reachable, key=lambda counts: abs(PAN_AXIS.error(position.pan_counts, counts[0])))
        )
        position, seen = await tags_at_rest(driver, survey)
    shifts = {
        tag.tag_id: _shift_deg(driver, calibration, position, tag, offsets[tag.tag_id])
        for tag in seen
        if tag.tag_id in offsets
    }
    if not shifts:
        # Also what a shifted count looks like, but a tag taken down looks the same.
        return ExecutionResult(status="FAILED", failure_class="no_known_tag_in_view")
    # The best one: a single tag may have been moved, a shifted count moves them all.
    smallest = min(shifts.values())
    detail = ",".join(f"{tag_id}:{shift:.1f}" for tag_id, shift in sorted(shifts.items()))
    if smallest > config.largest_shift_deg:
        logger.warning("camera calibration check failed, tags off by degrees: %s", detail)
        driver.motor_count_refuted()
        return ExecutionResult(status="FAILED", failure_class="calibration_shifted", detail=detail)
    driver.motor_count_confirmed()
    return ExecutionResult(status="COMPLETED", detail=f"tags_off_by:{detail}")


def _expected_angles(calibration: PtzCalibration, offset: Vec3) -> tuple[float, float]:
    length = math.hypot(*offset)
    return calibration.mount.pan_and_elevation(np.array(offset) / length)


def _shift_deg(
    driver, calibration: PtzCalibration, position: ReolinkPosition, tag: SeenTag, offset: Vec3
) -> float:
    expected = unit_direction(*_expected_angles(calibration, offset))
    found = unit_direction(*driver.survey_angles(position, tag.x, tag.y))
    return math.degrees(math.acos(max(-1.0, min(1.0, float(expected @ found)))))
