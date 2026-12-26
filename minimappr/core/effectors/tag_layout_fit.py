"""Calibrates a camera from tape distances, heights and compass bearings.

Positions in site axes are hard to measure in a room. A tape and a compass are
not: distance from lens to tag, height of each, distances between tags, and a
bearing good to a few degrees. The camera's own angles are far better than the
compass, so tag positions and mount are solved together: the camera and the tape
settle where the tags are relative to each other, and the compass only says
which way north is, averaged over all tags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from minimappr.core.effectors.ptz_mount_calibration import (
    CalibrationError,
    MountFit,
    MountFitConfig,
    MountModel,
    MountSighting,
    aim_error_deg,
    worst_aim_sigma_deg,
)
from minimappr.models import Vec3


@dataclass(frozen=True, slots=True)
class TapedTag:
    tag_id: int
    # Straight from the lens to the tag's center, not along the floor.
    distance_m: float
    # Above (positive) or below the lens.
    height_above_camera_m: float
    # Clockwise from north, seen from the camera.
    bearing_deg: float


@dataclass(frozen=True, slots=True)
class TagToTagDistance:
    first_tag_id: int
    second_tag_id: int
    distance_m: float


@dataclass(frozen=True, slots=True)
class TagLayoutConfig:
    distance_sigma_m: float = 0.03
    height_sigma_m: float = 0.01
    # Center to center is the harder one to hold a tape to.
    tag_to_tag_sigma_m: float = 0.04
    compass_sigma_deg: float = 5.0
    # A measurement this many sigmas off is named as doubtful.
    doubtful_sigmas: float = 2.5
    # Tag positions are fitted too and bend to swapped tags or a wrong sign, so the camera's
    # own error stays small. In a simulated room such mistakes gave 7 to 36; good
    # measurements stayed below 3, there and in a real room.
    largest_misfit_sigmas: float = 6.0


@dataclass(frozen=True, slots=True)
class TagLayoutFit:
    mount: MountFit
    # Relative to the camera: east, north, up.
    tag_offsets_m: dict[int, Vec3]
    # Compass error shared by all tags cannot be seen by any measurement here.
    heading_sigma_deg: float
    # Measurement name to (what the solution implies, minus what was measured) in sigmas.
    misfit_sigmas: dict[str, float]
    doubtful: list[str]
    # The tag whose measurements disagree most, if that is too much to use the fit.
    contradicted_tag_id: int | None = None


def fit_tag_layout(
    tags: list[TapedTag],
    tag_to_tag: list[TagToTagDistance],
    camera_angles_deg: dict[int, tuple[float, float]],
    *,
    upside_down: bool,
    config: TagLayoutConfig | None = None,
    mount_config: MountFitConfig | None = None,
) -> TagLayoutFit:
    """``camera_angles_deg``: motor pan and elevation looking straight at each tag.

    Tags the camera did not see still help through their tape distances.
    """
    config, mount_config = config or TagLayoutConfig(), mount_config or MountFitConfig()
    _check(tags, tag_to_tag, camera_angles_deg)
    seen = [tag for tag in tags if tag.tag_id in camera_angles_deg]
    level = _solve(tags, tag_to_tag, camera_angles_deg, upside_down, False, config, mount_config)
    reason: str | None = "too_few_points"
    solution = level
    if len(seen) >= mount_config.fewest_points_for_lean:
        leaning = _solve(tags, tag_to_tag, camera_angles_deg, upside_down, True, config, mount_config)
        # North is as uncertain with lean as without, so it must not decide this.
        lean_cost_deg = math.sqrt(max(0.0, leaning.worst_aim_sigma_deg**2 - level.heading_sigma_deg**2))
        reason = "points_too_close_together"
        if lean_cost_deg <= mount_config.worst_aim_sigma_for_lean_deg:
            solution, reason = leaning, None
    return _report(solution, seen, camera_angles_deg, reason, config)


@dataclass(frozen=True, slots=True)
class _Solution:
    mount: MountModel
    offsets: dict[int, Vec3]
    misfits: dict[str, float]
    heading_sigma_deg: float
    worst_aim_sigma_deg: float


def _check(tags: list[TapedTag], tag_to_tag: list[TagToTagDistance], angles: dict[int, tuple[float, float]]) -> None:
    ids = {tag.tag_id for tag in tags}
    if not ids & set(angles):
        raise CalibrationError("no_sightings")
    for tag in tags:
        if abs(tag.height_above_camera_m) >= tag.distance_m:
            raise CalibrationError(f"height_exceeds_distance:{tag.tag_id}")
    for pair in tag_to_tag:
        if not {pair.first_tag_id, pair.second_tag_id} <= ids or pair.first_tag_id == pair.second_tag_id:
            raise CalibrationError("tag_pair_unknown")


def _solve(
    tags: list[TapedTag],
    tag_to_tag: list[TagToTagDistance],
    angles: dict[int, tuple[float, float]],
    upside_down: bool,
    with_lean: bool,
    config: TagLayoutConfig,
    mount_config: MountFitConfig,
) -> _Solution:
    mount_size = 4 if with_lean else 2

    def _mount(parameters: np.ndarray) -> MountModel:
        return MountModel(*(math.degrees(value) for value in parameters[:mount_size]), upside_down=upside_down)

    def _offsets(parameters: np.ndarray) -> dict[int, np.ndarray]:
        return {tag.tag_id: offset for tag, offset in zip(tags, parameters[mount_size:].reshape(-1, 3))}

    def _misfits(parameters: np.ndarray) -> dict[str, float]:
        mount, offsets = _mount(parameters), _offsets(parameters)
        misfits: dict[str, float] = {}
        for tag in tags:
            east, north, up = offsets[tag.tag_id]
            name = f"tag {tag.tag_id}"
            misfits[f"{name} distance"] = (
                float(np.linalg.norm(offsets[tag.tag_id])) - tag.distance_m
            ) / config.distance_sigma_m
            misfits[f"{name} height"] = (up - tag.height_above_camera_m) / config.height_sigma_m
            bearing_error = math.degrees(math.atan2(east, north)) - tag.bearing_deg
            misfits[f"{name} bearing"] = ((bearing_error + 180.0) % 360.0 - 180.0) / config.compass_sigma_deg
            if tag.tag_id in angles:
                pan_deg, elevation_deg = mount.pan_and_elevation(
                    offsets[tag.tag_id] / np.linalg.norm(offsets[tag.tag_id])
                )
                seen_pan, seen_elevation = angles[tag.tag_id]
                pan_error = (pan_deg - seen_pan + 180.0) % 360.0 - 180.0
                # A pan error matters less the higher the camera looks.
                misfits[f"{name} camera pan"] = (
                    pan_error * math.cos(math.radians(seen_elevation)) / mount_config.angle_sigma_deg
                )
                misfits[f"{name} camera tilt"] = (elevation_deg - seen_elevation) / mount_config.angle_sigma_deg
        for pair in tag_to_tag:
            apart = float(np.linalg.norm(offsets[pair.first_tag_id] - offsets[pair.second_tag_id]))
            misfits[f"tag {pair.first_tag_id} to tag {pair.second_tag_id}"] = (
                apart - pair.distance_m
            ) / config.tag_to_tag_sigma_m
        return misfits

    start_offsets = [_offset(tag) for tag in tags]
    start = np.concatenate([[_start_heading(tags, angles, upside_down)], np.zeros(mount_size - 1), *start_offsets])
    try:
        solved = least_squares(lambda parameters: np.array(list(_misfits(parameters).values())), start)
        covariance = np.linalg.inv(solved.jac.T @ solved.jac)
    except (np.linalg.LinAlgError, ValueError):
        raise CalibrationError("measurements_unsolvable") from None
    spare_measurements = len(solved.fun) - len(start)
    if spare_measurements > 0:
        covariance = covariance * max(1.0, 2.0 * solved.cost / spare_measurements)
    mount_covariance = covariance[:mount_size, :mount_size]
    mount = _mount(solved.x)
    return _Solution(
        mount=MountModel(
            mount.heading_deg % 360.0,
            mount.tilt_offset_deg,
            mount.lean_about_east_deg,
            mount.lean_about_north_deg,
            upside_down,
        ),
        offsets={tag_id: tuple(float(value) for value in offset) for tag_id, offset in _offsets(solved.x).items()},
        misfits=_misfits(solved.x),
        heading_sigma_deg=math.degrees(math.sqrt(mount_covariance[0, 0])),
        worst_aim_sigma_deg=worst_aim_sigma_deg(_mount, solved.x[:mount_size], mount_covariance, mount_config),
    )


def _offset(tag: TapedTag) -> np.ndarray:
    level_m = math.sqrt(tag.distance_m**2 - tag.height_above_camera_m**2)
    bearing = math.radians(tag.bearing_deg)
    return np.array([level_m * math.sin(bearing), level_m * math.cos(bearing), tag.height_above_camera_m])


def _start_heading(tags: list[TapedTag], angles: dict[int, tuple[float, float]], upside_down: bool) -> float:
    turns = [
        math.radians(tag.bearing_deg + (angles[tag.tag_id][0] if upside_down else -angles[tag.tag_id][0]))
        for tag in tags
        if tag.tag_id in angles
    ]
    # Averaged on the circle, so 359 and 1 give 0.
    return math.atan2(sum(map(math.sin, turns)), sum(map(math.cos, turns)))


def _report(
    solution: _Solution,
    seen: list[TapedTag],
    angles: dict[int, tuple[float, float]],
    level_mount_reason: str | None,
    config: TagLayoutConfig,
) -> TagLayoutFit:
    camera = (0.0, 0.0, 0.0)
    errors = {
        str(tag.tag_id): aim_error_deg(
            solution.mount, MountSighting("", *angles[tag.tag_id], solution.offsets[tag.tag_id]), camera
        )
        for tag in seen
    }
    return TagLayoutFit(
        mount=MountFit(
            mount=solution.mount,
            method="full" if level_mount_reason is None else "level_mount",
            level_mount_reason=level_mount_reason,
            aim_uncertainty_deg=solution.worst_aim_sigma_deg,
            rms_error_deg=math.sqrt(sum(error**2 for error in errors.values()) / len(errors)),
            error_deg_by_label=errors,
            error_deg_without_itself={},
        ),
        tag_offsets_m=solution.offsets,
        heading_sigma_deg=solution.heading_sigma_deg,
        misfit_sigmas=solution.misfits,
        contradicted_tag_id=_contradicted_tag(solution.misfits, seen, config),
        doubtful=sorted(name for name, sigmas in solution.misfits.items() if abs(sigmas) > config.doubtful_sigmas),
    )


def _contradicted_tag(misfits: dict[str, float], seen: list[TapedTag], config: TagLayoutConfig) -> int | None:
    if max(map(abs, misfits.values())) <= config.largest_misfit_sigmas:
        return None
    return max(
        (tag.tag_id for tag in seen),
        key=lambda tag_id: sum(sigmas**2 for name, sigmas in misfits.items() if name.startswith(f"tag {tag_id} ")),
    )
