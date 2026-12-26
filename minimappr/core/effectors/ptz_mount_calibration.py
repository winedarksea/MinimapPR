"""How a PTZ camera is mounted, fitted from sightings of points with known positions.

Frames. Site: east, north, up in meters. Mount: right, forward, up as the camera
sits on its base; pan turns clockwise from forward seen from above the base, and
elevation rises from the base plane. A camera hung upside down has the mount
frame rolled half a turn about its forward axis. Headings are clockwise from
north, unlike the audio nodes' yaw, which is counter-clockwise from east.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from minimappr.core.effectors.base import EffectorDriverError
from minimappr.models import Vec3

FitMethod = Literal["pointed_at", "level_mount", "full"]


class CalibrationError(EffectorDriverError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


@dataclass(frozen=True, slots=True)
class MountFitConfig:
    # One motor count is 0.225 degrees; the rest is lens and motor slack.
    angle_sigma_deg: float = 0.25
    tape_measure_sigma_m: float = 0.03
    # Closer than this a tape error turns into many degrees.
    closest_point_m: float = 0.5
    fewest_points_for_lean: int = 3
    # Lean is kept only if the points are spread enough to aim anywhere this well.
    worst_aim_sigma_for_lean_deg: float = 1.0
    # A worse fit than this means a wrong measurement or swapped tags, not noise.
    largest_rms_error_deg: float = 3.0
    # One or two tags fit any position perfectly, by tilting the mount. A mount taken as
    # level cannot be off by this much, so a height or distance must be wrong.
    largest_level_tilt_deg: float = 10.0
    checked_elevations_deg: tuple[float, ...] = (0.0, 30.0)
    checked_pan_step_deg: int = 15
    jacobian_step: float = 1e-4


@dataclass(frozen=True, slots=True)
class MountModel:
    heading_deg: float
    tilt_offset_deg: float = 0.0
    # Rotation of the base about the site's east and north axes.
    lean_about_east_deg: float = 0.0
    lean_about_north_deg: float = 0.0
    upside_down: bool = False

    def rotation(self) -> np.ndarray:
        """Mount frame to site frame."""
        heading = math.radians(self.heading_deg)
        turn = np.array(
            [
                [math.cos(heading), math.sin(heading), 0.0],
                [-math.sin(heading), math.cos(heading), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        if self.upside_down:
            turn = turn @ np.diag([-1.0, 1.0, -1.0])
        return _lean_rotation(math.radians(self.lean_about_east_deg), math.radians(self.lean_about_north_deg)) @ turn

    def site_direction(self, pan_deg: float, elevation_deg: float) -> np.ndarray:
        """Unit vector the camera looks along at a motor pan and elevation."""
        return self.rotation() @ unit_direction(pan_deg, elevation_deg + self.tilt_offset_deg)

    def pan_and_elevation(self, site_direction: np.ndarray) -> tuple[float, float]:
        """Motor pan (0 to 360) and elevation that look along a site direction."""
        right, forward, up = self.rotation().T @ site_direction
        pan_deg = math.degrees(math.atan2(right, forward)) % 360.0
        return pan_deg, math.degrees(math.atan2(up, math.hypot(right, forward))) - self.tilt_offset_deg


@dataclass(frozen=True, slots=True)
class MountSighting:
    """The camera's motor angles when it looks straight at a point."""

    label: str
    pan_deg: float
    elevation_deg: float
    point_m: Vec3


@dataclass(frozen=True, slots=True)
class MountFit:
    mount: MountModel
    method: FitMethod
    # Why lean was not fitted: ``too_few_points`` or ``points_too_close_together``.
    level_mount_reason: str | None
    # Expected aim error (1 sigma) in the worst direction, if the measurements are good.
    aim_uncertainty_deg: float
    rms_error_deg: float
    error_deg_by_label: dict[str, float]
    # How far each point is from where the other points alone would put it.
    # Only with enough points to spare; a mismeasured point stands out here.
    error_deg_without_itself: dict[str, float]

    def refusal(self, config: MountFitConfig) -> str | None:
        """Why this must not be saved: measurements that cannot be right."""
        if self.rms_error_deg > config.largest_rms_error_deg:
            # Without itself, a wrong point stands out; with it, it drags the others along.
            errors = self.error_deg_without_itself or self.error_deg_by_label
            return "measurements_disagree:" + max(errors, key=errors.get)
        if self.method == "level_mount" and abs(self.mount.tilt_offset_deg) > config.largest_level_tilt_deg:
            return "mount_tilt_implausible"
        return None


def unit_direction(clockwise_deg: float, elevation_deg: float) -> np.ndarray:
    pan, elevation = math.radians(clockwise_deg), math.radians(elevation_deg)
    return np.array(
        [math.sin(pan) * math.cos(elevation), math.cos(pan) * math.cos(elevation), math.sin(elevation)]
    )


def direction_to(camera_m: Vec3, point_m: Vec3, *, closest_m: float = 1e-6) -> tuple[np.ndarray, float]:
    """Unit vector and distance from the camera to a point."""
    offset = np.subtract(point_m, camera_m, dtype=float)
    distance_m = float(np.linalg.norm(offset))
    if not distance_m >= closest_m:
        raise CalibrationError("point_too_close")
    return offset / distance_m, distance_m


def heading_from_pointing(
    pan_deg: float, camera_m: Vec3, point_m: Vec3, *, upside_down: bool, config: MountFitConfig | None = None
) -> MountModel:
    """Heading alone, for a level mount, from one point the camera looks at.

    Uses only the bearing, so the point's height does not matter.
    """
    config = config or MountFitConfig()
    east, north = point_m[0] - camera_m[0], point_m[1] - camera_m[1]
    if not math.hypot(east, north) >= config.closest_point_m:
        raise CalibrationError("point_too_close")
    return MountModel(heading_deg=_level_heading_deg(pan_deg, east, north, upside_down), upside_down=upside_down)


def _level_heading_deg(pan_deg: float, east: float, north: float, upside_down: bool) -> float:
    """Heading of a level mount whose camera looks east/north at this pan. Hung upside down, pan turns the other way."""
    bearing_deg = math.degrees(math.atan2(east, north))
    return (bearing_deg + pan_deg if upside_down else bearing_deg - pan_deg) % 360.0


def fit_mount(
    sightings: list[MountSighting], camera_m: Vec3, *, upside_down: bool, config: MountFitConfig | None = None
) -> MountFit:
    """Fit heading and tilt offset, plus lean when the points can support it."""
    config = config or MountFitConfig()
    if not sightings:
        raise CalibrationError("no_sightings")
    level = _solve(sightings, camera_m, upside_down, with_lean=False, config=config)
    if len(sightings) < config.fewest_points_for_lean:
        return _report(sightings, camera_m, level, "too_few_points", config)
    full = _solve(sightings, camera_m, upside_down, with_lean=True, config=config)
    if not full.aim_uncertainty_deg <= config.worst_aim_sigma_for_lean_deg:
        return _report(sightings, camera_m, level, "points_too_close_together", config)
    return _report(sightings, camera_m, full, None, config)


@dataclass(frozen=True, slots=True)
class _Solution:
    mount: MountModel
    with_lean: bool
    aim_uncertainty_deg: float


def _solve(
    sightings: list[MountSighting], camera_m: Vec3, upside_down: bool, *, with_lean: bool, config: MountFitConfig
) -> _Solution:
    aimed = [direction_to(camera_m, sighting.point_m, closest_m=config.closest_point_m) for sighting in sightings]
    sigmas = [
        math.hypot(math.radians(config.angle_sigma_deg), config.tape_measure_sigma_m / distance_m)
        for _, distance_m in aimed
    ]
    # Any one point gives a start close enough; the first is as good as another.
    start = _level_heading_deg(sightings[0].pan_deg, aimed[0][0][0], aimed[0][0][1], upside_down)

    def _mount(parameters: np.ndarray) -> MountModel:
        heading, tilt, *lean = (math.degrees(value) for value in parameters)
        return MountModel(heading, tilt, *(lean or (0.0, 0.0)), upside_down=upside_down)

    def _weighted_errors(parameters: np.ndarray) -> np.ndarray:
        mount = _mount(parameters)
        return np.concatenate(
            [
                (mount.site_direction(sighting.pan_deg, sighting.elevation_deg) - direction) / sigma
                for sighting, (direction, _), sigma in zip(sightings, aimed, sigmas)
            ]
        )

    initial = np.array([math.radians(start), 0.0] + ([0.0, 0.0] if with_lean else []))
    try:
        solved = least_squares(_weighted_errors, initial)
        covariance = np.linalg.inv(solved.jac.T @ solved.jac)
    except (np.linalg.LinAlgError, ValueError):
        return _Solution(_mount(initial), with_lean, math.inf)
    # Each sighting measures two angles. Scatter beyond the assumed errors widens the result.
    spare_measurements = 2 * len(sightings) - len(initial)
    if spare_measurements > 0:
        covariance = covariance * max(1.0, 2.0 * solved.cost / spare_measurements)
    fitted = _mount(solved.x)
    return _Solution(
        replace(fitted, heading_deg=fitted.heading_deg % 360.0),
        with_lean,
        worst_aim_sigma_deg(_mount, solved.x, covariance, config),
    )


def worst_aim_sigma_deg(mount_from, parameters: np.ndarray, covariance: np.ndarray, config: MountFitConfig) -> float:
    worst = 0.0
    step = config.jacobian_step
    for pan_deg in range(0, 360, config.checked_pan_step_deg):
        for elevation_deg in config.checked_elevations_deg:
            jacobian = np.column_stack(
                [
                    (
                        mount_from(parameters + offset).site_direction(pan_deg, elevation_deg)
                        - mount_from(parameters - offset).site_direction(pan_deg, elevation_deg)
                    )
                    / (2.0 * step)
                    for offset in np.eye(len(parameters)) * step
                ]
            )
            worst = max(worst, float(np.linalg.eigvalsh(jacobian @ covariance @ jacobian.T)[-1]))
    return math.degrees(math.sqrt(worst))


def _report(
    sightings: list[MountSighting],
    camera_m: Vec3,
    solution: _Solution,
    level_mount_reason: str | None,
    config: MountFitConfig,
) -> MountFit:
    errors = {sighting.label: aim_error_deg(solution.mount, sighting, camera_m) for sighting in sightings}
    without_itself: dict[str, float] = {}
    # One point more than the fit needs, so the others alone still pin it down.
    if len(sightings) > (config.fewest_points_for_lean if solution.with_lean else 1):
        for left_out in sightings:
            others = [sighting for sighting in sightings if sighting is not left_out]
            refit = _solve(others, camera_m, solution.mount.upside_down, with_lean=solution.with_lean, config=config)
            without_itself[left_out.label] = aim_error_deg(refit.mount, left_out, camera_m)
    return MountFit(
        mount=solution.mount,
        method="full" if solution.with_lean else "level_mount",
        level_mount_reason=level_mount_reason,
        aim_uncertainty_deg=solution.aim_uncertainty_deg,
        rms_error_deg=math.sqrt(sum(error**2 for error in errors.values()) / len(errors)),
        error_deg_by_label=errors,
        error_deg_without_itself=without_itself,
    )


def aim_error_deg(mount: MountModel, sighting: MountSighting, camera_m: Vec3) -> float:
    """Angle between where the mount model says the camera looked and the point."""
    looked = mount.site_direction(sighting.pan_deg, sighting.elevation_deg)
    wanted, _ = direction_to(camera_m, sighting.point_m)
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(looked, wanted))), float(looked @ wanted)))


def _lean_rotation(about_east: float, about_north: float) -> np.ndarray:
    """Rodrigues' formula for a rotation about a horizontal axis."""
    angle = math.hypot(about_east, about_north)
    if angle < 1e-12:
        return np.eye(3)
    east, north = about_east / angle, about_north / angle
    cross = np.array([[0.0, 0.0, north], [0.0, 0.0, -east], [-north, east, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross
