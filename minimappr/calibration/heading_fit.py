"""Fit a node's yaw from per-mic direct-path arrival times of sources at known positions.

Conventions match the server (``core/sensor_world_position.py``): a mic sits at
``node + R(yaw, pitch, roll) @ offset`` with R = Rz(yaw) Ry(pitch) Rx(roll),
yaw counter-clockwise from above. In compass terms the body bearing of a source
is its world compass bearing + yaw, so the fitted yaw is exactly the value for
``overrides.orientation.yaw_deg``.

Each source's taped horizontal position is trusted; its height is not (phones
on tables, speaker heights), so every source gets a free elevation and the
fit is joint over yaw and those elevations. Arrivals use the spherical
wavefront at the taped range: at 1-2 m the plane-wave error on a 5 cm array
(about 1 µs) is larger than a good fit's residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from minimappr.calibration.heading_calibration_config import HeadingFitConfig
from minimappr.spatial_audio.geometry import orientation_rotation_matrix

MICROSECONDS_PER_SECOND = 1e6
FULL_CIRCLE_DEG = 360.0
HALF_CIRCLE_DEG = 180.0
# A source closer than this horizontally has no defined bearing.
MINIMUM_HORIZONTAL_RANGE_M = 1e-3


def wrap_signed_deg(angle_deg: float) -> float:
    """Wrap into [-180, 180)."""
    return (angle_deg + HALF_CIRCLE_DEG) % FULL_CIRCLE_DEG - HALF_CIRCLE_DEG


@dataclass(frozen=True, slots=True)
class CalibrationSource:
    """One source's measured arrivals and its position relative to the node (ENU m)."""

    label: str
    measured_arrival_s: NDArray[np.float64]
    offset_from_node_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.horizontal_range_m < MINIMUM_HORIZONTAL_RANGE_M:
            raise ValueError(f"source {self.label!r} is directly above or below the node; its bearing is undefined")

    @property
    def horizontal_range_m(self) -> float:
        return math.hypot(self.offset_from_node_m[0], self.offset_from_node_m[1])

    @property
    def truth_azimuth_deg(self) -> float:
        return math.degrees(math.atan2(self.offset_from_node_m[0], self.offset_from_node_m[1])) % FULL_CIRCLE_DEG

    @property
    def truth_elevation_deg(self) -> float:
        return math.degrees(math.atan2(self.offset_from_node_m[2], self.horizontal_range_m))


@dataclass(frozen=True, slots=True)
class YawFit:
    yaw_deg: float
    elevations_deg: tuple[float, ...]
    rms_residual_us: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class DirectionFit:
    azimuth_deg: float
    elevation_deg: float
    rms_residual_us: float


class ArrivalModel:
    """Predicted relative arrival times for a node of known offsets, pitch and roll."""

    def __init__(
        self,
        sensor_offsets_body_m: NDArray[np.float64],
        *,
        pitch_deg: float,
        roll_deg: float,
        config: HeadingFitConfig,
    ) -> None:
        offsets = np.asarray(sensor_offsets_body_m, dtype=np.float64)
        if offsets.ndim != 2 or offsets.shape[1] != 3 or offsets.shape[0] < 3:
            raise ValueError("sensor offsets must be (channels >= 3, 3)")
        self._config = config
        # Ry(pitch) Rx(roll) is fixed; only Rz(yaw) varies in the fit.
        tilt = orientation_rotation_matrix(SimpleNamespace(yaw_deg=0.0, pitch_deg=pitch_deg, roll_deg=roll_deg))
        self._tilted_offsets_m = offsets @ tilt.T
        self.channel_count = offsets.shape[0]

    def _mic_positions_m(self, yaw_deg: NDArray[np.float64]) -> NDArray[np.float64]:
        """(yaws, channels, 3) mic positions relative to the node."""
        yaw = np.radians(np.atleast_1d(yaw_deg))
        cos_yaw, sin_yaw = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        east = cos_yaw * self._tilted_offsets_m[None, :, 0] - sin_yaw * self._tilted_offsets_m[None, :, 1]
        north = sin_yaw * self._tilted_offsets_m[None, :, 0] + cos_yaw * self._tilted_offsets_m[None, :, 1]
        up = np.broadcast_to(self._tilted_offsets_m[None, :, 2], east.shape)
        return np.stack([east, north, up], axis=-1)

    @staticmethod
    def _source_positions_m(source: CalibrationSource, azimuth_deg, elevation_deg) -> NDArray[np.float64]:
        """(..., 3) source positions at the taped horizontal range for the given angles."""
        azimuth = np.radians(np.asarray(azimuth_deg, dtype=np.float64))
        elevation = np.radians(np.asarray(elevation_deg, dtype=np.float64))
        horizontal_range_m = source.horizontal_range_m
        return np.stack(
            np.broadcast_arrays(
                horizontal_range_m * np.sin(azimuth),
                horizontal_range_m * np.cos(azimuth),
                horizontal_range_m * np.tan(elevation),
            ),
            axis=-1,
        )

    def residual_s(
        self,
        source: CalibrationSource,
        *,
        yaw_deg,
        azimuth_deg,
        elevation_deg,
    ) -> NDArray[np.float64]:
        """Mean-removed measured minus predicted arrivals, broadcast over (yaw, angle) grids.

        Removing the mean fits the unknown emission time, so no channel is a
        noise-free reference.
        """
        mics = self._mic_positions_m(yaw_deg)  # (Y, C, 3)
        sources = self._source_positions_m(source, azimuth_deg, elevation_deg)  # (..., 3)
        sources = sources.reshape(-1, 3)
        distance_m = np.linalg.norm(sources[None, :, None, :] - mics[:, None, :, :], axis=-1)  # (Y, S, C)
        predicted = distance_m / self._config.speed_of_sound_mps
        predicted -= predicted.mean(axis=-1, keepdims=True)
        measured = np.asarray(source.measured_arrival_s, dtype=np.float64)
        measured = measured - measured.mean()
        return measured[None, None, :] - predicted

    def rms_us(self, residual_s: NDArray[np.float64]) -> NDArray[np.float64]:
        # Channels - 1 degrees of freedom: one is spent on the emission time.
        return np.sqrt(np.sum(residual_s**2, axis=-1) / (self.channel_count - 1)) * MICROSECONDS_PER_SECOND


def _grid(limit_deg: float, step_deg: float) -> NDArray[np.float64]:
    return np.arange(-limit_deg, limit_deg + 0.5 * step_deg, step_deg)


def fit_yaw(sources: list[CalibrationSource], model: ArrivalModel, config: HeadingFitConfig) -> YawFit:
    """Joint yaw over ``sources`` with a free elevation per source (grid, then least squares)."""
    if not sources:
        raise ValueError("fit_yaw needs at least one source")
    yaw_grid = np.arange(0.0, FULL_CIRCLE_DEG, config.yaw_grid_step_deg)
    elevation_grid = _grid(config.elevation_search_limit_deg, config.elevation_grid_step_deg)
    joint_cost = np.zeros(yaw_grid.shape[0])
    best_elevation_index: list[NDArray[np.int64]] = []
    for source in sources:
        cost = np.sum(
            model.residual_s(
                source, yaw_deg=yaw_grid, azimuth_deg=source.truth_azimuth_deg, elevation_deg=elevation_grid
            )
            ** 2,
            axis=-1,
        )  # (yaws, elevations)
        best_elevation_index.append(np.argmin(cost, axis=1))
        joint_cost += cost.min(axis=1)
    yaw_index = int(np.argmin(joint_cost))
    initial = np.array(
        [yaw_grid[yaw_index], *(elevation_grid[indices[yaw_index]] for indices in best_elevation_index)]
    )

    def stacked_residual_us(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.concatenate(
            [
                model.residual_s(
                    source,
                    yaw_deg=parameters[0],
                    azimuth_deg=source.truth_azimuth_deg,
                    elevation_deg=parameters[index + 1],
                ).ravel()
                for index, source in enumerate(sources)
            ]
        ) * MICROSECONDS_PER_SECOND

    limit = config.elevation_search_limit_deg
    lower = np.array([-np.inf, *([-limit] * len(sources))])
    upper = np.array([np.inf, *([limit] * len(sources))])
    solution = least_squares(stacked_residual_us, initial, bounds=(lower, upper)).x
    rms = tuple(
        float(
            model.rms_us(
                model.residual_s(
                    source, yaw_deg=solution[0], azimuth_deg=source.truth_azimuth_deg, elevation_deg=solution[i + 1]
                )
            ).ravel()[0]
        )
        for i, source in enumerate(sources)
    )
    return YawFit(
        yaw_deg=float(solution[0] % FULL_CIRCLE_DEG),
        elevations_deg=tuple(float(value) for value in solution[1:]),
        rms_residual_us=rms,
    )


def fit_direction_at_yaw(
    source: CalibrationSource,
    model: ArrivalModel,
    yaw_deg: float,
    config: HeadingFitConfig,
) -> DirectionFit:
    """The bearing the array reads for ``source`` at ``yaw_deg`` (azimuth and elevation free)."""
    azimuth_grid = np.arange(0.0, FULL_CIRCLE_DEG, config.azimuth_grid_step_deg)
    elevation_grid = _grid(config.elevation_search_limit_deg, config.elevation_grid_step_deg)
    azimuths, elevations = np.meshgrid(azimuth_grid, elevation_grid, indexing="ij")
    cost = np.sum(
        model.residual_s(source, yaw_deg=yaw_deg, azimuth_deg=azimuths, elevation_deg=elevations) ** 2, axis=-1
    ).reshape(azimuths.shape)
    best = np.unravel_index(int(np.argmin(cost)), cost.shape)

    def residual_us(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        return (
            model.residual_s(source, yaw_deg=yaw_deg, azimuth_deg=parameters[0], elevation_deg=parameters[1]).ravel()
            * MICROSECONDS_PER_SECOND
        )

    limit = config.elevation_search_limit_deg
    solution = least_squares(
        residual_us,
        np.array([azimuths[best], elevations[best]]),
        bounds=([-np.inf, -limit], [np.inf, limit]),
    ).x
    rms = float(
        model.rms_us(
            model.residual_s(source, yaw_deg=yaw_deg, azimuth_deg=solution[0], elevation_deg=solution[1])
        ).ravel()[0]
    )
    return DirectionFit(azimuth_deg=float(solution[0] % FULL_CIRCLE_DEG), elevation_deg=float(solution[1]), rms_residual_us=rms)


def fit_elevation_at_yaw(
    source: CalibrationSource,
    model: ArrivalModel,
    yaw_deg: float,
    config: HeadingFitConfig,
) -> tuple[float, float]:
    """(elevation_deg, rms_us) of ``source`` at its taped bearing for a fixed yaw."""
    elevation_grid = _grid(config.elevation_search_limit_deg, config.elevation_grid_step_deg)
    cost = np.sum(
        model.residual_s(source, yaw_deg=yaw_deg, azimuth_deg=source.truth_azimuth_deg, elevation_deg=elevation_grid)
        ** 2,
        axis=-1,
    ).ravel()

    def residual_us(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        return (
            model.residual_s(
                source, yaw_deg=yaw_deg, azimuth_deg=source.truth_azimuth_deg, elevation_deg=parameters[0]
            ).ravel()
            * MICROSECONDS_PER_SECOND
        )

    limit = config.elevation_search_limit_deg
    solution = least_squares(
        residual_us, np.array([elevation_grid[int(np.argmin(cost))]]), bounds=([-limit], [limit])
    ).x
    rms = float(
        model.rms_us(
            model.residual_s(
                source, yaw_deg=yaw_deg, azimuth_deg=source.truth_azimuth_deg, elevation_deg=solution[0]
            )
        ).ravel()[0]
    )
    return float(solution[0]), rms
