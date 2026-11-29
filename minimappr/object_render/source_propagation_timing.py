"""Retarded-time geometry of a moving source heard at fixed receivers (nodes, listener).

A source at site position ``p(t_e)`` emits at time ``t_e``; a receiver at ``R``
hears that sample at ``t = t_e + |p(t_e) - R| / c``. The trajectory is the
source position at *emission* time (the simulator's convention,
``minimappr-sim/src/render/propagation.rs``), so arrival -> emission is a
fixed-point solve that contracts by ``v / c`` per iteration.

Times are float seconds relative to an integer ``reference_time_ns`` chosen by
the caller: absolute packet times (~1.8e18 ns) do not fit a float64 at
sample precision, offsets of a few hours do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.listener_frame_trajectories import TimedSitePosition
from minimappr.spatial_audio.geometry import SPEED_OF_SOUND_MPS

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SourcePropagationConfig:
    speed_of_sound_mps: float = SPEED_OF_SOUND_MPS
    # Fixed point stops once no emission time moved by more than this; 1e-10 s
    # is ~5e-6 of a 48 kHz sample.
    emission_time_tolerance_seconds: float = 1e-10
    # A source below 0.1 c converges to 1e-10 s in ~8 iterations from a
    # 0.2 s first guess; failing to converge means a bad trajectory (supersonic
    # jumps), which raises rather than returning a wrong delay.
    emission_time_max_iterations: int = 32

    def __post_init__(self) -> None:
        if self.speed_of_sound_mps <= 0.0:
            raise ValueError("speed_of_sound_mps must be > 0")
        if self.emission_time_tolerance_seconds <= 0.0:
            raise ValueError("emission_time_tolerance_seconds must be > 0")
        if self.emission_time_max_iterations < 1:
            raise ValueError("emission_time_max_iterations must be >= 1")


class EmissionTimeSolveError(RuntimeError):
    """The retarded-time fixed point did not converge (trajectory moves near/above c)."""


def seconds_relative_to(time_ns: int, reference_time_ns: int) -> float:
    return (int(time_ns) - int(reference_time_ns)) / NANOSECONDS_PER_SECOND


@dataclass(frozen=True, slots=True)
class SourcePositionTrack:
    """Piecewise-linear source position over emission time (held constant past either end)."""

    reference_time_ns: int
    emission_times_seconds: NDArray[np.float64]  # strictly increasing
    positions_site_m: NDArray[np.float64]  # (n, 3)

    @classmethod
    def from_timed_site_positions(
        cls, positions: Sequence[TimedSitePosition], *, reference_time_ns: int
    ) -> "SourcePositionTrack":
        if not positions:
            raise ValueError("a source position track needs at least one position")
        ordered = sorted(positions, key=lambda position: position.time_ns)
        times = np.array([seconds_relative_to(p.time_ns, reference_time_ns) for p in ordered], dtype=np.float64)
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("source positions must have distinct times")
        coordinates = np.array([p.position_site_m for p in ordered], dtype=np.float64).reshape(-1, 3)
        return cls(int(reference_time_ns), times, coordinates)

    def positions_at(self, emission_times_seconds: NDArray[np.float64]) -> NDArray[np.float64]:
        times = np.asarray(emission_times_seconds, dtype=np.float64)
        if self.emission_times_seconds.size == 1:
            return np.broadcast_to(self.positions_site_m[0], times.shape + (3,)).copy()
        return np.stack(
            [np.interp(times, self.emission_times_seconds, self.positions_site_m[:, axis]) for axis in range(3)],
            axis=-1,
        )

    def distances_to(self, emission_times_seconds: NDArray[np.float64], receiver_site_m: Sequence[float]) -> NDArray[np.float64]:
        offsets = self.positions_at(emission_times_seconds) - np.asarray(receiver_site_m, dtype=np.float64)
        return np.linalg.norm(offsets, axis=-1)


@dataclass(frozen=True, slots=True)
class SourcePropagationModel:
    track: SourcePositionTrack
    config: SourcePropagationConfig = SourcePropagationConfig()

    @property
    def reference_time_ns(self) -> int:
        return self.track.reference_time_ns

    def arrival_times(
        self, emission_times_seconds: NDArray[np.float64], receiver_site_m: Sequence[float]
    ) -> NDArray[np.float64]:
        emission = np.asarray(emission_times_seconds, dtype=np.float64)
        return emission + self.track.distances_to(emission, receiver_site_m) / self.config.speed_of_sound_mps

    def emission_times(
        self, arrival_times_seconds: NDArray[np.float64], receiver_site_m: Sequence[float]
    ) -> NDArray[np.float64]:
        """Solve ``t = t_e + |p(t_e) - R| / c`` for ``t_e`` at every arrival time."""
        arrival = np.asarray(arrival_times_seconds, dtype=np.float64)
        speed = self.config.speed_of_sound_mps
        emission = arrival - self.track.distances_to(arrival, receiver_site_m) / speed
        for _ in range(self.config.emission_time_max_iterations):
            updated = arrival - self.track.distances_to(emission, receiver_site_m) / speed
            largest_step = float(np.max(np.abs(updated - emission))) if updated.size else 0.0
            emission = updated
            if largest_step < self.config.emission_time_tolerance_seconds:
                return emission
        raise EmissionTimeSolveError(
            f"emission time did not converge within {self.config.emission_time_max_iterations} iterations "
            f"(last step {largest_step:.3e} s); the trajectory moves near or above the speed of sound"
        )

    def receiver_times_for_listener_times(
        self,
        listener_times_seconds: NDArray[np.float64],
        *,
        listener_site_m: Sequence[float],
        receiver_site_m: Sequence[float],
    ) -> NDArray[np.float64]:
        """When the receiver captured what the listener hears at each listener time."""
        emission = self.emission_times(listener_times_seconds, listener_site_m)
        return self.arrival_times(emission, receiver_site_m)
