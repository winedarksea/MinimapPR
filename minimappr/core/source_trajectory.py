"""Source trajectory contract (C2): records, recorder/query protocols, no-op recorder, factory.

Positions are site ENU metres (the tracker frame); times are packet-derived
event times in ns. ``PositionObservationPipeline`` calls
``record_applied_solve`` once per solve whose position reached a track; the
call is synchronous and must only buffer (never await, never touch the DB) so
the drain can never stall on storage.

The live recorder is ``TrackTrajectoryRecorder`` (``core/track_trajectory_recorder.py``,
built by :func:`build_source_trajectory_recorder`); the read side is
``core/source_trajectory_query.py``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence

from minimappr.core.source_trajectory_config import source_trajectory_config_from_settings

if TYPE_CHECKING:
    from minimappr.core.position_observation import PositionObservation

logger = logging.getLogger(__name__)

NOOP_RECORDER_KIND = "noop"
NOOP_REASON_DISABLED = "disabled"
# trajectory_recording_enabled is on but the host has no storage to write to.
NOOP_REASON_NO_STORAGE = "no_storage"


@dataclass(frozen=True, slots=True)
class SourceTrajectoryPoint:
    """One applied tracker solve (row of ``source_trajectory_points``)."""

    track_id: str
    time_ns: int
    x_m: float
    y_m: float
    z_m: float
    # Covariance summary: sqrt of the largest horizontal (x/y) eigenvalue and of
    # the z variance; None when the solve carried no covariance.
    horizontal_major_std_m: float | None
    vertical_std_m: float | None
    covariance_m2: tuple[tuple[float, float, float], ...] | None
    reporting_node_id: str | None
    contributing_node_ids: tuple[str, ...]
    solve_id: str | None
    solve_origin: str | None
    capability_tier: str | None
    # The solve's ``range_projection_mode``: an unobservable mode means the
    # position sits at a far-field / prior range, not a solved one (M8 query).
    range_projection_mode: str | None = None


@dataclass(frozen=True, slots=True)
class TrackActivityInterval:
    """When a track was audibly active (row of ``track_activity_intervals``).

    ``interval_id`` is the upsert key: the recorder extends an open interval by
    re-writing it with a later ``end_ns``.
    """

    interval_id: str
    track_id: str
    start_ns: int
    end_ns: int
    label: str | None
    label_category: str | None
    node_id: str | None = None


def _covariance_summary(
    covariance_m2: list[list[float]] | None,
) -> tuple[float | None, float | None, tuple[tuple[float, float, float], ...] | None]:
    if covariance_m2 is None or len(covariance_m2) < 3:
        return None, None, None
    rows = tuple((float(row[0]), float(row[1]), float(row[2])) for row in covariance_m2[:3])
    xx, xy, yy, zz = rows[0][0], rows[0][1], rows[1][1], rows[2][2]
    half_trace = 0.5 * (xx + yy)
    spread = math.sqrt(max(0.0, (0.5 * (xx - yy)) ** 2 + xy * xy))
    horizontal_major_variance = max(0.0, half_trace + spread)
    return math.sqrt(horizontal_major_variance), math.sqrt(max(0.0, zz)), rows


def source_trajectory_point_from_observation(
    observation: "PositionObservation", track_id: str
) -> SourceTrajectoryPoint:
    horizontal_major_std_m, vertical_std_m, covariance = _covariance_summary(observation.position_covariance_m2)
    x_m, y_m, z_m = observation.position_m
    return SourceTrajectoryPoint(
        track_id=track_id,
        time_ns=int(observation.event_time_ns),
        x_m=float(x_m),
        y_m=float(y_m),
        z_m=float(z_m),
        horizontal_major_std_m=horizontal_major_std_m,
        vertical_std_m=vertical_std_m,
        covariance_m2=covariance,
        reporting_node_id=observation.reporting_node_id or None,
        contributing_node_ids=(),
        solve_id=observation.solve_id,
        solve_origin=observation.solve_origin,
        capability_tier=observation.capability_tier,
        range_projection_mode=observation.range_projection_mode,
    )


class SourceTrajectoryRecorder(Protocol):
    recorder_kind: str

    def record_applied_solve(self, *, observation: "PositionObservation", track_id: str) -> None:
        """Buffer one applied solve. Synchronous, O(1), never blocks."""

    def record_track_activity(
        self, *, track_id: str, time_ns: int, label: str | None, label_category: str | None, node_id: str | None
    ) -> None:
        """Buffer one activity observation (classified detection on a track)."""

    async def flush(self) -> None:
        """Write everything buffered so far (shutdown / tests)."""

    def close(self) -> None:
        """Stop background work; buffered points not yet flushed are dropped (counted)."""

    def stats(self) -> dict[str, object]: ...


class SourceTrajectoryQuery(Protocol):
    """Read side used by recording render (R13) and speech attribution (S5)."""

    async def trajectory_points(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None
    ) -> list[SourceTrajectoryPoint]: ...

    async def activity_intervals(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None
    ) -> list[TrackActivityInterval]: ...


class NoOpSourceTrajectoryRecorder:
    """Records nothing; ``reason`` says why (reported in ``stats``)."""

    recorder_kind = NOOP_RECORDER_KIND

    def __init__(self, *, reason: str) -> None:
        self.reason = reason
        self._ignored_solve_count = 0
        self._ignored_activity_count = 0

    def record_applied_solve(self, *, observation: "PositionObservation", track_id: str) -> None:
        self._ignored_solve_count += 1

    def record_track_activity(
        self, *, track_id: str, time_ns: int, label: str | None, label_category: str | None, node_id: str | None
    ) -> None:
        self._ignored_activity_count += 1

    async def flush(self) -> None:
        return None

    def close(self) -> None:
        return None

    def stats(self) -> dict[str, object]:
        return {
            "recorder_kind": self.recorder_kind,
            "reason": self.reason,
            "ignored_solve_count": self._ignored_solve_count,
            "ignored_activity_count": self._ignored_activity_count,
        }


def build_source_trajectory_recorder(settings, storage) -> SourceTrajectoryRecorder:
    """Recorder the position-observation pipeline writes to (built once per fusion node)."""
    config = source_trajectory_config_from_settings(settings)
    if not config.recording_enabled:
        return NoOpSourceTrajectoryRecorder(reason=NOOP_REASON_DISABLED)
    if storage is None:
        logger.warning("trajectory_recording_enabled is on but this host has no storage; recording nothing")
        return NoOpSourceTrajectoryRecorder(reason=NOOP_REASON_NO_STORAGE)
    # Local import: the recorder module imports this contract module.
    from minimappr.core.track_trajectory_recorder import TrackTrajectoryRecorder

    # One applied solve stands for one localization window of audio.
    return TrackTrajectoryRecorder(
        config=config, storage=storage, observation_span_seconds=float(settings.localization_window_seconds)
    )
