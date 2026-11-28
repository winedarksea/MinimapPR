"""Per-track association-gate widening for fast targets (use-case plan 3D).

The nearest-neighbour gate (``core/track_associators.py``) is sized for slow
sources: 8 m Euclidean, up to 32 m through the covariance path. A target
whose velocity estimate is off by a few m/s, or a manoeuvring drone, lands
outside it between 0.8 s solves and births a duplicate track. Two widenings,
both added to the Euclidean radius and to the covariance path's physical
radius bounds:

- speed-aware (``tracking_speed_aware_association_gate_enabled``): a track
  with an observed velocity widens by ``scale * |v| * dt``;
- birth pairing (``tracking_two_point_velocity_initialization_enabled``): a
  single-fix track has no observed velocity, so it widens by
  ``max_birth_speed_mps * dt`` for fixes within ``max_pairing_seconds``
  (``core/track_velocity_initialisation.py``).

``dt`` is capped at ``kalman_max_coast_process_seconds``, the filter's own
coast cap: past it the prediction stops growing uncertainty (and decays the
velocity), so an unbounded widening would let a long-coasting track claim
fixes from far away.

Stationary-hold (perched) tracks never widen: they carry no velocity and a
wide birth gate would let one bird's track take a neighbour's call.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from minimappr.core.track_velocity_initialisation import TwoPointVelocityInitialisationConfig
from minimappr.models import TrackState, TrackStatus

_NANOSECONDS_PER_SECOND = 1_000_000_000
# Same default as TrackManager's KalmanTrackFilter construction.
_DEFAULT_MAX_COAST_PROCESS_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class FastTargetAssociationGatePolicy:
    speed_aware_enabled: bool = False
    speed_aware_scale: float = 1.0
    max_widening_interval_seconds: float = _DEFAULT_MAX_COAST_PROCESS_SECONDS
    two_point: TwoPointVelocityInitialisationConfig = field(default_factory=TwoPointVelocityInitialisationConfig)

    @classmethod
    def from_tracking_config(cls, tracking_config: object) -> "FastTargetAssociationGatePolicy":
        return cls(
            speed_aware_enabled=bool(getattr(tracking_config, "tracking_speed_aware_association_gate_enabled", False)),
            speed_aware_scale=float(getattr(tracking_config, "tracking_speed_aware_association_gate_scale", 1.0)),
            max_widening_interval_seconds=float(
                getattr(tracking_config, "kalman_max_coast_process_seconds", _DEFAULT_MAX_COAST_PROCESS_SECONDS)
            ),
            two_point=TwoPointVelocityInitialisationConfig.from_tracking_config(tracking_config),
        )

    @property
    def active(self) -> bool:
        return self.speed_aware_enabled or self.two_point.enabled

    def widening_m(self, track: TrackState, timestamp_ns: int, *, holds_station: bool) -> float:
        if holds_station or track.status == TrackStatus.DROPPED.value:
            return 0.0
        dt_seconds = (timestamp_ns - track.last_seen_ns) / _NANOSECONDS_PER_SECOND
        if dt_seconds <= 0.0:
            return 0.0
        if self.max_widening_interval_seconds > 0.0:
            dt_seconds = min(dt_seconds, self.max_widening_interval_seconds)
        if track.update_count <= 1:
            return self.two_point.birth_gate_widening_m(dt_seconds)
        if not self.speed_aware_enabled:
            return 0.0
        speed_mps = math.hypot(*(float(component) for component in track.velocity_mps))
        return self.speed_aware_scale * speed_mps * dt_seconds

    def widening_by_track_id(
        self,
        tracks: Iterable[TrackState],
        timestamp_ns: int,
        *,
        holds_station: Callable[[TrackState], bool],
    ) -> dict[str, float]:
        """Non-zero widenings only; empty when both flags are off."""
        if not self.active:
            return {}
        widenings: dict[str, float] = {}
        for track in tracks:
            widening = self.widening_m(track, timestamp_ns, holds_station=holds_station(track))
            if widening > 0.0:
                widenings[track.id] = widening
        return widenings
