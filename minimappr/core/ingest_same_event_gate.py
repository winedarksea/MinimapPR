"""Geometry-aware trigger cooldown for the Python ingest path.

Mirror of the sidecar's per-buffer cooldown (``dsp_localization_trigger.rs``):
a trigger on another node is the same event while it falls within the
cooldown plus the sound's travel time between the two nodes (plus a clock
margin), in either order (``localization_event_timing.same_event_trigger_window_seconds``).
So a far node's onset of one sound never opens a second solve of it, while a
second event on the same node still only waits out the plain cooldown.
Python ingest keeps one site-wide last trigger per detector family (use-case
plan 2C), mirroring the sidecar's family gate keys: an impulse or a sustained
call never consumes, or waits out, the broadband cooldown. Each family uses
its policy's cooldown. A sustained-narrowband trigger carries its call span,
and two triggers are one event while the gap between their spans is inside
the window (point triggers: the old ``|t1 - t2| < window``), except the next
segment of a call that reached ``max_solve_span_seconds`` on the same node
(``dsp_sustained_narrowband_family.rs`` applies the same rule).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from minimappr.core.detector_family_config import DetectorFamily

from minimappr.core.localization_event_timing import (
    EventTimingConfig,
    same_event_trigger_window_seconds,
    worst_two_node_clock_uncertainty_seconds,
)
from minimappr.core.pair_timing_uncertainty import ClockUncertaintyPolicy

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class IngestTrigger:
    event_time_ns: int
    node_id: str
    # None: the node reported no position; the site's largest baseline is assumed.
    node_position_m: tuple[float, float, float] | None
    clock_uncertainty_seconds: float
    detector_family: DetectorFamily = DetectorFamily.BROADBAND
    # Call span of a sustained trigger (None: a point trigger at event_time_ns).
    span_start_ns: int | None = None
    span_end_ns: int | None = None
    # The span closed at the family's max_solve_span_seconds: the call goes on.
    span_reached_max_solve_seconds: bool = False

    @property
    def interval_ns(self) -> tuple[int, int]:
        start = self.event_time_ns if self.span_start_ns is None else self.span_start_ns
        end = self.event_time_ns if self.span_end_ns is None else self.span_end_ns
        return start, end


class SameEventTriggerGate:
    def __init__(
        self,
        *,
        trigger_cooldown_seconds: float,
        event_timing_config: EventTimingConfig,
        sound_speed_mps: float,
        clock_policy: ClockUncertaintyPolicy,
        family_cooldown_seconds: Mapping[DetectorFamily, float] | None = None,
    ) -> None:
        self._trigger_cooldown_seconds = float(trigger_cooldown_seconds)
        # Families absent here use the broadband cooldown.
        self._family_cooldown_seconds = dict(family_cooldown_seconds or {})
        self._event_timing_config = event_timing_config
        self._sound_speed_mps = float(sound_speed_mps)
        self._clock_policy = clock_policy
        self._last_trigger_by_family: dict[DetectorFamily, IngestTrigger] = {}

    @property
    def last_trigger_ns(self) -> int:
        """The broadband trigger's time (the original single cooldown)."""
        last = self._last_trigger_by_family.get(DetectorFamily.BROADBAND)
        return last.event_time_ns if last is not None else 0

    def last_trigger(self, detector_family: DetectorFamily) -> IngestTrigger | None:
        return self._last_trigger_by_family.get(detector_family)

    def cooldown_seconds(self, detector_family: DetectorFamily) -> float:
        return float(self._family_cooldown_seconds.get(detector_family, self._trigger_cooldown_seconds))

    def trigger_for(
        self,
        *,
        event_time_ns: int,
        node_id: str,
        node_position_m,
        time_quality: str | None,
        detector_family: DetectorFamily = DetectorFamily.BROADBAND,
        span_start_ns: int | None = None,
        span_end_ns: int | None = None,
        span_reached_max_solve_seconds: bool = False,
    ) -> IngestTrigger:
        position = None if node_position_m is None else tuple(float(axis) for axis in node_position_m)
        return IngestTrigger(
            event_time_ns=int(event_time_ns),
            node_id=node_id,
            node_position_m=position,
            clock_uncertainty_seconds=self._clock_policy.class_uncertainty_for(time_quality),
            detector_family=detector_family,
            span_start_ns=None if span_start_ns is None else int(span_start_ns),
            span_end_ns=None if span_end_ns is None else int(span_end_ns),
            span_reached_max_solve_seconds=span_reached_max_solve_seconds,
        )

    def is_same_event_as_last(self, trigger: IngestTrigger) -> bool:
        last = self._last_trigger_by_family.get(trigger.detector_family)
        if last is None:
            return False
        if last.span_reached_max_solve_seconds and last.node_id == trigger.node_id:
            # The next segment of a capped call is its next solve.
            return False
        if last.node_id == trigger.node_id:
            node_distance_m, pair_clock_uncertainty_seconds = 0.0, 0.0
        else:
            node_distance_m = self._node_distance_m(last, trigger)
            pair_clock_uncertainty_seconds = worst_two_node_clock_uncertainty_seconds(
                [last.clock_uncertainty_seconds, trigger.clock_uncertainty_seconds]
            )
        window_seconds = same_event_trigger_window_seconds(
            self.cooldown_seconds(trigger.detector_family),
            node_distance_m,
            pair_clock_uncertainty_seconds,
            self._sound_speed_mps,
            self._event_timing_config,
        )
        last_start_ns, last_end_ns = last.interval_ns
        start_ns, end_ns = trigger.interval_ns
        gap_ns = max(0, start_ns - last_end_ns, last_start_ns - end_ns)
        return gap_ns < window_seconds * _NANOSECONDS_PER_SECOND

    def commit(self, trigger: IngestTrigger) -> None:
        self._last_trigger_by_family[trigger.detector_family] = trigger

    def _node_distance_m(self, last: IngestTrigger, trigger: IngestTrigger) -> float:
        if last.node_position_m is None or trigger.node_position_m is None:
            # Unknown placement: the safety-bounded lag (never a new event early).
            return float("inf")
        return float(np.linalg.norm(np.subtract(last.node_position_m, trigger.node_position_m)))


def family_cooldown_seconds_from_settings(settings, global_cooldown_seconds: float) -> dict[DetectorFamily, float]:
    """Each family's effective cooldown (its policy's, else the global one)."""
    from minimappr.core.detector_family_settings import detector_family_policy_set_from_settings

    policies = detector_family_policy_set_from_settings(settings)
    return {
        family: policies.policy(family).effective_cooldown_seconds(global_cooldown_seconds) for family in DetectorFamily
    }


def same_event_gate_from_settings(settings) -> SameEventTriggerGate:
    return SameEventTriggerGate(
        trigger_cooldown_seconds=settings.trigger_cooldown_seconds,
        event_timing_config=EventTimingConfig.from_settings(
            settings, node_local_window_seconds=settings.localization_window_seconds
        ),
        sound_speed_mps=_default_sound_speed_mps(settings),
        clock_policy=ClockUncertaintyPolicy.from_settings(settings),
        family_cooldown_seconds=family_cooldown_seconds_from_settings(settings, settings.trigger_cooldown_seconds),
    )


def default_same_event_gate(localization_config) -> SameEventTriggerGate:
    """For an ingest processor built without Settings (tests): Settings defaults
    for everything but the cooldown and window it was given."""
    from minimappr.config import Settings

    defaults = Settings()
    return SameEventTriggerGate(
        trigger_cooldown_seconds=localization_config.trigger_cooldown_seconds,
        event_timing_config=EventTimingConfig.from_settings(
            defaults, node_local_window_seconds=localization_config.localization_window_seconds
        ),
        sound_speed_mps=_default_sound_speed_mps(defaults),
        clock_policy=ClockUncertaintyPolicy.from_settings(defaults),
        family_cooldown_seconds=family_cooldown_seconds_from_settings(
            defaults, localization_config.trigger_cooldown_seconds
        ),
    )


def _default_sound_speed_mps(settings) -> float:
    from minimappr.core.localization import speed_of_sound_mps

    return speed_of_sound_mps(settings.default_temperature_c, settings.default_humidity)
