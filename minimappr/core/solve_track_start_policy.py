"""Which solves the family policy forbids from starting a track (plan 2D).

A detector family's ``may_start_track`` (``detector_family_config.py``) says
whether a solve it opened may start a provisional track or only update one.
The position-observation pipeline already starts tracks only from
event-triggered attempt kinds; this adds the policy on top, so an operator's
``localization_detector_family_policies`` override (e.g. impulse
``may_start_track: false``) is honoured. ``continuous_source`` defaults to
false and its cadence solves are not event-triggered either.

Provisional exception (Wave 3 review): with
``live_track_provisional_tracks_visible_enabled`` an operator has asked to see
untrusted tracks, so a continuous-source cadence fix may start a provisional
(hidden, unlabelled) track, and a continuous clip's label may start a labelled
one (plan 3E). Off, cadence fixes and their clips only update tracks.
"""

from __future__ import annotations

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind
from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicySet

# Mirror of Rust ``SolveAttemptKind::detector_family`` (localization_sensor_entry.rs).
DETECTOR_FAMILY_BY_ATTEMPT_KIND: dict[SolveAttemptKind, DetectorFamily] = {
    SolveAttemptKind.EVENT_TRIGGER_ABSOLUTE_RMS: DetectorFamily.BROADBAND,
    SolveAttemptKind.EVENT_TRIGGER_NOISE_FLOOR_RELATIVE: DetectorFamily.BROADBAND,
    SolveAttemptKind.SCHEDULED_CLASSIFIER_RENDER: DetectorFamily.BROADBAND,
    SolveAttemptKind.NOT_ATTEMPTED: DetectorFamily.BROADBAND,
    SolveAttemptKind.ONSET_CLUSTER: DetectorFamily.BROADBAND,
    SolveAttemptKind.EVENT_TRIGGER_IMPULSE: DetectorFamily.IMPULSE,
    SolveAttemptKind.EVENT_TRIGGER_SUSTAINED_NARROWBAND: DetectorFamily.SUSTAINED_NARROWBAND,
    SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE: DetectorFamily.CONTINUOUS_SOURCE,
}


# Attempt kinds that may start a provisional track when provisional tracks are visible.
PROVISIONAL_TRACK_START_ATTEMPT_KINDS: frozenset[str] = frozenset(
    {SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE.value}
)


def provisional_track_start_attempt_kinds(*, provisional_tracks_visible: bool) -> frozenset[str]:
    """Non-event attempt kinds allowed to start a provisional track (empty when hidden)."""
    return PROVISIONAL_TRACK_START_ATTEMPT_KINDS if provisional_tracks_visible else frozenset()


def track_start_denied_attempt_kinds(policy_set: DetectorFamilyPolicySet) -> frozenset[str]:
    """Attempt-kind wire values whose family policy has ``may_start_track`` false."""
    return frozenset(
        attempt_kind.value
        for attempt_kind, family in DETECTOR_FAMILY_BY_ATTEMPT_KIND.items()
        if not policy_set.policy(family).may_start_track
    )
