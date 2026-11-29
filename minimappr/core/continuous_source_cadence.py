"""Continuous-source cadence (use-case plan 2D), Python ingest side.

While a sustained trigger is open (a drone flying past keeps the trigger
level up), schedule a solve every policy ``cadence_seconds``, bypassing the
event cooldown. A cadence solve may update a track but never start one: its
candidate carries attempt kind ``continuous_source_cadence``, which
``position_observation`` treats as not event-triggered.

``ContinuousSourceCadenceScheduler`` mirrors
``minimappr-core/src/detector_families/continuous_source_cadence.rs`` (state
machine documented there: Closed -> Open on evidence, fixed-grid due times,
re-phase on another family's solve, close after ``close_after_quiet_seconds``
without evidence, Exhausted after ``max_open_seconds``, monotonic clock that
resets on a step back beyond the quiet window). Both read ``tests/fixtures/continuous_source_cadence_cases.json``.

Interface for the Python family dispatcher (``core/ingest_detector_families.py``,
plan 2C) or the integrator, once per accepted ingest frame:

    cadence = IngestContinuousSourceCadence.from_policy_set(settings.detector_family_policy_set())
    if cadence is not None:   # None: the family is disabled
        due = cadence.observe_frame(
            gate_key=CONTINUOUS_SOURCE_SITE_GATE_KEY,
            audio_end_ns=center_time_ns,  # the frame's packet-timeline time
            trigger_open_evidence=continuous_source_trigger_open(
                frame_energy=frame_energy, trigger_rms=trigger_rms, relatively_loud=relatively_loud),
            other_solve_opened=triggered,  # the broadband/other-family trigger fired on this frame
        )
        # due -> queue an EventCandidate with attempt_kind=CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND,
        # without committing the broadband cooldown, and skip its classification.

Trigger-open rule (same as the sidecar's ``dsp_continuous_source_cadence.rs``):
the broadband trigger's level condition with its cooldown ignored, i.e. frame
RMS at or over the absolute gate, or the noise-floor-relative trigger says the
frame stands above the node floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind
from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicy, DetectorFamilyPolicySet

# Same values and reasons as continuous_source_cadence.rs.
DEFAULT_CONTINUOUS_SOURCE_CLOSE_AFTER_QUIET_SECONDS = 0.4
DEFAULT_CONTINUOUS_SOURCE_MAX_OPEN_SECONDS = 180.0
CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND = SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE.value
# Python ingest keeps one site-wide trigger cooldown, so its cadence is site-wide too.
CONTINUOUS_SOURCE_SITE_GATE_KEY = "site"

_NANOSECONDS_PER_SECOND = 1_000_000_000


def continuous_source_cadence_solve_center_time_ns(frame_end_time_ns: int, solve_window_seconds: float) -> int:
    """Centre of a cadence solve's window: half the continuous policy's
    ``solve_window_seconds`` before the end of the frame the cadence fired on
    (a continuous source has no onset). Rust mirror:
    ``dsp_continuous_source_cadence::continuous_source_cadence_solve_center_time_ns``;
    shared fixture ``continuous_classifier_clip_cases.json`` ``cadence_solve_centre_cases``."""
    return int(frame_end_time_ns) - _seconds_to_ns(0.5 * solve_window_seconds)


def _seconds_to_ns(seconds: float) -> int:
    """Half away from zero, like Rust ``f64::round``."""
    return max(0, int(math.floor(float(seconds) * _NANOSECONDS_PER_SECOND + 0.5)))


def continuous_source_trigger_open(*, frame_energy: float, trigger_rms: float, relatively_loud: bool) -> bool:
    """The Python ingest trigger's level condition (``core/ingest.py``) without the cooldown."""
    return frame_energy >= trigger_rms or relatively_loud


@dataclass(frozen=True, slots=True)
class ContinuousSourceCadenceConfig:
    cadence_seconds: float
    close_after_quiet_seconds: float = DEFAULT_CONTINUOUS_SOURCE_CLOSE_AFTER_QUIET_SECONDS
    max_open_seconds: float = DEFAULT_CONTINUOUS_SOURCE_MAX_OPEN_SECONDS

    @classmethod
    def from_policy(cls, policy: DetectorFamilyPolicy) -> "ContinuousSourceCadenceConfig | None":
        if policy.cadence_seconds is None:
            return None
        return cls(cadence_seconds=policy.cadence_seconds)


class ContinuousSourceCadencePhase(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True, slots=True)
class ContinuousSourceCadenceDecision:
    cadence_solve_due: bool
    # Phase after the frame.
    phase: ContinuousSourceCadencePhase


class ContinuousSourceCadenceScheduler:
    def __init__(self, config: ContinuousSourceCadenceConfig) -> None:
        self._cadence_ns = max(1, _seconds_to_ns(config.cadence_seconds))
        self._close_after_quiet_ns = max(1, _seconds_to_ns(config.close_after_quiet_seconds))
        self._max_open_ns = _seconds_to_ns(config.max_open_seconds)
        self._phase = ContinuousSourceCadencePhase.CLOSED
        self._opened_ns = 0
        self._last_evidence_ns = 0
        self._next_due_ns = 0
        self._last_audio_ns: int | None = None

    @property
    def phase(self) -> ContinuousSourceCadencePhase:
        return self._phase

    def observe(
        self, *, audio_ns: int, trigger_open_evidence: bool, other_solve_opened: bool
    ) -> ContinuousSourceCadenceDecision:
        now_ns = self._monotonic_now_ns(int(audio_ns))
        self._last_audio_ns = now_ns
        if (
            self._phase is not ContinuousSourceCadencePhase.CLOSED
            and now_ns - self._last_evidence_ns >= self._close_after_quiet_ns
        ):
            self._phase = ContinuousSourceCadencePhase.CLOSED
        due = self._advance(now_ns, bool(trigger_open_evidence), bool(other_solve_opened))
        return ContinuousSourceCadenceDecision(cadence_solve_due=due, phase=self._phase)

    def _monotonic_now_ns(self, audio_ns: int) -> int:
        """Small steps back (interleaved node frames) clamp; one beyond the quiet window resets."""
        if self._last_audio_ns is None:
            return audio_ns
        if audio_ns + self._close_after_quiet_ns < self._last_audio_ns:
            self._phase = ContinuousSourceCadencePhase.CLOSED
            return audio_ns
        return max(audio_ns, self._last_audio_ns)

    def _advance(self, now_ns: int, evidence: bool, other_solve_opened: bool) -> bool:
        if self._phase is ContinuousSourceCadencePhase.CLOSED:
            if evidence:
                self._phase = ContinuousSourceCadencePhase.OPEN
                self._opened_ns = now_ns
                self._last_evidence_ns = now_ns
                self._next_due_ns = now_ns + self._cadence_ns
            return False
        if evidence:
            self._last_evidence_ns = now_ns
        if self._phase is ContinuousSourceCadencePhase.EXHAUSTED:
            return False
        if evidence and now_ns - self._opened_ns >= self._max_open_ns:
            self._phase = ContinuousSourceCadencePhase.EXHAUSTED
            return False
        if other_solve_opened:
            self._next_due_ns = now_ns + self._cadence_ns
            return False
        if not evidence or now_ns < self._next_due_ns:
            return False
        while self._next_due_ns <= now_ns:
            self._next_due_ns += self._cadence_ns
        return True


class IngestContinuousSourceCadence:
    """One scheduler per gate key, for the Python ingest family dispatcher."""

    def __init__(self, config: ContinuousSourceCadenceConfig) -> None:
        self._config = config
        self._schedulers_by_gate_key: dict[str, ContinuousSourceCadenceScheduler] = {}

    @classmethod
    def from_policy_set(cls, policy_set: DetectorFamilyPolicySet) -> "IngestContinuousSourceCadence | None":
        """``None`` while ``localization_continuous_source_cadence_enabled`` is off."""
        if not policy_set.is_enabled(DetectorFamily.CONTINUOUS_SOURCE):
            return None
        config = ContinuousSourceCadenceConfig.from_policy(policy_set.policy(DetectorFamily.CONTINUOUS_SOURCE))
        if config is None:  # policy resolution rejects this; keep the type checker honest
            raise ValueError("continuous_source policy has no cadence_seconds")
        return cls(config)

    def observe_frame(
        self, *, gate_key: str, audio_end_ns: int, trigger_open_evidence: bool, other_solve_opened: bool
    ) -> bool:
        """True when a cadence solve is due on this frame."""
        scheduler = self._schedulers_by_gate_key.get(gate_key)
        if scheduler is None:
            scheduler = ContinuousSourceCadenceScheduler(self._config)
            self._schedulers_by_gate_key[gate_key] = scheduler
        return scheduler.observe(
            audio_ns=audio_end_ns,
            trigger_open_evidence=trigger_open_evidence,
            other_solve_opened=other_solve_opened,
        ).cadence_solve_due

    def phase(self, gate_key: str) -> ContinuousSourceCadencePhase:
        scheduler = self._schedulers_by_gate_key.get(gate_key)
        return ContinuousSourceCadencePhase.CLOSED if scheduler is None else scheduler.phase

    def forget_gate(self, gate_key: str) -> None:
        self._schedulers_by_gate_key.pop(gate_key, None)
