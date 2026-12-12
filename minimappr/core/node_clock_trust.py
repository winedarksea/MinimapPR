"""Step penalty and timeline-residual gate of one buffer's clock (Python ingest).

Mirror of the sidecar's node clock tracker (``dsp_node_clock_quality.rs``,
``StepPenalty`` and ``residual_over_hard_limit``), fed per frame by
``BufferTimelineDiscipline`` in the sidecar's order:

- Step penalty: a detected timestamp step (consecutive frames whose packet-time
  advance disagrees with their sample-index advance past the step threshold)
  raises the node's timing uncertainty to the step size (the larger of two
  overlapping steps). A re-anchor trusts packet time, so a step onto a wrong
  time rejoins with a real bias; the penalty covers it until the frame
  residual against the (re-anchored) timeline has stayed under the step
  threshold for ``step_recovery_holdoff_seconds`` of the node's own sample
  clock (immune to the step itself and to replay speed).
- Residual gate: the windowed residual magnitude over the hard limit flags the
  node (its audio cannot be time-aligned with other nodes); the flag clears
  only once the windowed residual is back under ``hard_limit * clear_ratio``,
  so one late-stamped frame cannot flip it. A re-anchor or reset forgets the
  residual and the flag (measured against a timeline that no longer applies);
  the step penalty survives both, as in the sidecar.
- Receipt-time audio: the penalty is held but not reported
  (``BufferTimelineDiscipline.clock_trust``) while the buffer is off packet
  time, as the sidecar's assessment times such a node as free-running and
  ignores it; it is reported again once packet time returns.

Frame-by-frame parity with the sidecar: ``tests/fixtures/clock_trust_parity_cases.json``.

Not mirrored: the sidecar's boot-session penalty (Python frames carry no boot
session).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class ClockTrustPolicy:
    step_threshold_ns: int
    step_recovery_holdoff_seconds: float
    hard_limit_ns: int
    residual_over_limit_clear_ratio: float

    @classmethod
    def from_settings(cls, settings: Any) -> "ClockTrustPolicy":
        return cls(
            step_threshold_ns=_seconds_to_ns(settings.localization_timestamp_step_threshold_seconds),
            step_recovery_holdoff_seconds=max(0.0, float(settings.localization_timestamp_step_recovery_holdoff_seconds)),
            hard_limit_ns=_seconds_to_ns(settings.localization_cross_node_max_timeline_residual_seconds),
            residual_over_limit_clear_ratio=min(
                1.0, max(0.0, float(settings.localization_timeline_residual_over_limit_clear_ratio))
            ),
        )


@dataclass(frozen=True, slots=True)
class BufferClockTrust:
    """What one buffer's clock trust says now (``AudioBuffer.sensor_clock_trust``)."""

    step_penalty_seconds: float | None
    timeline_residual_over_hard_limit: bool
    windowed_timeline_residual_seconds: float | None


@dataclass(slots=True)
class ClockTrustState:
    policy: ClockTrustPolicy
    sample_rate_hz: int
    step_penalty_seconds: float | None = None
    residual_over_hard_limit: bool = False
    _settled_since_sample_index: int | None = None

    def raise_step_penalty(self, step_ns: int) -> None:
        step_seconds = abs(step_ns) / NANOSECONDS_PER_SECOND
        if self.step_penalty_seconds is not None:
            step_seconds = max(self.step_penalty_seconds, step_seconds)
        self.step_penalty_seconds = step_seconds
        self._settled_since_sample_index = None

    def forget_residual(self) -> None:
        self.residual_over_hard_limit = False

    def reevaluate_residual(self, windowed_residual_ns: int | None) -> None:
        if windowed_residual_ns is None:
            return
        magnitude_ns = abs(windowed_residual_ns)
        if magnitude_ns > self.policy.hard_limit_ns:
            self.residual_over_hard_limit = True
        elif magnitude_ns <= self.policy.hard_limit_ns * self.policy.residual_over_limit_clear_ratio:
            self.residual_over_hard_limit = False

    def advance_step_recovery(self, frame_residual_ns: int, sample_index: int) -> None:
        """``frame_residual_ns``: the frame against the timeline after every
        correction this frame made."""
        if self.step_penalty_seconds is None:
            return
        if abs(frame_residual_ns) > self.policy.step_threshold_ns:
            self._settled_since_sample_index = None
            return
        if self._settled_since_sample_index is None:
            self._settled_since_sample_index = sample_index
        settled_seconds = (sample_index - self._settled_since_sample_index) / max(self.sample_rate_hz, 1)
        if settled_seconds >= self.policy.step_recovery_holdoff_seconds:
            self.step_penalty_seconds = None
            self._settled_since_sample_index = None


def _seconds_to_ns(seconds: float) -> int:
    value = float(seconds)
    if not math.isfinite(value):
        raise ValueError(f"clock trust duration must be finite, got {seconds!r}")
    return int(round(max(0.0, value) * NANOSECONDS_PER_SECOND))
