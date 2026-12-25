"""What one heard call looked and sounded like, kept with it until the alert rules decided.

A detection row is rewritten by later calls of the same animal, and an absorbed call
never gets a row or a file. So each call carries its own snapshot and a reference to its
audio, in memory only, from classification to the rule that may fire on it. The audio
is released as soon as nothing refers to it (no rule fired, the held call was forgotten).
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from minimappr.models import DetectionEvent

SNAPSHOT_MAX_SCORES = 5


@dataclass(frozen=True, eq=False)
class HeldClipAudio:
    """The stored clip is ``samples``; long gaps are closed when ``missing_ratio`` says there are any."""

    samples: np.ndarray = field(repr=False)
    sample_rate_hz: int
    missing_ratio: float = 0.0

    @property
    def duration_seconds(self) -> float:
        return self.samples.size / float(self.sample_rate_hz)


@dataclass(frozen=True, eq=False)
class HeardCallEvidence:
    # JSON-ready: time, label, scores, direction, position, all of this call and no other.
    snapshot: dict[str, Any]
    event_time_ns: int
    source_node_id: str | None
    sensor_ids: tuple[str, ...]
    label: str
    label_category: str
    label_confidence: float
    position_m: tuple[float, float, float] | None
    # Where the zones place the call: at its node when it was not localized.
    zone_position_m: tuple[float, float, float]
    # What the retention policy judges it by (``evidence_clip_policy.py``).
    retention_context: dict[str, Any]
    audio: HeldClipAudio | None
    # Why there is no audio; None when there is.
    audio_withheld_reason: str | None = None
    contains_speech: bool = False


@dataclass(frozen=True, slots=True)
class HeardCall:
    """A call on its way through the alert rules. ``detection`` may be re-placed at its
    animal's known position; ``evidence`` always stays that of the call itself."""

    detection: DetectionEvent
    evidence: HeardCallEvidence | None = None


class HeldAudioBudget:
    """Caps the memory of all held calls together. A call past it goes on without its audio."""

    def __init__(self, max_held_bytes: Callable[[], int]) -> None:
        self._max_held_bytes = max_held_bytes
        self.held_bytes = 0
        self.refused_clips = 0

    def hold(self, samples: np.ndarray, *, sample_rate_hz: int, missing_ratio: float) -> HeldClipAudio | None:
        samples = np.asarray(samples).reshape(-1)
        if self.held_bytes + samples.nbytes > self._max_held_bytes():
            self.refused_clips += 1
            return None
        if _owning_array_bytes(samples) > 2 * samples.nbytes:
            samples = samples.copy()  # a small view would keep its whole source alive
        held = HeldClipAudio(samples, int(sample_rate_hz), float(missing_ratio))
        self.held_bytes += samples.nbytes
        # Tied to the object's life, so no path that drops a call can forget to give memory back.
        weakref.finalize(held, self._release, samples.nbytes).atexit = False
        return held

    def _release(self, byte_count: int) -> None:
        self.held_bytes -= byte_count


def _owning_array_bytes(samples: np.ndarray) -> int:
    owner = samples
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    return owner.nbytes


def highest_scores(scores: dict[str, float]) -> dict[str, float]:
    ranked = sorted(scores.items(), key=lambda item: -float(item[1]))[:SNAPSHOT_MAX_SCORES]
    return {label: round(float(score), 4) for label, score in ranked}


def direction_of_position(
    position_m: tuple[float, float, float], origin_m: tuple[float, float, float]
) -> dict[str, float] | None:
    """Compass bearing and elevation from the array; None when the position is the array itself."""
    east, north, up = (float(target) - float(origin) for target, origin in zip(position_m, origin_m))
    horizontal_m = math.hypot(east, north)
    if not math.isfinite(horizontal_m) or max(horizontal_m, abs(up)) < 1e-6:
        return None
    return {
        "bearing_deg": round(math.degrees(math.atan2(east, north)) % 360.0, 1),
        "elevation_deg": round(math.degrees(math.atan2(up, horizontal_m)), 1),
    }
