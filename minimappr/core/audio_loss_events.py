"""What goes into and comes out of ``AudioLossTracker``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

NANOSECONDS_PER_SECOND = 1_000_000_000


class PositionSource(str, Enum):
    SAMPLE_INDEX = "sample_index"
    SEQUENCE = "sequence"
    CAPTURE_TIME = "capture_time"


@dataclass(slots=True)
class ObservedFrame:
    """What the tracker reads from one buffered frame."""

    node_id: str
    boot_session: str
    start_sample_index: int | None
    end_sample_index: int | None
    sequence: int | None
    sample_rate_hz: int
    sample_count: int
    capture_start_ns: int
    capture_end_ns: int
    received_ns: int
    timing_diagnostics: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class StreamPosition:
    """Where a stream stands: enough to measure the loss after a server restart."""

    source: PositionSource
    next_position: int
    units_per_second: float
    wrap_modulus: int | None
    last_sequence: int | None
    boot_session: str
    boot_id: int | None


@dataclass(slots=True)
class LossWindow:
    """The break itself. ``*_diagnostics`` are the node's own counters on either side."""

    server_start_ns: int
    monotonic_start_seconds: float
    capture_start_ns: int
    before_diagnostics: dict[str, Any] | None
    server_end_ns: int | None = None
    monotonic_end_seconds: float | None = None
    capture_end_ns: int | None = None
    after_diagnostics: dict[str, Any] | None = None
    # When a server first stopped during the break, if one did.
    server_stopped_ns: int | None = None
    # A killed server may have received audio for this much longer than it saved.
    start_uncertain_seconds: float = 0.0
    # The wall clock was changed while no server ran, so the server times do not
    # tell how long this lasted.
    times_uncertain: bool = False

    def duration_seconds(self) -> float:
        end = self.monotonic_end_seconds
        return 0.0 if end is None else end - self.monotonic_start_seconds


@dataclass(frozen=True, slots=True)
class SavedStream:
    """What the next process needs to carry on with a stream."""

    node_id: str
    last_audio_ns: int
    capture_end_ns: int
    diagnostics: dict[str, Any] | None
    position: StreamPosition
    server_stopped_ns: int | None = None
    start_uncertain_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class OutageStarted:
    """The node has been silent for longer than the late-audio window."""

    node_id: str
    outage_id: str
    window: LossWindow
    # The server stopping began it; a stop later on shows only in the window.
    server_was_stopped: bool


@dataclass(frozen=True, slots=True)
class LossSettled:
    """A gap that can no longer be filled. ``lost_seconds`` None: the stream restarted, so unknown."""

    node_id: str
    outage_id: str
    window: LossWindow
    lost_seconds: float | None
    lost_frames: int | None
    is_outage: bool
    node_restarted: bool
    server_was_stopped: bool


@dataclass(frozen=True, slots=True)
class OutageWithdrawn:
    """A silence reported as an outage turned out to have lost nothing worth a record."""

    node_id: str
    outage_id: str


LossEvent = OutageStarted | LossSettled | OutageWithdrawn
