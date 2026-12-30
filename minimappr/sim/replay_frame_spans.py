"""How the in-process replay cuts a node's WAV into ingest frames.

The WAV holds zeros where packets were lost, and the recorded clock state can
change at any packet. A frame therefore never covers a gap (live ingest got
nothing there) nor two clock states (it would lend one to the other's samples).
"""

from __future__ import annotations

from minimappr.calibration.frame_timing import NodeFrameTimingTable
from minimappr.core.audio_loss_stream import is_same_boot
from minimappr.core.captured_packet_timing import CapturedFrameTiming

NANOSECONDS_PER_SECOND = 1_000_000_000
# Far above packet-to-packet jitter, below the 2 ms step the live clock discipline looks for.
_CLOCK_STEP_NS = 1_000_000


def _continues(previous: CapturedFrameTiming, entry: CapturedFrameTiming, sample_rate_hz: int) -> bool:
    if entry.sample_offset != previous.sample_offset + previous.sample_count:
        return False
    if (entry.time_quality, entry.holdover_active, entry.start_time_is_packet_time) != (
        previous.time_quality, previous.holdover_active, previous.start_time_is_packet_time,
    ):
        return False
    if not is_same_boot(previous.boot_session or "", previous.boot_id, entry.boot_session or "", entry.boot_id):
        return False
    if entry.start_time_is_packet_time is False:
        return True  # receipt times jitter; they are no clock that could step
    nominal_ns = previous.sample_count * NANOSECONDS_PER_SECOND // sample_rate_hz
    return abs(entry.start_time_ns - previous.start_time_ns - nominal_ns) < _CLOCK_STEP_NS


def replay_frame_spans(
    table: NodeFrameTimingTable | None, *, total_samples: int, frame_samples: int
) -> list[tuple[int, int]]:
    """(first WAV sample, sample count) of each frame, at most ``frame_samples`` long."""
    if table is None or not table.frames:
        stretches = [(0, total_samples)]
    else:
        stretches = []
        previous: CapturedFrameTiming | None = None
        for entry in table.frames:
            end = min(entry.sample_offset + entry.sample_count, total_samples)
            if previous is not None and _continues(previous, entry, table.sample_rate_hz):
                stretches[-1] = (stretches[-1][0], end)
            else:
                stretches.append((max(entry.sample_offset, 0), end))
            previous = entry
    return [
        (first, min(frame_samples, end - first))
        for start, end in stretches
        for first in range(start, end, frame_samples)
    ]
