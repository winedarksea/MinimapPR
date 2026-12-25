"""The solve window of a broadband trigger on an array so wide that a sound
takes milliseconds to cross it.

A small array's window ends with the loud frame. On a wide one the last
microphones may hear the call only after that, so the window also takes the
crossing time that follows, and in a frame longer than the window it goes to
the part the microphones were compared on. The sidecar places its window by
the onset instead (``localization_event_onset.rs``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minimappr.core.cross_channel_similarity import pair_max_lag_seconds

# Below this crossing time the loud frame itself holds nearly all of a call on
# every microphone (2 ms: about 60 cm), so waiting a frame gains nothing.
MIN_CROSSING_SECONDS_TO_HOLD = 0.002

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class WideArraySolveWindow:
    center_time_ns: int
    window_seconds: float
    # How long the audio still missing at the trigger takes to arrive: one frame, or 0.
    awaited_frame_seconds: float


def array_crossing_seconds(sensor_offsets_m: np.ndarray) -> float:
    """The longest a sound can take to cross the array; 0 for a small one, whose
    triggers and solve windows ignore it."""
    if len(sensor_offsets_m) < 2:
        return 0.0
    longest = float(pair_max_lag_seconds(sensor_offsets_m).max())
    return longest if longest >= MIN_CROSSING_SECONDS_TO_HOLD else 0.0


def wide_array_solve_window(
    *,
    frame_end_ns: int,
    frame_seconds: float,
    crossing_seconds: float,
    window_seconds: float,
    compared_seconds: tuple[float, float] | None,
    crossing_time_has_arrived: bool,
) -> WideArraySolveWindow | None:
    """``window_seconds``: a small array's window. ``compared_seconds``: start and
    end of the audio the microphones were compared on, from the frame's end;
    None for two microphones, which are not compared. None: a small array."""
    if crossing_seconds <= 0.0:
        return None
    start, end = -window_seconds, 0.0
    if frame_seconds <= window_seconds:
        # The first arrival may lie in the frame before.
        start = min(start, -frame_seconds - crossing_seconds)
    elif compared_seconds is not None:
        start = compared_seconds[0]
        end = min(0.0, max(compared_seconds[1], start + window_seconds))
    end += crossing_seconds
    return WideArraySolveWindow(
        center_time_ns=frame_end_ns + round(0.5 * (start + end) * _NANOSECONDS_PER_SECOND),
        window_seconds=end - start,
        awaited_frame_seconds=0.0 if crossing_time_has_arrived else frame_seconds,
    )
