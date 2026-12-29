"""Where a phone's capture timeline breaks.

Sample n of capture.wav is AudioRecord frame n, but Android can lose audio
without a failed read (Pixel 10 Pro XL, 2026-11-26: 527 ms). The size of such a
loss is known only to milliseconds, so each stretch between breaks gets its own
clock offset, and the audio in which a break may lie is not used at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import PhoneRecordingConfig

NANOSECONDS_PER_SECOND = 1e9


@dataclass(frozen=True, slots=True)
class CaptureTimestamp:
    """AudioRecord.getTimestamp: ``frame_position`` was captured at ``nano_time``."""

    frame_position: int
    nano_time: int


@dataclass(frozen=True, slots=True)
class CaptureBreak:
    """A discontinuity somewhere in capture samples [first_sample, last_sample]."""

    first_sample: float
    last_sample: float
    reason: str
    # Lost time where the phone's timestamps measured it (millisecond accuracy).
    missing_seconds: float | None = None


def breaks_from_timestamps(
    timestamps: Sequence[CaptureTimestamp], sample_rate_hz: int, config: PhoneRecordingConfig
) -> list[CaptureBreak]:
    """Persistent steps only: one stray timestamp is an outlier, not lost audio (app rule)."""
    breaks: list[CaptureBreak] = []
    reference: CaptureTimestamp | None = None
    held: CaptureTimestamp | None = None
    for timestamp in timestamps:
        if reference is None or timestamp.frame_position < reference.frame_position:
            reference, held = timestamp, None
            continue
        missing_seconds = (timestamp.nano_time - reference.nano_time) / NANOSECONDS_PER_SECOND - (
            timestamp.frame_position - reference.frame_position
        ) / sample_rate_hz
        over_threshold = abs(missing_seconds) > config.capture_timestamp_step_threshold_seconds
        if held is None and over_threshold:
            held = timestamp
            continue
        if held is not None and over_threshold:
            breaks.append(
                CaptureBreak(reference.frame_position, held.frame_position, "capture_timestamp_step", missing_seconds)
            )
        reference, held = timestamp, None
    return breaks


def breaks_from_gap_events(
    events: Iterable[Mapping[str, Any]],
    timestamp_breaks: Sequence[CaptureBreak],
    sample_rate_hz: int,
    config: PhoneRecordingConfig,
) -> list[CaptureBreak]:
    """The app's own ``capture_gap`` reports that the timestamps do not already locate."""
    window_samples = config.capture_gap_location_window_seconds * sample_rate_hz
    breaks: list[CaptureBreak] = []
    for event in events:
        if event.get("type") != "capture_gap" or event.get("got_frame") is None:
            continue
        got_frame = float(event["got_frame"])
        if event.get("source") == "failed_read" and event.get("expected_frame") is not None:
            breaks.append(CaptureBreak(float(event["expected_frame"]), got_frame, "failed_read"))
            continue
        already_located = any(
            located.last_sample >= got_frame - window_samples and located.first_sample <= got_frame
            for located in timestamp_breaks
        )
        if not already_located:
            missing_frames = event.get("missing_frames")
            breaks.append(
                CaptureBreak(
                    max(got_frame - window_samples, 0.0),
                    got_frame,
                    "reported_capture_gap",
                    None if missing_frames is None else float(missing_frames) / sample_rate_hz,
                )
            )
    return breaks


def breaks_from_own_sweep_intervals(
    played_output_frames: NDArray[np.float64],
    own_arrival_samples: NDArray[np.float64],
    sample_rate_hz: int,
    config: PhoneRecordingConfig,
) -> tuple[list[CaptureBreak], NDArray[np.bool_]]:
    """(breaks, mask of single mistimed own sweeps).

    Loses under the timestamp jitter show up as own-sweep intervals that differ
    from the played intervals. A playback slip looks the same; splitting there
    costs precision, never correctness.
    """
    count = own_arrival_samples.shape[0]
    mistimed = np.zeros(count, dtype=bool)
    if count < 3:
        return [], mistimed
    ratio = float(np.median(np.diff(own_arrival_samples) / np.diff(played_output_frames)))
    # Position of each own sweep relative to an unbroken timeline, in seconds.
    phase_seconds = (own_arrival_samples - ratio * played_output_frames) / sample_rate_hz
    tolerance = config.own_interval_step_tolerance_seconds
    breaks: list[CaptureBreak] = []
    previous = 0
    for index in range(1, count):
        step = phase_seconds[index] - phase_seconds[previous]
        if abs(step) > tolerance:
            returns_next = index + 1 < count and abs(phase_seconds[index + 1] - phase_seconds[previous]) <= tolerance
            if returns_next:
                mistimed[index] = True
                continue
            breaks.append(
                CaptureBreak(own_arrival_samples[previous], own_arrival_samples[index], "own_sweep_interval_step", None)
            )
        previous = index
    return breaks, mistimed


def merge_overlapping_breaks(breaks: Sequence[CaptureBreak]) -> tuple[CaptureBreak, ...]:
    merged: list[CaptureBreak] = []
    for item in sorted(breaks, key=lambda entry: entry.first_sample):
        if merged and item.first_sample < merged[-1].last_sample:
            last = merged[-1]
            # The same loss seen twice lies where both views overlap.
            merged[-1] = CaptureBreak(
                item.first_sample,
                min(last.last_sample, item.last_sample),
                f"{last.reason}+{item.reason}",
                last.missing_seconds if last.missing_seconds is not None else item.missing_seconds,
            )
        else:
            merged.append(item)
    return tuple(merged)


def segment_index_of(sample: float, breaks: Sequence[CaptureBreak]) -> int | None:
    """Continuous stretch holding ``sample``; None where a break may lie."""
    for index, item in enumerate(breaks):
        if sample <= item.first_sample:
            return index
        if sample < item.last_sample:
            return None
    return len(breaks)


def segment_sample_ranges(breaks: Sequence[CaptureBreak], total_samples: int) -> list[tuple[int, int]]:
    """[first, end) samples of each stretch, in ``segment_index_of`` order."""
    edges = [0.0]
    for item in breaks:
        edges += [np.floor(item.first_sample), np.ceil(item.last_sample)]
    edges.append(total_samples)
    return [
        (int(np.clip(edges[2 * i], 0, total_samples)), int(np.clip(edges[2 * i + 1], 0, total_samples)))
        for i in range(len(breaks) + 1)
    ]
