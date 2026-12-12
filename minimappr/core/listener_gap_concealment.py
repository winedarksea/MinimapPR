"""Listener gap concealment: the Python twin of the sidecar's listenable windows.

Lost packets stay zero-filled in the canonical buffer (localization and
classifiers must see real missing coverage). Audio a person listens to (recent
node audio, speech clips, omni-scan listening copies) instead gets the same
concealment as ``minimappr-core/src/sensor_stream_buffer.rs``
(``conceal_missing_spans_in_window``), applied to a copy:

* gaps of at most ``MAX_SPLINE_GAP_SAMPLES`` are bridged with a Catmull-Rom
  spline through the two samples on each side, clamped to those four samples'
  min/max so it cannot overshoot into a click;
* longer gaps get a micro-fade: the left neighbour fades out and the right
  neighbour fades in over ``MICRO_FADE_EDGE_SECONDS`` (cos^2 / sin^2 edges,
  capped at half the gap), silence between.

Gaps touching either window end are left as zero fill (no anchor on one side).
Gaps are concealed left to right in place, so a spline's outer context can be
the previous gap's concealed value, exactly as in Rust. Arithmetic is float32
like the Rust ``f32`` path; ``tests/fixtures/listener_gap_concealment_parity_cases.json``
pins both sides to the same output.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from minimappr.recording_store.gap_crossfade import find_coverage_gaps

MAX_SPLINE_GAP_SAMPLES = 15
MICRO_FADE_EDGE_SECONDS = 0.002


def micro_fade_edge_samples(gap_sample_count: int, sample_rate_hz: int) -> int:
    # floor(x + 0.5) is Rust's f64::round for these positive values; Python's
    # round() would bank to even at .5.
    desired_edge_samples = max(1, int(math.floor(MICRO_FADE_EDGE_SECONDS * float(sample_rate_hz) + 0.5)))
    return max(1, min(desired_edge_samples, gap_sample_count // 2))


def _catmull_rom_gap(
    p0: np.float32, p1: np.float32, p2: np.float32, p3: np.float32, gap_sample_count: int
) -> NDArray[np.float32]:
    t = (np.arange(1, gap_sample_count + 1, dtype=np.float32) / np.float32(gap_sample_count + 1)).astype(np.float32)
    t2 = t * t
    t3 = t2 * t
    half = np.float32(0.5)
    two = np.float32(2.0)
    interpolated = half * (
        (two * p1)
        + (-p0 + p2) * t
        + (two * p0 - np.float32(5.0) * p1 + np.float32(4.0) * p2 - p3) * t2
        + (-p0 + np.float32(3.0) * p1 - np.float32(3.0) * p2 + p3) * t3
    )
    lower_bound = min(p0, p1, p2, p3)
    upper_bound = max(p0, p1, p2, p3)
    return np.clip(interpolated, lower_bound, upper_bound).astype(np.float32)


def _micro_fade_gap(
    left_anchor: np.float32, right_anchor: np.float32, gap_sample_count: int, sample_rate_hz: int
) -> NDArray[np.float32]:
    edge_samples = micro_fade_edge_samples(gap_sample_count, sample_rate_hz)
    if edge_samples == 1:
        phases = np.asarray([0.5], dtype=np.float32)
    else:
        phases = np.arange(edge_samples, dtype=np.float32) / np.float32(edge_samples - 1)
    angles = np.clip(phases, 0.0, 1.0).astype(np.float32) * np.float32(math.pi / 2.0)
    concealed = np.zeros(gap_sample_count, dtype=np.float32)
    concealed[:edge_samples] = left_anchor * np.square(np.cos(angles))
    concealed[gap_sample_count - edge_samples :] = right_anchor * np.square(np.sin(angles))
    return concealed


def _conceal_channel_in_place(samples: NDArray[np.float32], coverage: NDArray[np.bool_], sample_rate_hz: int) -> int:
    concealed_sample_count = 0
    total = samples.size
    for gap in find_coverage_gaps(coverage):
        gap_start = gap.start_index
        gap_end = gap_start + gap.sample_count
        if gap_start == 0 or gap_end >= total:
            continue
        left_anchor = samples[gap_start - 1]
        right_anchor = samples[gap_end]
        if gap.sample_count <= MAX_SPLINE_GAP_SAMPLES:
            left_context = samples[gap_start - 2] if gap_start >= 2 else left_anchor
            right_context = samples[gap_end + 1] if gap_end + 1 < total else right_anchor
            fill = _catmull_rom_gap(left_context, left_anchor, right_anchor, right_context, gap.sample_count)
        else:
            fill = _micro_fade_gap(left_anchor, right_anchor, gap.sample_count, sample_rate_hz)
        samples[gap_start:gap_end] = fill
        concealed_sample_count += gap.sample_count
    return concealed_sample_count


def conceal_listener_gaps(
    samples: np.ndarray, coverage: np.ndarray, sample_rate_hz: int
) -> tuple[NDArray[np.float32], int]:
    """A concealed float32 copy of ``samples`` and the number of samples concealed.

    ``samples`` is ``(n,)`` or ``(channels, n)``; ``coverage`` is a boolean mask of
    the same shape, or ``(n,)`` shared by every channel. ``samples`` is not modified.
    """
    listening_copy = np.array(samples, dtype=np.float32, copy=True)
    coverage_mask = np.asarray(coverage, dtype=np.bool_)
    if coverage_mask.shape[-1] != listening_copy.shape[-1]:
        raise ValueError("coverage length must match the sample axis")
    if listening_copy.ndim == 1:
        if coverage_mask.ndim != 1:
            raise ValueError("mono samples need a 1-D coverage mask")
        return listening_copy, _conceal_channel_in_place(listening_copy, coverage_mask, sample_rate_hz)
    channel_masks = np.broadcast_to(coverage_mask, listening_copy.shape)
    concealed_sample_count = 0
    for channel_index in range(listening_copy.shape[0]):
        concealed_sample_count += _conceal_channel_in_place(
            listening_copy[channel_index], channel_masks[channel_index], sample_rate_hz
        )
    return listening_copy, concealed_sample_count


__all__ = [
    "MAX_SPLINE_GAP_SAMPLES",
    "MICRO_FADE_EDGE_SECONDS",
    "conceal_listener_gaps",
    "micro_fade_edge_samples",
]
