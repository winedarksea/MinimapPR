"""Per-source activity on the STFT frame grid and the sample-domain activity gate.

Activity intervals (packet audio time, ns) come from ``SourceTrajectory``.
Two frame masks are derived per source:

* ``active``: the frame overlaps an activity interval -> the source is
  extracted / nulled in that frame.
* ``guarded_active``: overlap with intervals widened by a guard margin. A
  frame counts as *target-silent* (usable for that target's noise covariance)
  only when it is outside ``guarded_active``. Probe C showed target leakage
  into the noise covariance cancels the target (3-20 dB at loading 1e-3), so
  activity edges are excluded conservatively.

The sample gate keeps samples inside the intervals at unity and adds a
raised-cosine fade *outside* each interval, so in-interval audio is never
attenuated by the fade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.stft_block_processing import StftFrameGrid
from minimappr.object_render.types import SourceTrajectory

_NANOSECONDS_PER_SECOND = 1_000_000_000


def activity_intervals_in_samples(
    trajectory: SourceTrajectory,
    start_time_ns: int,
    sample_rate_hz: int,
) -> NDArray[np.int64]:
    """Half-open ``[start, end)`` sample spans, shape (K, 2), relative to ``start_time_ns``."""
    spans = [
        (
            round((interval.start_ns - start_time_ns) * sample_rate_hz / _NANOSECONDS_PER_SECOND),
            round((interval.end_ns - start_time_ns) * sample_rate_hz / _NANOSECONDS_PER_SECOND),
        )
        for interval in trajectory.activity_intervals
        if interval.end_ns > interval.start_ns
    ]
    if not spans:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(spans, dtype=np.int64)


def frames_overlapping_sample_spans(grid: StftFrameGrid, sample_spans: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Boolean mask (frames,) of frames whose support overlaps any span."""
    mask = np.zeros(grid.frame_count, dtype=bool)
    for span_start, span_end in np.asarray(sample_spans, dtype=np.int64):
        if span_end <= span_start:
            continue
        # Frame t covers [t*hop - pad, t*hop - pad + size): overlap iff it starts before
        # span_end and ends after span_start.
        first_frame = (span_start + grid.left_padding_samples - grid.stft_size) // grid.stft_hop + 1
        last_frame = -(-(span_end + grid.left_padding_samples) // grid.stft_hop) - 1
        first_frame = max(first_frame, 0)
        last_frame = min(last_frame, grid.frame_count - 1)
        if last_frame >= first_frame:
            mask[first_frame : last_frame + 1] = True
    return mask


@dataclass(frozen=True, slots=True)
class SourceActivityFrames:
    """Frame-domain activity of one source (masks have length ``grid.frame_count``)."""

    source_id: str
    sample_spans: NDArray[np.int64]
    active: NDArray[np.bool_]
    guarded_active: NDArray[np.bool_]

    @property
    def silent_for_covariance(self) -> NDArray[np.bool_]:
        return ~self.guarded_active


def source_activity_frames(
    trajectory: SourceTrajectory,
    grid: StftFrameGrid,
    *,
    start_time_ns: int,
    sample_rate_hz: int,
    guard_samples: int,
) -> SourceActivityFrames:
    if guard_samples < 0:
        raise ValueError("guard_samples must be >= 0")
    spans = activity_intervals_in_samples(trajectory, start_time_ns, sample_rate_hz)
    guarded = spans + np.array([-guard_samples, guard_samples], dtype=np.int64)[None, :]
    return SourceActivityFrames(
        source_id=trajectory.source_id,
        sample_spans=spans,
        active=frames_overlapping_sample_spans(grid, spans),
        guarded_active=frames_overlapping_sample_spans(grid, guarded),
    )


def activity_gate_for_samples(
    sample_spans: NDArray[np.int64],
    first_sample: int,
    sample_count: int,
    fade_samples: int,
) -> NDArray[np.float64]:
    """Gain in [0, 1] for samples ``[first_sample, first_sample + sample_count)``."""
    sample_index = np.arange(first_sample, first_sample + sample_count, dtype=np.float64)
    gate = np.zeros(sample_count, dtype=np.float64)
    for span_start, span_end in np.asarray(sample_spans, dtype=np.int64):
        if span_end <= span_start:
            continue
        inside = (sample_index >= span_start) & (sample_index < span_end)
        gate[inside] = 1.0
        if fade_samples <= 0:
            continue
        # Distance (in samples) outside the span; fade 1 -> 0 across fade_samples.
        before = span_start - sample_index
        after = sample_index - (span_end - 1)
        for distance in (before, after):
            in_fade = (distance > 0) & (distance <= fade_samples)
            fade_gain = 0.5 + 0.5 * np.cos(np.pi * distance[in_fade] / (fade_samples + 1))
            gate[in_fade] = np.maximum(gate[in_fade], fade_gain)
    return gate
