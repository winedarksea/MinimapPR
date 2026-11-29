"""Short-block excess decision (use-case plan 2A, impulse family): the loudest
short block of a frame judged against the node's noise floor, reported as its
own sub-decision with its own evidence instead of being OR'd invisibly into
the frame decision. Mirror of
``minimappr-core/src/stage1/short_block_excess_decision.rs``; both languages
read ``tests/fixtures/impulse_detector_family_cases.json``.

Why separate: a 12-30 ms transient inside a 20 ms frame (or straddling two)
is diluted by the frame's quiet remainder, so the frame decision misses it
while its loudest 5 ms block stands well over the floor. The impulse family
opens a trigger from this decision alone; the broadband short-block OR
(``trigger_short_block_excess_enabled``) consumes the same decision.

Warm-up seeding: the block fluctuation allowance (slow mean of the block's
excess over the floor on non-firing frames) used to start at 0 dB and
converge on the floor's 20 s rise constant, so for the first tens of seconds
rain clicks met a bare ``snr_db`` bar (19 startup false triggers in 30 s vs 6
without blocks, ``docs/faint_call_admission_results.md``). It is now a
running mean until it has seen ``rise_seconds`` of frames
(``bootstrapped_excess_smoothing``): by the end of the 1 s warm-up it already
holds the site's true block fluctuation, so rain is calm from the start while
an early chip still meets the converged (not an inflated) bar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DECIBELS_PER_AMPLITUDE_DECADE = 20.0
MINIMUM_TIME_CONSTANT_SECONDS = 1e-9


def one_pole_smoothing(step_seconds: float, time_constant_seconds: float) -> float:
    return 1.0 - math.exp(-step_seconds / max(time_constant_seconds, MINIMUM_TIME_CONSTANT_SECONDS))


def bootstrapped_excess_smoothing(step_seconds: float, time_constant_seconds: float, fed_seconds: float) -> float:
    """Smoothing of a slow excess mean that has been fed ``fed_seconds``
    (this step included): the running mean's ``step / fed`` until the one-pole
    constant takes over, so the mean is the true average from its first frames
    instead of creeping up from 0."""
    one_pole = one_pole_smoothing(step_seconds, time_constant_seconds)
    if fed_seconds <= 0.0:
        return one_pole
    return max(one_pole, min(1.0, step_seconds / fed_seconds))


def level_db(rms: float, minimum_rms: float) -> float:
    return DECIBELS_PER_AMPLITUDE_DECADE * math.log10(max(rms, minimum_rms))


def rms_from_db(decibels: float) -> float:
    return 10.0 ** (decibels / DECIBELS_PER_AMPLITUDE_DECADE)


@dataclass(frozen=True, slots=True)
class ShortBlockExcessDecision:
    """Evidence of one frame's short-block test, against the floor *before* the frame."""

    fired: bool
    block_level_db: float
    floor_db: float
    # snr_db + fluctuation_multiplier x the block fluctuation mean.
    required_excess_db: float
    warmed_up: bool

    @property
    def excess_db(self) -> float:
        return self.block_level_db - self.floor_db

    @property
    def trigger_level_rms(self) -> float:
        """Block RMS this frame had to reach (the onset scan's level)."""
        return rms_from_db(self.floor_db + self.required_excess_db)


def decide_short_block_excess(
    *,
    peak_short_block_rms: float,
    floor_db: float,
    mean_short_block_excess_db: float,
    warmed_up: bool,
    snr_db: float,
    fluctuation_multiplier: float,
    minimum_rms: float,
) -> ShortBlockExcessDecision:
    block_level_db = level_db(peak_short_block_rms, minimum_rms)
    required_excess_db = snr_db + fluctuation_multiplier * mean_short_block_excess_db
    fired = warmed_up and peak_short_block_rms > minimum_rms and block_level_db - floor_db >= required_excess_db
    return ShortBlockExcessDecision(
        fired=fired,
        block_level_db=block_level_db,
        floor_db=floor_db,
        required_excess_db=required_excess_db,
        warmed_up=warmed_up,
    )


def short_block_onset_offset_seconds(
    channels_first: np.ndarray, sample_rate_hz: float, block_samples: int, level_rms: float
) -> float | None:
    """Seconds from the frame's first sample to the first short block whose
    strongest channel reaches ``level_rms`` (blocks tiled as in
    ``peak_short_block_rms``: from sample 0, plus one tail block ending at the
    last sample). A frame whose block fired has such a block; the loudest
    block answers only when float rounding hides it. ``None`` for an empty frame."""
    if channels_first.ndim != 2 or channels_first.shape[0] == 0 or channels_first.shape[1] == 0 or sample_rate_hz <= 0:
        return None
    frame_samples = channels_first.shape[1]
    block_samples = max(1, min(int(block_samples), frame_samples))
    squared = np.square(channels_first, dtype=np.float64)
    starts = list(range(0, frame_samples - block_samples + 1, block_samples))
    if frame_samples % block_samples:
        starts.append(frame_samples - block_samples)
    level_mean_square = level_rms * level_rms
    loudest_start, loudest_mean_square = starts[0], -1.0
    for start in starts:
        block_mean_square = float(squared[:, start : start + block_samples].mean(axis=1).max())
        if block_mean_square >= level_mean_square:
            return start / sample_rate_hz
        if block_mean_square > loudest_mean_square:
            loudest_start, loudest_mean_square = start, block_mean_square
    return loudest_start / sample_rate_hz
