"""Noise-floor-relative ingest trigger (Field Mode W3-attribution, flag
``trigger_noise_floor_relative_enabled``, default on; off = absolute gate only).

The absolute ``trigger_rms`` gate decides whether a faint distant bird ever
opens a localization window: a call 10 dB over a quiet site's floor can sit
far below any fixed RMS threshold that also keeps a noisy site calm (the W2
faint scene needed ``trigger_rms`` hand-set to ~3x its floor). Here each node
tracks its own floor and a frame also triggers when it stands
``snr_db`` above that floor. The absolute gate is kept (OR), so every window
that opens today still opens.

The floor follows the frame-energy envelope in dB with an asymmetric one-pole
smoother: it falls quickly (``fall_seconds``) into quiet gaps and rises slowly
(``rise_seconds``), so a call lasting a fraction of a second barely lifts it
while a lasting change of ambience is followed within tens of seconds.

Because the floor hugs the envelope's lower edge, fluctuating ambience (gusty
wind, rain) would otherwise put its own peaks ``snr_db`` over it and trigger
continuously (every cooldown). The bar is therefore raised by
``fluctuation_multiplier`` x the slow mean excess of non-triggering frames over
the floor: ~0 dB on steady noise (faint birds keep the bare ``snr_db`` bar),
several dB in gusts.

Short-block excess (``trigger_short_block_excess_enabled``, default off): a
call shorter than a frame, or straddling two, is diluted by the frame's quiet
remainder. When the caller also passes the frame's loudest short block
(``peak_short_block_rms``), that level is judged against the same floor with
its own fluctuation allowance (block maxima fluctuate more than frame means)
and OR'd with the frame decision, so every frame that triggers today still
does. The floor itself always follows the whole-frame level. Same semantics as
``minimappr-core/src/stage1/noise_floor_relative_trigger.rs``. The block test
itself is ``core/short_block_excess_decision.py`` (use-case plan 2A):
``observe_with_decision`` reports it separately, so the impulse family
(``core/impulse_detector_family.py``) can open on it alone; its fluctuation
allowance is seeded by a running mean during warm-up (see that module). The
frame allowance (``mean_excess_db``) is deliberately not seeded: seeding it cut
cold-start rain triggers (gate rain scene 600 -> 180/h) but halved the
sidecar's fixes on a drone flying past right after start (Wave 2 review, 7 -> 3).

Median-channel level (``trigger_noise_floor_median_channel_level_enabled``,
default on): rain is a steady floor plus independent per-microphone drop
clicks, so the strongest channel's frame RMS has a heavy upper tail (1 h
replay: 99.99th percentile 12 dB over the 30th) that the mean-excess
allowance underestimates, and the trigger fired 73/h against 20/h for the
absolute gate alone. A real source reaches every microphone of a node, a
click usually one, so the median channel (lower middle for an even count)
keeps calls and drops clicks (quiet floors are identical). With it on, the floor and frame decision
follow ``frame_level_rms`` (the median channel) while the caller's absolute
gate keeps the strongest channel; short blocks stay any-channel and learn
their own allowance against that floor. Floor-only changes (slower fall,
p30/p50 running floors) were measured and made rain worse
(``docs/faint_call_admission_results.md``).

O(1) per frame, no I/O, no per-frame allocation beyond Python floats: safe on
the ingest hot path (``peak_short_block_rms`` is one O(N) numpy pass).
Non-finite levels are ignored so one corrupt frame cannot poison a node's
floor; per-node state is LRU-capped so node churn cannot grow it.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from minimappr.config import RelativeTriggerConfig
from minimappr.core.cross_channel_similarity import live_channel_indices
from minimappr.core.short_block_excess_decision import (
    ShortBlockExcessDecision,
    bootstrapped_excess_smoothing,
    decide_short_block_excess,
    level_db,
    one_pole_smoothing,
    rms_from_db,
)

# Least-recently-heard node floors are evicted beyond this (memory bound only;
# far above any real deployment's node count).
MAX_TRACKED_NODE_FLOORS = 1024


@dataclass(slots=True)
class _NodeFloorState:
    floor_db: float
    observed_seconds: float = 0.0
    # Slow mean of max(level - floor, 0) over non-triggering frames (fluctuation scale).
    mean_excess_db: float = 0.0
    # Same, for the loudest short block (only fed when the caller passes one).
    mean_short_block_excess_db: float = 0.0
    # Seconds of frames fed into ``mean_short_block_excess_db`` (warm-up seeding).
    short_block_excess_fed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class RelativeTriggerObservation:
    """One frame's relative-trigger outcome with the short-block sub-decision kept apart."""

    # The whole-frame level cleared the floor (+ its fluctuation allowance).
    frame_triggered: bool
    # None when no block level was passed (or the node was only just seeded).
    short_block: ShortBlockExcessDecision | None

    @property
    def short_block_fired(self) -> bool:
        return self.short_block is not None and self.short_block.fired


def short_block_samples(sample_rate_hz: float, block_seconds: float) -> int:
    # floor(x + 0.5), not round(): Python rounds half to even, Rust half away from zero.
    return max(1, int(math.floor(block_seconds * sample_rate_hz + 0.5)))


def peak_short_block_rms(channels_first: np.ndarray, sample_rate_hz: float, block_seconds: float) -> float:
    """Largest RMS over any channel's non-overlapping ``block_seconds`` blocks.

    Blocks start at sample 0; a remainder is covered by one extra block ending
    at the last sample (overlapping its neighbour) so every block has full
    length and the same noise variance. A frame no longer than one block
    yields its strongest channel's whole-frame RMS.
    """
    if channels_first.ndim != 2 or channels_first.shape[0] == 0 or channels_first.shape[1] == 0:
        return 0.0
    squared = np.square(channels_first, dtype=np.float64)
    frame_samples = squared.shape[1]
    block_samples = short_block_samples(sample_rate_hz, block_seconds)
    if block_samples >= frame_samples:
        return float(math.sqrt(float(squared.mean(axis=1).max())))
    full_block_count = frame_samples // block_samples
    block_mean_squares = (
        squared[:, : full_block_count * block_samples].reshape(squared.shape[0], full_block_count, block_samples).mean(axis=2)
    )
    peak_mean_square = float(block_mean_squares.max())
    if frame_samples % block_samples:
        peak_mean_square = max(peak_mean_square, float(squared[:, frame_samples - block_samples :].mean(axis=1).max()))
    return math.sqrt(peak_mean_square)


def median_channel_rms(channels_first: np.ndarray) -> float:
    """RMS of the median channel, the lower middle one for an even count (2
    channels: the weaker; 4: the second weakest), so one channel's transient
    cannot move it. Averaging the two middle mean squares would let a +20 dB
    click on one of two mics lift the level 17 dB.

    If that channel is dead (one of two, two of four), the median is taken over
    the live ones: the level would stay at 0 and no call could rise above it. A
    dead channel that is not the median stays in, as the weakest: leaving it
    out moves the median up one microphone and loses faint calls in rain."""
    if channels_first.ndim != 2:
        raise ValueError("Expected channels-first array")
    if channels_first.shape[0] == 0 or channels_first.shape[1] == 0:
        return 0.0
    mean_squares = np.mean(np.square(channels_first, dtype=np.float64), axis=1)
    live = live_channel_indices(channels_first)
    if live.size and _lower_middle_index(mean_squares) not in live:
        mean_squares = mean_squares[live]
    return float(math.sqrt(float(mean_squares[_lower_middle_index(mean_squares)])))


def _lower_middle_index(levels: np.ndarray) -> int:
    return int(np.argsort(levels, kind="stable")[(levels.size - 1) // 2])


class NoiseFloorRelativeTrigger:
    def __init__(self, config: RelativeTriggerConfig) -> None:
        self._config = config
        self._floor_by_node: OrderedDict[str, _NodeFloorState] = OrderedDict()

    def frame_level_rms(self, channels_first: np.ndarray, strongest_channel_rms: float) -> float:
        """The level this trigger's floor and frame decision follow: the
        caller's strongest-channel ``trigger_rms`` unless the median-channel
        level is configured (O(N), so call it off the event loop)."""
        if not self._config.median_channel_level:
            return strongest_channel_rms
        return median_channel_rms(channels_first)

    def floor_rms(self, node_id: str) -> float | None:
        state = self._floor_by_node.get(node_id)
        return None if state is None else rms_from_db(state.floor_db)

    def tracked_node_count(self) -> int:
        return len(self._floor_by_node)

    def is_warming_up(self, node_id: str) -> bool:
        """True while the node's next frame cannot trigger: its floor is
        untracked (the first frame only seeds it) or inside ``warmup_seconds``.
        Call before ``observe*`` (the sidecar's ``is_warming_up``)."""
        state = self._floor_by_node.get(node_id)
        return state is None or state.observed_seconds < self._config.warmup_seconds

    def forget_node(self, node_id: str) -> None:
        """Drop the node's floor (reboot or stream gap; the sidecar's ``forget_node``)."""
        self._floor_by_node.pop(node_id, None)

    def observe(
        self,
        node_id: str,
        frame_rms: float,
        frame_seconds: float,
        peak_short_block_rms: float | None = None,
    ) -> bool:
        """Update the node's floor with this frame; True when the frame (or,
        when given, its loudest short block) stands ``snr_db`` (+ its
        fluctuation allowance) above the floor as it was *before* the frame
        (so a call never raises its own bar)."""
        observation = self.observe_with_decision(node_id, frame_rms, frame_seconds, peak_short_block_rms)
        return observation is not None and (observation.frame_triggered or observation.short_block_fired)

    def observe_with_decision(
        self,
        node_id: str,
        frame_rms: float,
        frame_seconds: float,
        peak_short_block_rms: float | None = None,
    ) -> RelativeTriggerObservation | None:
        """``observe`` with the frame and short-block decisions reported
        separately; None for an ignored (non-finite) frame."""
        if not math.isfinite(frame_rms) or not math.isfinite(frame_seconds):
            return None
        if peak_short_block_rms is not None and not math.isfinite(peak_short_block_rms):
            return None
        config = self._config
        frame_level_db = level_db(frame_rms, config.minimum_rms)
        state = self._floor_by_node.get(node_id)
        if state is None:
            self._floor_by_node[node_id] = _NodeFloorState(floor_db=frame_level_db, observed_seconds=frame_seconds)
            if len(self._floor_by_node) > MAX_TRACKED_NODE_FLOORS:
                self._floor_by_node.popitem(last=False)
            return RelativeTriggerObservation(frame_triggered=False, short_block=None)
        self._floor_by_node.move_to_end(node_id)
        excess_db = frame_level_db - state.floor_db
        warmed_up = state.observed_seconds >= config.warmup_seconds
        required_db = config.snr_db + config.fluctuation_multiplier * state.mean_excess_db
        frame_triggered = warmed_up and frame_rms > config.minimum_rms and excess_db >= required_db
        short_block: ShortBlockExcessDecision | None = None
        if peak_short_block_rms is not None:
            short_block = decide_short_block_excess(
                peak_short_block_rms=peak_short_block_rms,
                floor_db=state.floor_db,
                mean_short_block_excess_db=state.mean_short_block_excess_db,
                warmed_up=warmed_up,
                snr_db=config.snr_db,
                fluctuation_multiplier=config.fluctuation_multiplier,
                minimum_rms=config.minimum_rms,
            )
        step_seconds = max(frame_seconds, 0.0)
        time_constant = config.fall_seconds if excess_db < 0.0 else config.rise_seconds
        state.floor_db += one_pole_smoothing(step_seconds, time_constant) * excess_db
        # Each allowance learns from the frames its own test did not fire on: a
        # frame where only a short block fired is still quiet for the frame
        # statistic (skipping it let measuring blocks alone, impulse family on,
        # move the broadband bar).
        if not frame_triggered:
            excess_smoothing = one_pole_smoothing(step_seconds, config.rise_seconds)
            state.mean_excess_db += excess_smoothing * (max(excess_db, 0.0) - state.mean_excess_db)
        if not (frame_triggered or (short_block is not None and short_block.fired)):
            if short_block is not None:
                state.short_block_excess_fed_seconds += step_seconds
                block_smoothing = bootstrapped_excess_smoothing(
                    step_seconds, config.rise_seconds, state.short_block_excess_fed_seconds
                )
                state.mean_short_block_excess_db += block_smoothing * (
                    max(short_block.excess_db, 0.0) - state.mean_short_block_excess_db
                )
        state.observed_seconds += frame_seconds
        return RelativeTriggerObservation(frame_triggered=frame_triggered, short_block=short_block)


def broadband_relatively_loud(
    observation: RelativeTriggerObservation | None, *, relative_enabled: bool, short_block_or_enabled: bool
) -> bool:
    """The broadband relative trigger's decision from an observation: the frame
    decision, OR'd with the short-block one only when the short-block excess
    candidate is on. Blocks measured only for the impulse family never open a
    broadband trigger (the sidecar's ``observe_node_frame`` rule)."""
    if not relative_enabled or observation is None:
        return False
    return observation.frame_triggered or (short_block_or_enabled and observation.short_block_fired)
