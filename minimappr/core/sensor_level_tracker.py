"""Per-sensor noise statistics and clipping record for the solve's
participation gate (``core/localization_sensor_participation.py``).

Fed once per ingest frame at the participation gate's block granularity
(``event_block_seconds``), so the floor and its fluctuation describe exactly
the statistic the gate later tests: a 20 ms block's level. Each block:

- ``floor_db`` follows the block level in dB with the asymmetric one-pole of
  ``ingest_relative_trigger.py`` (fast fall into quiet gaps, slow rise), so it
  hugs the lower envelope and a call barely lifts it;
- ``mean_excess_db`` is the slow mean of ``max(level - floor, 0)`` over blocks
  that did not themselves clear the admission bar: ~0-1 dB on steady self-noise,
  several dB in wind or rain. The bar a block must clear is
  ``floor + event_snr_db + fluctuation_multiplier x mean_excess_db``, so a
  fluctuating ambience raises its own bar (the relative trigger's allowance).

Digital silence never moves the statistics (a dropout would otherwise make the
next noise-only blocks read as a large event for a full rise time). Clipping is
judged on the raw decoded samples against the frame's own decoded full scale
(``AudioSampleFormat.decoded_full_scale``: a gain-shifted wire format decodes
to +-2^-shift, not +-1) and kept as a bounded ring of recent clipped runs on
the buffer timeline, pruned to the buffer span, so a later clip cannot hide an
earlier one a lagged solve still reads.

Threading: ``measure_frame_channel_levels`` runs inside the ingest's
``asyncio.to_thread`` level pass; ``observe_frame`` and ``snapshot`` run on the
event loop, and the tracker holds no lock (it relies on that single loop). A
solve takes a ``snapshot`` on the loop (O(sensors)) and hands only that
immutable copy to its worker thread.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from minimappr.core.short_block_excess_decision import (
    bootstrapped_excess_smoothing,
    level_db,
    one_pole_smoothing,
)

# Least-recently-heard sensor states are evicted beyond this (memory bound only;
# far above any real deployment's sensor count).
MAX_TRACKED_SENSOR_LEVELS = 4096
# Clipped runs kept per sensor beyond the buffer-span pruning (memory bound only).
MAX_CLIPPED_RUNS_PER_SENSOR = 256
_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SensorParticipationConfig:
    """Settings: ``localization_sensor_*`` (core/sensor_participation_settings.py)."""

    own_floor_gate_enabled: bool
    event_snr_db: float
    noise_fluctuation_multiplier: float
    event_block_seconds: float
    event_anchor_radius_blocks: int
    noise_floor_rise_seconds: float
    noise_floor_fall_seconds: float
    noise_floor_warmup_seconds: float
    noise_floor_minimum_rms: float
    clipping_full_scale_fraction: float
    clipping_sample_fraction: float
    # Clipped runs older than this behind the newest frame are dropped (the buffer span).
    clipped_run_retention_seconds: float


def block_sample_count(sample_rate_hz: float, block_seconds: float) -> int:
    # floor(x + 0.5): the block length ingest_relative_trigger.short_block_samples yields.
    return max(1, int(math.floor(block_seconds * sample_rate_hz + 0.5)))


@dataclass(frozen=True, slots=True)
class FrameChannelLevels:
    """One ingest frame: per-channel block RMS on the processed samples
    (``(channels, blocks)``; non-overlapping, a remainder is a shorter last
    block), each block's duration, and the raw clipped-sample fraction."""

    block_rms: np.ndarray
    block_seconds: tuple[float, ...]
    raw_clipped_sample_fraction: tuple[float, ...]


def measure_frame_channel_levels(
    raw_channels_first: np.ndarray,
    processed_channels_first: np.ndarray,
    *,
    sample_rate_hz: float,
    block_seconds: float,
    clipping_level: float,
) -> FrameChannelLevels:
    """Block RMS is read on the processed samples (the domain solve windows are
    buffered in); clipping on the raw decoded samples at ``clipping_level``
    (absolute, already scaled to the frame's decoded full scale)."""
    if processed_channels_first.ndim != 2 or raw_channels_first.ndim != 2:
        raise ValueError("Expected channels-first arrays")
    channel_count, sample_count = processed_channels_first.shape
    if sample_count == 0 or sample_rate_hz <= 0:
        return FrameChannelLevels(np.zeros((channel_count, 0)), (), (0.0,) * channel_count)
    squared = np.square(processed_channels_first, dtype=np.float64)
    block_samples = block_sample_count(sample_rate_hz, block_seconds)
    full_block_count = sample_count // block_samples
    mean_squares: list[np.ndarray] = []
    durations: list[float] = []
    if full_block_count:
        mean_squares.append(
            squared[:, : full_block_count * block_samples]
            .reshape(channel_count, full_block_count, block_samples)
            .mean(axis=2)
        )
        durations.extend([block_samples / sample_rate_hz] * full_block_count)
    remainder = sample_count - full_block_count * block_samples
    if remainder:
        mean_squares.append(squared[:, full_block_count * block_samples :].mean(axis=1, keepdims=True))
        durations.append(remainder / sample_rate_hz)
    clipped_counts = np.count_nonzero(np.abs(raw_channels_first) >= clipping_level, axis=1)
    return FrameChannelLevels(
        block_rms=np.sqrt(np.concatenate(mean_squares, axis=1)),
        block_seconds=tuple(durations),
        raw_clipped_sample_fraction=tuple(float(count) / float(raw_channels_first.shape[1]) for count in clipped_counts),
    )


@dataclass(frozen=True, slots=True)
class ChannelNoiseReference:
    floor_db: float
    # Excess over the floor (dB) a block must reach to count as carrying an event.
    admission_excess_db: float


@dataclass(frozen=True, slots=True)
class SensorLevelSnapshot:
    """What one solve's participation decision reads, copied on the event loop."""

    config: SensorParticipationConfig
    # Sensors with a warmed floor only.
    noise_reference_by_sensor: dict[str, ChannelNoiseReference]
    # Sensors with a clipped run overlapping the solve window.
    clipped_sensor_ids: frozenset[str]


@dataclass(slots=True)
class _SensorLevelState:
    floor_db: float
    observed_seconds: float
    mean_excess_db: float = 0.0
    excess_fed_seconds: float = 0.0
    clipped_runs: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=MAX_CLIPPED_RUNS_PER_SENSOR))


class SensorLevelTracker:
    def __init__(self, config: SensorParticipationConfig) -> None:
        self._config = config
        self._state_by_sensor: OrderedDict[str, _SensorLevelState] = OrderedDict()
        self._clipped_run_retention_ns = int(config.clipped_run_retention_seconds * _NANOSECONDS_PER_SECOND)

    @property
    def config(self) -> SensorParticipationConfig:
        return self._config

    def tracked_sensor_count(self) -> int:
        return len(self._state_by_sensor)

    def forget_sensors(self, sensor_ids: Iterable[str]) -> None:
        """Drop the sensors' state (node reboot or stream gap: gains may have changed)."""
        for sensor_id in sensor_ids:
            self._state_by_sensor.pop(sensor_id, None)

    def _admission_excess_db(self, state: _SensorLevelState) -> float:
        return self._config.event_snr_db + self._config.noise_fluctuation_multiplier * state.mean_excess_db

    def observe_frame(
        self,
        *,
        sensor_ids: Sequence[str],
        channel_levels: FrameChannelLevels,
        frame_end_ns: int | None,
    ) -> None:
        """Fold one frame into each channel's statistics and clipping record.
        ``frame_end_ns`` is the frame's end on the buffer timeline (the one solve
        windows are cut on); None records levels but cannot place a clip."""
        frame_seconds = float(sum(channel_levels.block_seconds))
        if not math.isfinite(frame_seconds) or frame_seconds <= 0.0:
            return
        for channel_index, sensor_id in enumerate(sensor_ids):
            if channel_index >= channel_levels.block_rms.shape[0]:
                break
            state = self._state_by_sensor.get(sensor_id)
            for block_rms, block_seconds in zip(channel_levels.block_rms[channel_index], channel_levels.block_seconds):
                state = self._observe_block(sensor_id, state, float(block_rms), block_seconds)
            if state is None or frame_end_ns is None:
                continue
            self._record_clipping(state, channel_levels.raw_clipped_sample_fraction[channel_index], frame_end_ns, frame_seconds)

    def _observe_block(
        self, sensor_id: str, state: _SensorLevelState | None, block_rms: float, block_seconds: float
    ) -> _SensorLevelState | None:
        config = self._config
        if not math.isfinite(block_rms) or block_rms <= config.noise_floor_minimum_rms:
            return state
        block_level_db = level_db(block_rms, config.noise_floor_minimum_rms)
        if state is None:
            state = _SensorLevelState(floor_db=block_level_db, observed_seconds=block_seconds)
            self._state_by_sensor[sensor_id] = state
            if len(self._state_by_sensor) > MAX_TRACKED_SENSOR_LEVELS:
                self._state_by_sensor.popitem(last=False)
            return state
        excess_db = block_level_db - state.floor_db
        # Judged against the bar as it was before this block, so an event never
        # widens its own allowance.
        if excess_db < self._admission_excess_db(state):
            state.excess_fed_seconds += block_seconds
            smoothing = bootstrapped_excess_smoothing(
                block_seconds, config.noise_floor_rise_seconds, state.excess_fed_seconds
            )
            state.mean_excess_db += smoothing * (max(excess_db, 0.0) - state.mean_excess_db)
        time_constant_seconds = config.noise_floor_fall_seconds if excess_db < 0.0 else config.noise_floor_rise_seconds
        state.floor_db += one_pole_smoothing(block_seconds, time_constant_seconds) * excess_db
        state.observed_seconds += block_seconds
        self._state_by_sensor.move_to_end(sensor_id)
        return state

    def _record_clipping(
        self, state: _SensorLevelState, clipped_sample_fraction: float, frame_end_ns: int, frame_seconds: float
    ) -> None:
        runs = state.clipped_runs
        while runs and runs[0][1] < frame_end_ns - self._clipped_run_retention_ns:
            runs.popleft()
        if clipped_sample_fraction < self._config.clipping_sample_fraction:
            return
        frame_duration_ns = int(round(frame_seconds * _NANOSECONDS_PER_SECOND))
        frame_start_ns = frame_end_ns - frame_duration_ns
        # Contiguous clipped frames (one frame of slack) extend the latest run.
        if runs and frame_start_ns <= runs[-1][1] + frame_duration_ns:
            runs[-1] = (runs[-1][0], max(runs[-1][1], frame_end_ns))
        else:
            runs.append((frame_start_ns, frame_end_ns))

    def noise_reference(self, sensor_id: str) -> ChannelNoiseReference | None:
        """The channel's floor and admission excess, or None until it has
        ``noise_floor_warmup_seconds`` of audio."""
        state = self._state_by_sensor.get(sensor_id)
        if state is None or state.observed_seconds < self._config.noise_floor_warmup_seconds:
            return None
        return ChannelNoiseReference(floor_db=state.floor_db, admission_excess_db=self._admission_excess_db(state))

    def snapshot(self, sensor_ids: Iterable[str], window_start_ns: int, window_end_ns: int) -> SensorLevelSnapshot:
        noise_reference_by_sensor: dict[str, ChannelNoiseReference] = {}
        clipped_sensor_ids: set[str] = set()
        for sensor_id in sensor_ids:
            reference = self.noise_reference(sensor_id)
            if reference is not None:
                noise_reference_by_sensor[sensor_id] = reference
            if self.clipped_within(sensor_id, window_start_ns, window_end_ns):
                clipped_sensor_ids.add(sensor_id)
        return SensorLevelSnapshot(
            config=self._config,
            noise_reference_by_sensor=noise_reference_by_sensor,
            clipped_sensor_ids=frozenset(clipped_sensor_ids),
        )

    def clipped_within(self, sensor_id: str, start_ns: int, end_ns: int) -> bool:
        """True when any retained clipped run of the channel overlaps ``[start_ns, end_ns]``."""
        state = self._state_by_sensor.get(sensor_id)
        if state is None:
            return False
        return any(run_start <= end_ns and run_end >= start_ns for run_start, run_end in state.clipped_runs)


__all__ = [
    "MAX_CLIPPED_RUNS_PER_SENSOR",
    "MAX_TRACKED_SENSOR_LEVELS",
    "ChannelNoiseReference",
    "FrameChannelLevels",
    "SensorLevelSnapshot",
    "SensorLevelTracker",
    "SensorParticipationConfig",
    "block_sample_count",
    "measure_frame_channel_levels",
]
