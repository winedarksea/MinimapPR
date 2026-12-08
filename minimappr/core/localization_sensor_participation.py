"""Which buffered sensors take part in a Python-ingest localization solve.

The legacy gate kept a channel when its window RMS cleared one array-wide bar,
``trigger_rms x sensor_energy_threshold_multiplier``. That is a level test,
not a "does this channel carry the event" test: a mic that reads consistently
quieter than its siblings (partly blocked port, weak capsule; the 2026-12-07
tetra's apex mic sat 7-21 dB down in every band yet stayed coherent ~0.7 above
600 Hz) failed it on most events, so most single-node solves fell from the
full_3d tier to 2d on three mics. TDOA needs the event's *timing* on a
channel, which is a property of the channel's own SNR, not of its gain.

So each channel is also judged against its OWN noise floor: a channel whose
loudest short block in the solve window stands ``event_snr_db`` over the floor
it has shown at ingest carries the event and is kept, however quiet it is in
absolute terms. Event SNR is gain-invariant, so no per-channel gain
normalisation is needed (a learned gain cannot tell a weak capsule from a
dead one at a quiet site: both just read low).

- OR, not replace: a channel that clears the legacy bar is still kept. A loud
  source that lasts past the floor's rise time (a hovering drone) lifts every
  floor into itself; the legacy bar keeps those solves at full strength. So
  this gate only ever adds channels, never newly blocks a faint far event.
- A dead channel (noise floor only, or digital silence) shows no excess over
  its own floor, so it is not admitted by this path.
- Clipping is a channel fault only when a sibling on the same node is NOT
  clipping in the window (overdriven capsule, stuck rail): that channel is
  excluded. When every channel of a node clips, the source is just loud and
  close (the 1 m end of the range); clipped onsets still time consistently
  across the array, so dropping them all would only push close-range solves
  down a tier. Clipping is measured on the raw decoded samples at ingest,
  before preprocessing gain/filters move full scale.
- No floor yet (cold start, just after a node reset, replays that write the
  buffer directly): only the legacy bar applies, exactly as before.

The floor follows each channel's ingest frame RMS in dB with the asymmetric
one-pole of ``ingest_relative_trigger.py`` (fast fall into quiet gaps, slow
rise), per sensor instead of per node. O(1) per channel per frame; the level
measurement is one numpy pass over the frame, run in the ingest's existing
worker thread. The Rust sidecar has no per-sensor selection at all (it solves
every covered sensor), so this has no sidecar twin.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# Not ingest_relative_trigger's peak_short_block_rms: that module imports
# minimappr.config, which imports this one (via sensor_participation_settings).
from minimappr.core.short_block_excess_decision import level_db, one_pole_smoothing, rms_from_db

# Least-recently-heard sensor states are evicted beyond this (memory bound only;
# far above any real deployment's sensor count).
MAX_TRACKED_SENSOR_LEVELS = 4096


@dataclass(frozen=True, slots=True)
class SensorParticipationConfig:
    """Settings: ``localization_sensor_*`` (core/sensor_participation_settings.py)."""

    own_floor_gate_enabled: bool
    event_snr_db: float
    event_block_seconds: float
    noise_floor_rise_seconds: float
    noise_floor_fall_seconds: float
    noise_floor_warmup_seconds: float
    noise_floor_minimum_rms: float
    clipping_full_scale_fraction: float
    clipping_sample_fraction: float


@dataclass(frozen=True, slots=True)
class FrameChannelLevels:
    """One ingest frame, per channel: processed RMS and the raw clipped-sample fraction."""

    processed_rms: tuple[float, ...]
    raw_clipped_sample_fraction: tuple[float, ...]


def measure_frame_channel_levels(
    raw_channels_first: np.ndarray,
    processed_channels_first: np.ndarray,
    clipping_full_scale_fraction: float,
) -> FrameChannelLevels:
    """Per-channel levels of one frame. RMS is read on the processed samples
    (the domain the solve windows are buffered in); clipping on the raw decoded
    samples, whose full scale is +-1 regardless of preprocessing gain."""
    if processed_channels_first.ndim != 2 or raw_channels_first.ndim != 2:
        raise ValueError("Expected channels-first arrays")
    if processed_channels_first.shape[1] == 0:
        channel_count = processed_channels_first.shape[0]
        return FrameChannelLevels((0.0,) * channel_count, (0.0,) * channel_count)
    processed_rms = np.sqrt(np.mean(np.square(processed_channels_first, dtype=np.float64), axis=1))
    clipped_counts = np.count_nonzero(np.abs(raw_channels_first) >= clipping_full_scale_fraction, axis=1)
    clipped_fraction = clipped_counts / float(max(raw_channels_first.shape[1], 1))
    return FrameChannelLevels(
        processed_rms=tuple(float(value) for value in processed_rms),
        raw_clipped_sample_fraction=tuple(float(value) for value in clipped_fraction),
    )


def peak_block_rms(samples: np.ndarray, sample_rate_hz: float, block_seconds: float) -> float:
    """Loudest non-overlapping ``block_seconds`` block RMS of one channel (a
    remainder is covered by one tail block ending at the last sample, so every
    block has full length); a window no longer than a block yields its RMS."""
    squared = np.square(np.asarray(samples, dtype=np.float64))
    sample_count = squared.size
    if sample_count == 0:
        return 0.0
    # floor(x + 0.5): the same block length ingest_relative_trigger.short_block_samples yields.
    block_samples = max(1, int(math.floor(block_seconds * sample_rate_hz + 0.5)))
    if block_samples >= sample_count:
        return math.sqrt(float(squared.mean()))
    full_block_count = sample_count // block_samples
    peak_mean_square = float(squared[: full_block_count * block_samples].reshape(full_block_count, block_samples).mean(axis=1).max())
    if sample_count % block_samples:
        peak_mean_square = max(peak_mean_square, float(squared[sample_count - block_samples :].mean()))
    return math.sqrt(peak_mean_square)


@dataclass(slots=True)
class _SensorLevelState:
    floor_db: float
    observed_seconds: float
    # Latest run of clipped frames on the buffer timeline (contiguous frames merge).
    clipped_start_ns: int | None = None
    clipped_end_ns: int | None = None


class SensorLevelTracker:
    """Per-sensor noise floor and recent clipping, fed once per ingest frame."""

    def __init__(self, config: SensorParticipationConfig) -> None:
        self._config = config
        self._state_by_sensor: OrderedDict[str, _SensorLevelState] = OrderedDict()

    @property
    def config(self) -> SensorParticipationConfig:
        return self._config

    def tracked_sensor_count(self) -> int:
        return len(self._state_by_sensor)

    def forget_sensors(self, sensor_ids: Iterable[str]) -> None:
        """Drop the sensors' state (node reboot or stream gap: gains may have changed)."""
        for sensor_id in sensor_ids:
            self._state_by_sensor.pop(sensor_id, None)

    def observe_frame(
        self,
        *,
        sensor_ids: Sequence[str],
        channel_levels: FrameChannelLevels,
        frame_seconds: float,
        frame_end_ns: int | None,
    ) -> None:
        """Fold one frame into each channel's floor and clipping record.

        ``frame_end_ns`` is the frame's end on the buffer timeline (the one
        solve windows are cut on); None records levels but cannot place a clip.
        """
        if not math.isfinite(frame_seconds) or frame_seconds <= 0.0:
            return
        config = self._config
        frame_duration_ns = int(round(frame_seconds * 1_000_000_000))
        for channel_index, sensor_id in enumerate(sensor_ids):
            if channel_index >= len(channel_levels.processed_rms):
                break
            channel_rms = channel_levels.processed_rms[channel_index]
            state = self._state_by_sensor.get(sensor_id)
            # Digital silence (a dropout, a zero-filled frame) is not ambience:
            # letting it pull the floor down would make the next noise-only
            # frames read as a large "event" for a full rise time.
            if math.isfinite(channel_rms) and channel_rms > config.noise_floor_minimum_rms:
                frame_level_db = level_db(channel_rms, config.noise_floor_minimum_rms)
                if state is None:
                    state = _SensorLevelState(floor_db=frame_level_db, observed_seconds=frame_seconds)
                    self._state_by_sensor[sensor_id] = state
                    if len(self._state_by_sensor) > MAX_TRACKED_SENSOR_LEVELS:
                        self._state_by_sensor.popitem(last=False)
                else:
                    excess_db = frame_level_db - state.floor_db
                    time_constant_seconds = (
                        config.noise_floor_fall_seconds if excess_db < 0.0 else config.noise_floor_rise_seconds
                    )
                    state.floor_db += one_pole_smoothing(frame_seconds, time_constant_seconds) * excess_db
                    state.observed_seconds += frame_seconds
                    self._state_by_sensor.move_to_end(sensor_id)
            if state is None or frame_end_ns is None:
                continue
            if channel_levels.raw_clipped_sample_fraction[channel_index] >= config.clipping_sample_fraction:
                frame_start_ns = frame_end_ns - frame_duration_ns
                if state.clipped_end_ns is not None and frame_start_ns <= state.clipped_end_ns + frame_duration_ns:
                    state.clipped_end_ns = max(state.clipped_end_ns, frame_end_ns)
                else:
                    state.clipped_start_ns = frame_start_ns
                    state.clipped_end_ns = frame_end_ns

    def floor_rms(self, sensor_id: str) -> float | None:
        """The channel's floor, or None until it has ``noise_floor_warmup_seconds`` of frames."""
        state = self._state_by_sensor.get(sensor_id)
        if state is None or state.observed_seconds < self._config.noise_floor_warmup_seconds:
            return None
        return rms_from_db(state.floor_db)

    def clipped_within(self, sensor_id: str, start_ns: int, end_ns: int) -> bool:
        """True when the channel's latest clipped run overlaps ``[start_ns, end_ns]``."""
        state = self._state_by_sensor.get(sensor_id)
        if state is None or state.clipped_start_ns is None or state.clipped_end_ns is None:
            return False
        return state.clipped_start_ns <= end_ns and state.clipped_end_ns >= start_ns


@dataclass(frozen=True, slots=True)
class SensorParticipationDecision:
    selected_ids: list[str]
    # Kept only because they stood over their own floor (the legacy bar dropped them).
    own_floor_admitted_ids: tuple[str, ...]
    # Clipping while a sibling on the same node was not.
    clipping_excluded_ids: tuple[str, ...]
    # Event SNR over the channel's own floor, for sensors with a warmed floor.
    event_snr_db_by_sensor: dict[str, float]


def select_participating_sensors(
    *,
    energies: Mapping[str, float],
    windows: Mapping[str, np.ndarray],
    sample_rate_hz: int,
    absolute_threshold_rms: float,
    level_tracker: SensorLevelTracker | None,
    sensor_node_ids: Mapping[str, str],
    window_start_ns: int,
    window_end_ns: int,
) -> SensorParticipationDecision:
    """Sensors kept for the solve, in ``energies`` order.

    Without a tracker (gate disabled) this is exactly the legacy bar.
    """
    legacy_selected = {sensor_id for sensor_id, energy in energies.items() if energy > absolute_threshold_rms}
    if level_tracker is None:
        return SensorParticipationDecision(
            selected_ids=[sensor_id for sensor_id in energies if sensor_id in legacy_selected],
            own_floor_admitted_ids=(),
            clipping_excluded_ids=(),
            event_snr_db_by_sensor={},
        )
    config = level_tracker.config
    event_snr_db_by_sensor: dict[str, float] = {}
    own_floor_admitted: set[str] = set()
    for sensor_id in energies:
        floor_rms = level_tracker.floor_rms(sensor_id)
        window = windows.get(sensor_id)
        if floor_rms is None or window is None or window.size == 0:
            continue
        event_rms = peak_block_rms(window, float(sample_rate_hz), config.event_block_seconds)
        event_snr_db = level_db(event_rms, config.noise_floor_minimum_rms) - level_db(
            floor_rms, config.noise_floor_minimum_rms
        )
        event_snr_db_by_sensor[sensor_id] = event_snr_db
        if event_rms > config.noise_floor_minimum_rms and event_snr_db >= config.event_snr_db:
            own_floor_admitted.add(sensor_id)
    clipping_excluded = _clipping_fault_sensor_ids(
        sensor_ids=list(energies),
        level_tracker=level_tracker,
        sensor_node_ids=sensor_node_ids,
        window_start_ns=window_start_ns,
        window_end_ns=window_end_ns,
    )
    selected_ids = [
        sensor_id
        for sensor_id in energies
        if (sensor_id in legacy_selected or sensor_id in own_floor_admitted) and sensor_id not in clipping_excluded
    ]
    return SensorParticipationDecision(
        selected_ids=selected_ids,
        own_floor_admitted_ids=tuple(
            sensor_id for sensor_id in selected_ids if sensor_id in own_floor_admitted and sensor_id not in legacy_selected
        ),
        clipping_excluded_ids=tuple(
            sensor_id
            for sensor_id in energies
            if sensor_id in clipping_excluded and (sensor_id in legacy_selected or sensor_id in own_floor_admitted)
        ),
        event_snr_db_by_sensor=event_snr_db_by_sensor,
    )


def _clipping_fault_sensor_ids(
    *,
    sensor_ids: list[str],
    level_tracker: SensorLevelTracker,
    sensor_node_ids: Mapping[str, str],
    window_start_ns: int,
    window_end_ns: int,
) -> set[str]:
    """Clipping sensors with an unclipped sibling on the same node (see module doc).
    A sensor with no known node has no sibling to compare with and is never judged."""
    sensors_by_node: dict[str, list[str]] = {}
    for sensor_id in sensor_ids:
        node_id = sensor_node_ids.get(sensor_id)
        if node_id is not None:
            sensors_by_node.setdefault(node_id, []).append(sensor_id)
    excluded: set[str] = set()
    for node_sensor_ids in sensors_by_node.values():
        clipped = {
            sensor_id
            for sensor_id in node_sensor_ids
            if level_tracker.clipped_within(sensor_id, window_start_ns, window_end_ns)
        }
        if clipped and len(clipped) < len(node_sensor_ids):
            excluded |= clipped
    return excluded


__all__ = [
    "MAX_TRACKED_SENSOR_LEVELS",
    "FrameChannelLevels",
    "SensorLevelTracker",
    "SensorParticipationConfig",
    "SensorParticipationDecision",
    "measure_frame_channel_levels",
    "peak_block_rms",
    "select_participating_sensors",
]
