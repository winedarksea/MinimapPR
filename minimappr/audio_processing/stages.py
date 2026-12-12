"""Reusable audio-processing stages with explicit state and channel semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from minimappr.audio_processing.levels import apply_bounded_rms_gain
from minimappr.interfaces import AudioPreprocessor


def _require_mono_window(samples: np.ndarray) -> None:
    # Initial state is derived from samples[0]; a 2-D block would broadcast
    # one channel's first sample across all, so callers pass one channel.
    if np.ndim(samples) != 1:
        raise ValueError(f"process_window expects one 1-D channel, got shape {np.shape(samples)}")


def _clamp_cutoff(cutoff_hz: float, sample_rate_hz: int) -> float:
    return float(min(max(cutoff_hz, 1.0), 0.5 * sample_rate_hz * 0.95))


@lru_cache(maxsize=256)
def _cached_butterworth_sos(order: int, cutoff_hz: float, btype: str, sample_rate_hz: float) -> np.ndarray:
    # butter() costs ~100 us and ran on every window and frame; the design is a
    # pure function of its arguments. The cached array is read-only so no caller
    # (worker threads included) can corrupt it; callers filter with a copy
    # because scipy's Cython sosfilt rejects read-only coefficient buffers.
    sos = butter(order, cutoff_hz, btype=btype, fs=sample_rate_hz, output="sos")
    sos.setflags(write=False)
    return sos


@lru_cache(maxsize=256)
def _cached_bandpass_sos(order: int, low_hz: float, high_hz: float, sample_rate_hz: float) -> np.ndarray:
    # Cascaded HP+LP is the canonical Rust wire behavior, including order.
    sos = np.vstack(
        (
            _cached_butterworth_sos(order, low_hz, "highpass", sample_rate_hz),
            _cached_butterworth_sos(order, high_hz, "lowpass", sample_rate_hz),
        )
    )
    sos.setflags(write=False)
    return sos


@lru_cache(maxsize=256)
def _cached_unit_step_zi(sos_key: bytes, section_count: int) -> np.ndarray:
    zi = sosfilt_zi(np.frombuffer(sos_key, dtype=np.float64).reshape(section_count, 6))
    zi.setflags(write=False)
    return zi


def _unit_step_zi(sos: np.ndarray) -> np.ndarray:
    return _cached_unit_step_zi(np.ascontiguousarray(sos, dtype=np.float64).tobytes(), sos.shape[0])


class _StatelessStage:
    """Stages with no inter-call memory: a window is processed like any call."""

    __slots__ = ()

    def process_window(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        return self.process(samples, sample_rate_hz, node_id=node_id, channel_idx=channel_idx)


@dataclass(slots=True)
class _CausalButterworthStage(AudioPreprocessor):
    """Causal SOS filter. ``process`` streams contiguous audio per channel
    (memory carries across calls); ``process_window`` filters an isolated
    window from the steady state at its first sample, never touching memory.
    Zero memory would make sample 0 a step whose ringing is common-mode across
    sensors at lag 0, biasing GCC-PHAT toward zero delay.
    """

    order: int = 4
    _state: dict[int, np.ndarray] = field(default_factory=dict)
    _sample_rate_hz: int | None = None

    def _design_sos(self, sample_rate_hz: int) -> np.ndarray | None:
        raise NotImplementedError

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id
        # Every frame is filtered, however short: firmware cuts packets at UTC
        # second boundaries, so 1-2 sample frames are routine. Passing them raw
        # leaked the unfiltered DC offset as a 2-sample click every second.
        sos = self._design_sos(sample_rate_hz) if samples.size > 0 else None
        if sos is None:
            return samples
        if self._sample_rate_hz != sample_rate_hz:
            self.reset()
            self._sample_rate_hz = sample_rate_hz
        zi = self._state.get(channel_idx)
        expected_shape = (sos.shape[0], 2)
        if zi is None or zi.shape != expected_shape:
            zi = np.zeros(expected_shape, dtype=np.float64)
        output, final_state = sosfilt(sos, samples.astype(np.float64, copy=False), zi=zi)
        self._state[channel_idx] = final_state
        return output.astype(np.float32)

    def process_window(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, channel_idx
        _require_mono_window(samples)
        sos = self._design_sos(sample_rate_hz) if samples.size > 0 else None
        if sos is None:
            return samples
        samples64 = samples.astype(np.float64, copy=False)
        # sosfilt_zi is the unit-step steady state; scaling by x[0] is the
        # memory of a filter that had seen x[0] forever (no onset step).
        return sosfilt(sos, samples64, zi=_unit_step_zi(sos) * samples64[0])[0].astype(np.float32)

    def reset(self) -> None:
        self._state.clear()
        self._sample_rate_hz = None


@dataclass(slots=True)
class HighpassFilterStage(_CausalButterworthStage):
    cutoff_hz: float = 50.0

    def _design_sos(self, sample_rate_hz: int) -> np.ndarray | None:
        if self.cutoff_hz <= 0.0:
            return None
        cutoff = _clamp_cutoff(self.cutoff_hz, sample_rate_hz)
        return _cached_butterworth_sos(self.order, cutoff, "highpass", float(sample_rate_hz)).copy()


@dataclass(slots=True)
class LowpassFilterStage(_CausalButterworthStage):
    cutoff_hz: float = 0.0

    def _design_sos(self, sample_rate_hz: int) -> np.ndarray | None:
        if self.cutoff_hz <= 0.0:
            return None
        cutoff = _clamp_cutoff(self.cutoff_hz, sample_rate_hz)
        return _cached_butterworth_sos(self.order, cutoff, "lowpass", float(sample_rate_hz)).copy()


@dataclass(slots=True)
class BandpassFilterStage(_CausalButterworthStage):
    low_hz: float = 50.0
    high_hz: float = 8_000.0

    def _design_sos(self, sample_rate_hz: int) -> np.ndarray | None:
        low = _clamp_cutoff(self.low_hz, sample_rate_hz)
        high = _clamp_cutoff(self.high_hz, sample_rate_hz)
        if low >= high:
            return None
        return _cached_bandpass_sos(self.order, low, high, float(sample_rate_hz)).copy()


@dataclass(slots=True)
class GainStage(_StatelessStage, AudioPreprocessor):
    multiplier: float = 1.0

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, sample_rate_hz, channel_idx
        if samples.size == 0 or self.multiplier == 1.0:
            return samples
        return (samples * self.multiplier).astype(np.float32)

    def reset(self) -> None:
        return


@dataclass(slots=True)
class ChannelGainStage(_StatelessStage, AudioPreprocessor):
    multipliers_by_channel: tuple[float, ...]

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, sample_rate_hz
        if channel_idx >= len(self.multipliers_by_channel) or samples.size == 0:
            return samples
        multiplier = self.multipliers_by_channel[channel_idx]
        if multiplier == 1.0:
            return samples
        return (samples * multiplier).astype(np.float32)

    def reset(self) -> None:
        return


@dataclass(slots=True)
class DCBlockStage(AudioPreprocessor):
    """Stateful one-pole 5 Hz DC blocker, matching the Rust sidecar."""

    cutoff_hz: float = 5.0
    _previous_input: dict[int, float] = field(default_factory=dict)
    _previous_output: dict[int, float] = field(default_factory=dict)

    def _run(self, samples, sample_rate_hz, previous_input, previous_output):
        alpha = float(np.exp(-2.0 * np.pi * self.cutoff_hz / max(sample_rate_hz, 1)))
        output = np.empty_like(samples, dtype=np.float32)
        for index, raw_value in enumerate(samples):
            value = float(raw_value)
            filtered = value - previous_input + alpha * previous_output
            output[index] = filtered
            previous_input, previous_output = value, filtered
        return output, previous_input, previous_output

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id
        if samples.size == 0:
            return samples
        output, previous_input, previous_output = self._run(
            samples,
            sample_rate_hz,
            self._previous_input.get(channel_idx, 0.0),
            self._previous_output.get(channel_idx, 0.0),
        )
        self._previous_input[channel_idx] = previous_input
        self._previous_output[channel_idx] = previous_output
        return output

    def process_window(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, channel_idx
        _require_mono_window(samples)
        if samples.size == 0:
            return samples
        # Steady state for a constant x[0] input (output already settled to 0),
        # for the same no-onset-step reason as the Butterworth window path.
        return self._run(samples, sample_rate_hz, float(samples[0]), 0.0)[0]

    def reset(self) -> None:
        self._previous_input.clear()
        self._previous_output.clear()


@dataclass(slots=True)
class MeanCenterStage(_StatelessStage, AudioPreprocessor):
    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, sample_rate_hz, channel_idx
        if samples.size == 0:
            return samples
        return (samples.astype(np.float32, copy=False) - np.mean(samples, dtype=np.float32)).astype(np.float32)

    def reset(self) -> None:
        return


class _DCRemovalCompatibilityMeta(type(MeanCenterStage)):
    def __instancecheck__(cls, instance):
        return isinstance(instance, (MeanCenterStage, DCBlockStage))


class DCRemovalStage(MeanCenterStage, metaclass=_DCRemovalCompatibilityMeta):
    """Backward-compatible window mean removal; use ``dc_block`` at ingest."""


@dataclass(slots=True)
class BoundedRmsGainStage(_StatelessStage, AudioPreprocessor):
    target_rms_dbfs: float
    max_gain_db: float
    peak_ceiling_dbfs: float = -1.0
    boost_only: bool = True

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, sample_rate_hz, channel_idx
        output, _ = apply_bounded_rms_gain(
            samples,
            target_rms=10.0 ** (self.target_rms_dbfs / 20.0),
            max_gain=10.0 ** (self.max_gain_db / 20.0),
            peak_ceiling=10.0 ** (self.peak_ceiling_dbfs / 20.0),
            boost_only=self.boost_only,
        )
        return output

    def reset(self) -> None:
        return


@dataclass(slots=True)
class NormalizationStage(_StatelessStage, AudioPreprocessor):
    target_level: float = 1.0
    mode: str = "peak"

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, sample_rate_hz, channel_idx
        if samples.size == 0:
            return samples
        current = (
            float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            if self.mode == "rms"
            else float(np.max(np.abs(samples)))
        )
        return samples if current < 1e-12 else (samples * self.target_level / current).astype(np.float32)

    def reset(self) -> None:
        return


@dataclass(slots=True)
class SpectralGateStage(_StatelessStage, AudioPreprocessor):
    threshold_factor: float = 1.5
    block_size: int = 1024
    min_gain: float = 0.08

    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del node_id, sample_rate_hz, channel_idx
        if samples.size < 16:
            return samples
        spectrum = np.fft.rfft(np.asarray(samples, dtype=np.float64))
        magnitude = np.abs(spectrum)
        floor = self.threshold_factor * float(np.median(magnitude))
        if floor < 1e-12:
            return samples
        gain = np.maximum(magnitude**2 / (magnitude**2 + floor**2), self.min_gain)
        return np.fft.irfft(spectrum * gain, n=samples.size).astype(np.float32)

    def reset(self) -> None:
        return


@dataclass(slots=True)
class PassthroughStage(_StatelessStage, AudioPreprocessor):
    def process(self, samples, sample_rate_hz, *, node_id=None, channel_idx=0):
        del sample_rate_hz, node_id, channel_idx
        return samples

    def reset(self) -> None:
        return
