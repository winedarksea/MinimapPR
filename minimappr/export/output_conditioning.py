"""One common output gain, peak ceiling and TPDF dither for the third-order mix.

Contract (why each rule exists):

* ONE gain for bed + all objects. Per-object normalisation would change the
  bed/object balance the extractor produced, so it is never done here.
* The gain comes from the mix's integrated loudness (BS.1770-4, measured on
  ACN 0 = W, the omni pressure a listener at the array would hear; the
  directional channels carry no extra loudness) plus an operator trim.
* Peak ceiling: if the loudness gain would push any of the 16 channels' true
  peak above the ceiling, the common gain is lowered (never per channel,
  never a limiter) and the reduction is reported. Integer output then clips
  nothing; any clipped sample is still counted, never silent.
* TPDF dither (+-1 LSB) only when quantising to PCM16/PCM24 and enabled.
  Float output is written untouched by dither.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ThirdOrderMixdownConfig
from minimappr.recording_render.loudness import (
    DEFAULT_LOUDNESS_METER_CONFIG,
    LoudnessMeterConfig,
    StreamingIntegratedLoudnessMeter,
    StreamingTruePeakMeter,
)


class AmbixSampleFormat(str, Enum):
    PCM16 = "pcm16"
    PCM24 = "pcm24"
    FLOAT32 = "float32"

    @property
    def is_quantised(self) -> bool:
        return self is not AmbixSampleFormat.FLOAT32

    @property
    def bits_per_sample(self) -> int:
        return {AmbixSampleFormat.PCM16: 16, AmbixSampleFormat.PCM24: 24, AmbixSampleFormat.FLOAT32: 32}[self]

    @property
    def soundfile_subtype(self) -> str:
        return {AmbixSampleFormat.PCM16: "PCM_16", AmbixSampleFormat.PCM24: "PCM_24", AmbixSampleFormat.FLOAT32: "FLOAT"}[self]


@dataclass(frozen=True, slots=True)
class OutputConditioningConfig:
    """Mix conditioning settings.

    target_loudness_lufs / common_gain_trim_db / dither_enabled come from the C1
    ``ThirdOrderMixdownConfig`` (see :meth:`from_mixdown_config`).
    peak_ceiling_dbtp: -1 dBTP, the EBU R128 maximum true peak; it also leaves
        headroom for TPDF dither and codec overshoot.
    loudness_channel_index: ACN 0 (W).
    plain_wav_max_riff_bytes: past this the file is written as RF64 (WAV's
        32-bit size limit).
    """

    target_loudness_lufs: float = -23.0
    common_gain_trim_db: float = 0.0
    dither_enabled: bool = True
    peak_ceiling_dbtp: float = -1.0
    sample_format: AmbixSampleFormat = AmbixSampleFormat.PCM24
    loudness_channel_index: int = 0
    loudness_meter: LoudnessMeterConfig = field(default_factory=lambda: DEFAULT_LOUDNESS_METER_CONFIG)
    plain_wav_max_riff_bytes: int = 0xFFFFFFFF
    wav_header_reserve_bytes: int = 1024

    def __post_init__(self) -> None:
        for name in ("target_loudness_lufs", "common_gain_trim_db", "peak_ceiling_dbtp"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.peak_ceiling_dbtp > 0.0:
            raise ValueError("peak_ceiling_dbtp must be <= 0 dBFS (above full scale integer output clips)")

    @classmethod
    def from_mixdown_config(cls, mixdown: ThirdOrderMixdownConfig, **overrides) -> OutputConditioningConfig:
        base = cls(
            target_loudness_lufs=float(mixdown.target_loudness_lufs),
            common_gain_trim_db=float(mixdown.common_gain_db),
            dither_enabled=bool(mixdown.dither_enabled),
        )
        return replace(base, **overrides)


@dataclass(frozen=True, slots=True)
class MixMeasurement:
    integrated_loudness_lufs: float  # -inf when no block passes the BS.1770 gates
    gated_block_count: int
    true_peak_dbtp: float  # max over all channels; -inf for digital silence
    per_channel_true_peak_linear: tuple[float, ...]
    true_peak_oversampling_factor: int
    sample_count: int


@dataclass(frozen=True, slots=True)
class CommonGainDecision:
    common_gain_db: float
    loudness_gain_db: float
    trim_db: float
    ceiling_reduction_db: float
    loudness_normalisation_applied: bool
    ceiling_limited: bool
    predicted_output_loudness_lufs: float
    predicted_output_true_peak_dbtp: float
    notes: tuple[str, ...] = ()

    @property
    def common_gain_linear(self) -> float:
        return 10.0 ** (self.common_gain_db / 20.0)


@dataclass(frozen=True, slots=True)
class AmbixWavWriteReport:
    path: Path
    sample_format: AmbixSampleFormat
    container: str  # "WAV" or "RF64"
    channel_count: int
    sample_rate_hz: int
    sample_frame_count: int
    common_gain_db: float
    dither_applied: bool
    clipped_sample_count: int
    samples_beyond_full_scale: int


class ReplayableMixBlockSource(Protocol):
    """A mix that can be generated more than once (e.g. ``ThirdOrderMixdown``)."""

    @property
    def channel_count(self) -> int: ...

    @property
    def sample_rate_hz(self) -> int: ...

    @property
    def sample_count(self) -> int: ...

    def blocks(self) -> Iterator[NDArray[np.floating]]: ...


@dataclass(frozen=True, slots=True)
class ConditionedAmbixResult:
    measurement: MixMeasurement
    gain_decision: CommonGainDecision
    wav_report: AmbixWavWriteReport


def condition_mix_to_ambix_wav(
    source: ReplayableMixBlockSource,
    output_path: Path,
    config: OutputConditioningConfig,
    *,
    dither_seed: int | None = None,
) -> ConditionedAmbixResult:
    """Two passes over the mix: measure, then write with the one common gain.

    Re-generating the mix costs one more render but avoids a float intermediate
    (5.5 GB for 30 minutes of 16 channels) on a disk-constrained box.
    """
    measurement = measure_mix(
        source.blocks(), channel_count=source.channel_count, sample_rate_hz=source.sample_rate_hz, config=config
    )
    gain_decision = decide_common_gain(measurement, config)
    wav_report = write_conditioned_ambix_wav(
        source.blocks(),
        output_path,
        channel_count=source.channel_count,
        sample_rate_hz=source.sample_rate_hz,
        expected_sample_frames=source.sample_count,
        gain_decision=gain_decision,
        config=config,
        dither_seed=dither_seed,
    )
    return ConditionedAmbixResult(measurement, gain_decision, wav_report)


def measure_mix(
    blocks: Iterable[NDArray[np.floating]],
    *,
    channel_count: int,
    sample_rate_hz: int,
    config: OutputConditioningConfig,
) -> MixMeasurement:
    """Integrated loudness of ACN 0 and true peak of every channel, one pass."""
    if not 0 <= config.loudness_channel_index < channel_count:
        raise ValueError("loudness_channel_index outside the mix channels")
    loudness_meter = StreamingIntegratedLoudnessMeter(sample_rate_hz, (1.0,), config.loudness_meter)
    peak_meter = StreamingTruePeakMeter(channel_count, config.loudness_meter)
    sample_count = 0
    for block in blocks:
        index = config.loudness_channel_index
        loudness_meter.feed(block[index : index + 1])
        peak_meter.feed(block)
        sample_count += int(block.shape[1])
    loudness_lufs, gated_blocks = loudness_meter.integrated_loudness()
    return MixMeasurement(
        integrated_loudness_lufs=loudness_lufs,
        gated_block_count=gated_blocks,
        true_peak_dbtp=peak_meter.peak_dbfs(),
        per_channel_true_peak_linear=tuple(float(value) for value in peak_meter.per_channel_peak_linear()),
        true_peak_oversampling_factor=peak_meter.oversampling_factor,
        sample_count=sample_count,
    )


def decide_common_gain(measurement: MixMeasurement, config: OutputConditioningConfig) -> CommonGainDecision:
    notes: list[str] = []
    if math.isfinite(measurement.integrated_loudness_lufs):
        loudness_gain_db = config.target_loudness_lufs - measurement.integrated_loudness_lufs
        normalised = True
    else:
        loudness_gain_db = 0.0
        normalised = False
        notes.append("mix below the BS.1770 absolute gate: no loudness normalisation, trim only")
    requested_db = loudness_gain_db + config.common_gain_trim_db
    ceiling_reduction_db = 0.0
    if math.isfinite(measurement.true_peak_dbtp):
        headroom_db = config.peak_ceiling_dbtp - measurement.true_peak_dbtp
        if requested_db > headroom_db:
            ceiling_reduction_db = requested_db - headroom_db
            notes.append(
                f"common gain lowered by {ceiling_reduction_db:.2f} dB to keep true peak at "
                f"{config.peak_ceiling_dbtp:.1f} dBTP (loudness target not reached)"
            )
    if measurement.true_peak_oversampling_factor == 1:
        notes.append("peak ceiling used sample peak (true-peak oversampling disabled)")
    common_gain_db = requested_db - ceiling_reduction_db
    return CommonGainDecision(
        common_gain_db=common_gain_db,
        loudness_gain_db=loudness_gain_db,
        trim_db=config.common_gain_trim_db,
        ceiling_reduction_db=ceiling_reduction_db,
        loudness_normalisation_applied=normalised,
        ceiling_limited=ceiling_reduction_db > 0.0,
        predicted_output_loudness_lufs=measurement.integrated_loudness_lufs + common_gain_db,
        predicted_output_true_peak_dbtp=measurement.true_peak_dbtp + common_gain_db,
        notes=tuple(notes),
    )


def tpdf_dither_lsb(rng: np.random.Generator, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Triangular-PDF dither in LSB units, peak +-1 LSB (sum of two +-0.5 uniforms)."""
    # float32 draws: 24-bit LSB resolution is ample for dither and halves RNG cost.
    return rng.random(shape, dtype=np.float32).astype(np.float64) - rng.random(shape, dtype=np.float32)


def quantise_block_to_integer_codes(
    block: NDArray[np.floating],
    *,
    bits_per_sample: int,
    rng: np.random.Generator | None,
) -> tuple[NDArray[np.int32], int]:
    """Scale to ``2**(bits-1)`` full scale, add TPDF dither when ``rng`` is given, round, clip.

    Returns (codes, clipped sample count).
    """
    full_scale = float(1 << (bits_per_sample - 1))
    scaled = np.asarray(block, dtype=np.float64) * full_scale
    if rng is not None:
        scaled += tpdf_dither_lsb(rng, scaled.shape)
    codes = np.rint(scaled)
    clipped = int(np.count_nonzero((codes < -full_scale) | (codes > full_scale - 1.0)))
    return np.clip(codes, -full_scale, full_scale - 1.0).astype(np.int32), clipped


def write_conditioned_ambix_wav(
    blocks: Iterable[NDArray[np.floating]],
    output_path: Path,
    *,
    channel_count: int,
    sample_rate_hz: int,
    expected_sample_frames: int,
    gain_decision: CommonGainDecision,
    config: OutputConditioningConfig,
    dither_seed: int | None = None,
) -> AmbixWavWriteReport:
    """Apply the common gain, dither/quantise and stream the AmbiX WAV (RF64 when > 4 GiB)."""
    import soundfile  # optional at import time; required to write the AmbiX file

    sample_format = config.sample_format
    predicted_bytes = (
        expected_sample_frames * channel_count * (sample_format.bits_per_sample // 8) + config.wav_header_reserve_bytes
    )
    container = "RF64" if predicted_bytes > config.plain_wav_max_riff_bytes else "WAV"
    dither_applied = sample_format.is_quantised and config.dither_enabled
    rng = np.random.default_rng(dither_seed) if dither_applied else None
    gain = gain_decision.common_gain_linear
    clipped_total = 0
    beyond_full_scale = 0
    frames_written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with soundfile.SoundFile(
        str(output_path), mode="w", samplerate=int(sample_rate_hz), channels=int(channel_count),
        subtype=sample_format.soundfile_subtype, format=container,
    ) as sound_file:
        for block in blocks:
            if block.shape[0] != channel_count:
                raise ValueError(f"block has {block.shape[0]} channels, expected {channel_count}")
            scaled = np.asarray(block, dtype=np.float64) * gain
            beyond_full_scale += int(np.count_nonzero(np.abs(scaled) > 1.0))
            if sample_format is AmbixSampleFormat.FLOAT32:
                sound_file.write(np.ascontiguousarray(scaled.T, dtype=np.float32))
            else:
                codes, clipped = quantise_block_to_integer_codes(
                    scaled, bits_per_sample=sample_format.bits_per_sample, rng=rng
                )
                clipped_total += clipped
                sound_file.write(_codes_for_soundfile(codes.T, sample_format))
            frames_written += int(block.shape[1])
    if frames_written != expected_sample_frames:
        raise ValueError(f"wrote {frames_written} frames, expected {expected_sample_frames}")
    return AmbixWavWriteReport(
        path=output_path,
        sample_format=sample_format,
        container=container,
        channel_count=channel_count,
        sample_rate_hz=sample_rate_hz,
        sample_frame_count=frames_written,
        common_gain_db=gain_decision.common_gain_db,
        dither_applied=dither_applied,
        clipped_sample_count=clipped_total,
        samples_beyond_full_scale=beyond_full_scale,
    )


def _codes_for_soundfile(codes_frames_first: NDArray[np.int32], sample_format: AmbixSampleFormat) -> NDArray:
    # libsndfile maps int16 to 16-bit codes 1:1 and takes the top 24 bits of int32
    # for PCM_24, so 24-bit codes are shifted into the high bits (exact, no rescale).
    if sample_format is AmbixSampleFormat.PCM16:
        return np.ascontiguousarray(codes_frames_first, dtype=np.int16)
    return np.ascontiguousarray(codes_frames_first.astype(np.int32) << 8)
