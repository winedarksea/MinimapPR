"""First-order ambisonic encoding and offline soundscape rendering (``/soundscape``).

Emits and consumes AmbiX first order: ACN order ``[W, Y, Z, X]``, SN3D (W = 1 for a unit
plane wave), via ``spatial_audio.ambisonic_convention`` (the repo-wide convention). The
listener frame is the site ENU frame translated to the listener (+X east = front,
+Y north = left, +Z up); no listener orientation is applied.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.spatial_audio.ambisonic_convention import (
    ambisonic_encoding_gains_for_direction_vector,
    ambisonic_channel_count_for_order,
    ambix_first_order_to_fuma,
)


EPSILON = 1e-12
FIRST_ORDER = 1
FOA_CHANNELS = ambisonic_channel_count_for_order(FIRST_ORDER)
# A source this close to the listener has no direction: it is encoded omni (W only),
# which is what a source at the listening position physically sounds like.
DIRECTIONLESS_SOURCE_DISTANCE_M = 1e-9
ENCODE_PEAK_TARGET = 0.98


@dataclass(slots=True)
class SpatialSourceFrame:
    samples: np.ndarray
    position_m: tuple[float, float, float]
    label: str | None = None
    gain: float = 1.0
    source_id: str | None = None


@dataclass(slots=True)
class AmbisonicSpatialEncoder:
    distance_reference_m: float = 1.0
    min_distance_m: float = 0.35
    max_distance_gain: float = 1.0

    def encode_sources(
        self,
        sources: list[SpatialSourceFrame],
        *,
        listener_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        if not sources:
            return np.zeros((FOA_CHANNELS, 0), dtype=np.float32)

        max_len = max(int(source.samples.size) for source in sources)
        bformat = np.zeros((FOA_CHANNELS, max_len), dtype=np.float64)
        listener = np.asarray(listener_position_m, dtype=np.float64)

        for source in sources:
            if source.samples.size == 0:
                continue
            padded = np.zeros(max_len, dtype=np.float64)
            padded[: source.samples.size] = np.asarray(source.samples, dtype=np.float64)

            relative = np.asarray(source.position_m, dtype=np.float64) - listener
            distance = float(np.linalg.norm(relative))
            if distance <= DIRECTIONLESS_SOURCE_DISTANCE_M:
                acn_gains = np.zeros(FOA_CHANNELS, dtype=np.float64)
                acn_gains[0] = 1.0
            else:
                acn_gains = ambisonic_encoding_gains_for_direction_vector(relative, FIRST_ORDER)

            distance_gain = min(
                self.max_distance_gain,
                self.distance_reference_m / max(distance, self.min_distance_m),
            )
            source_gain = float(source.gain) * distance_gain

            bformat += (source_gain * acn_gains)[:, np.newaxis] * padded[np.newaxis, :]

        return _scale_for_encode(bformat)


def foa_to_5_1(foa_channels_first: np.ndarray) -> np.ndarray:
    """AmbiX first-order bed ``[W, Y, Z, X]`` (SN3D) -> 5.1 ``[L, R, C, LFE, Ls, Rs]``.

    The decode coefficients were tuned on FuMa W (-3 dB), so the bed is converted to FuMa
    first; a given sound field decodes exactly as before the AmbiX switch.
    """
    if foa_channels_first.ndim != 2 or foa_channels_first.shape[0] != FOA_CHANNELS:
        raise ValueError("Expected AmbiX first-order channels-first array with shape (4, n)")
    w, x, y, _z = ambix_first_order_to_fuma(foa_channels_first)
    left = (0.707 * w) + (0.45 * x) + (0.45 * y)
    right = (0.707 * w) + (0.45 * x) - (0.45 * y)
    center = (0.707 * w) + (0.55 * x)
    lfe = np.zeros_like(w)
    surround_left = (0.707 * w) - (0.35 * x) + (0.55 * y)
    surround_right = (0.707 * w) - (0.35 * x) - (0.55 * y)
    out = np.vstack([left, right, center, lfe, surround_left, surround_right])
    return _scale_for_encode(out)


def _scale_for_encode(channels_first: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(channels_first))) if channels_first.size else 0.0
    if peak <= ENCODE_PEAK_TARGET or peak <= EPSILON:
        return channels_first.astype(np.float32, copy=False)
    return (channels_first.astype(np.float64) * (ENCODE_PEAK_TARGET / peak)).astype(np.float32)


def write_wav_multichannel(path: Path, channels_first: np.ndarray, sample_rate_hz: int) -> None:
    if channels_first.ndim != 2:
        raise ValueError("Expected channels-first audio data")
    path.parent.mkdir(parents=True, exist_ok=True)
    interleaved = np.clip(channels_first.T, -1.0, 1.0)
    pcm = (interleaved * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(int(channels_first.shape[0]))
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate_hz))
        wav.writeframes(pcm.tobytes())


def wav_multichannel_bytes(channels_first: np.ndarray, sample_rate_hz: int) -> bytes:
    if channels_first.ndim != 2:
        raise ValueError("Expected channels-first audio data")
    interleaved = np.clip(channels_first.T, -1.0, 1.0)
    pcm = (interleaved * 32767.0).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(int(channels_first.shape[0]))
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate_hz))
        wav.writeframes(pcm.tobytes())
    return out.getvalue()


@dataclass(slots=True)
class SoundscapeRenderResult:
    bformat: np.ndarray
    rendered_sources: int
    suppressed_sources: int


@dataclass(slots=True)
class SoundscapeRenderer:
    encoder: AmbisonicSpatialEncoder
    suppress_labels: set[str] | None = None

    def render(
        self,
        sources: list[SpatialSourceFrame],
        *,
        listener_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        suppress_labels: set[str] | None = None,
    ) -> SoundscapeRenderResult:
        configured = {label.strip().lower() for label in (self.suppress_labels or set())}
        extra = {label.strip().lower() for label in (suppress_labels or set())}
        blocked = configured.union(extra)

        kept: list[SpatialSourceFrame] = []
        suppressed = 0
        for source in sources:
            label = (source.label or "").strip().lower()
            if label and label in blocked:
                suppressed += 1
                continue
            kept.append(source)

        encoded = self.encoder.encode_sources(kept, listener_position_m=listener_position_m)
        return SoundscapeRenderResult(
            bformat=encoded,
            rendered_sources=len(kept),
            suppressed_sources=suppressed,
        )

    def export_bformat_wav(self, path: Path, bformat: np.ndarray, sample_rate_hz: int) -> None:
        write_wav_multichannel(path=path, channels_first=bformat, sample_rate_hz=sample_rate_hz)

    def export_5_1_wav(self, path: Path, bformat: np.ndarray, sample_rate_hz: int) -> np.ndarray:
        downmix = foa_to_5_1(bformat)
        write_wav_multichannel(path=path, channels_first=downmix, sample_rate_hz=sample_rate_hz)
        return downmix
