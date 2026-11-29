"""Audio utilities for decoding, analysis, and snippets."""

from __future__ import annotations

import base64
import binascii
import wave
from pathlib import Path

import numpy as np

from minimappr.utils.pcm_sample_codec import listening_pcm16le_bytes


EPSILON = 1e-12


def decode_pcm16le_b64(samples_b64: str, channels: int) -> np.ndarray:
    try:
        raw = base64.b64decode(samples_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 audio payload") from exc
    if not raw:
        raise ValueError("Decoded PCM payload is empty")
    if len(raw) % 2 != 0:
        raise ValueError("Decoded PCM payload byte length must be even for pcm16le")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if data.size % channels != 0:
        raise ValueError("Decoded PCM sample count is not divisible by channels")
    return data.reshape(-1, channels).T


def encode_pcm16le_b64(channels_first: np.ndarray) -> str:
    if channels_first.ndim != 2:
        raise ValueError("Expected channels-first array")
    interleaved = np.clip(channels_first.T, -1.0, 1.0)
    pcm = (interleaved * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(pcm).decode("ascii")


def mono_mix(channels_first: np.ndarray) -> np.ndarray:
    if channels_first.ndim != 2:
        raise ValueError("Expected channels-first array")
    return np.mean(channels_first, axis=0)


def trigger_rms(channels_first: np.ndarray) -> float:
    """Estimate trigger energy without inter-channel cancellation.

    Array microphones capture the same source with small phase offsets. Averaging
    channels before RMS can cancel narrowband content, especially birdsong, and
    hide real events from the trigger gate. Use the strongest per-channel RMS
    instead so multichannel arrays trigger on audible events the same way a
    single hot sensor would.
    """
    if channels_first.ndim != 2:
        raise ValueError("Expected channels-first array")
    if channels_first.shape[0] == 0:
        return 0.0
    return max(rms(channel) for channel in channels_first)


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)) + EPSILON))


def spectral_features(samples: np.ndarray, sample_rate_hz: int) -> dict[str, float]:
    if samples.size == 0:
        return {
            "rms": 0.0,
            "zcr": 0.0,
            "crest": 0.0,
            "centroid_hz": 0.0,
            "flatness": 0.0,
            "bandwidth_hz": 0.0,
        }

    x = samples.astype(np.float32)
    energy_rms = rms(x)
    peak = float(np.max(np.abs(x)) + EPSILON)
    crest = peak / (energy_rms + EPSILON)

    zc = np.abs(np.diff(np.signbit(x))).sum()
    zcr = float(zc / max(1, x.size - 1))

    spectrum = np.abs(np.fft.rfft(x)) + EPSILON
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate_hz)
    mag_sum = float(np.sum(spectrum))
    centroid = float(np.sum(freqs * spectrum) / mag_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum) / mag_sum))

    geometric_mean = float(np.exp(np.mean(np.log(spectrum))))
    arithmetic_mean = float(np.mean(spectrum))
    flatness = geometric_mean / (arithmetic_mean + EPSILON)

    return {
        "rms": energy_rms,
        "zcr": zcr,
        "crest": crest,
        "centroid_hz": centroid,
        "flatness": float(flatness),
        "bandwidth_hz": bandwidth,
    }


def framed_rms_db(
    samples: np.ndarray,
    sample_rate_hz: int,
    frame_ms: float = 100.0,
) -> np.ndarray:
    """Per-frame RMS in dBFS.

    Frames are non-overlapping and the trailing partial frame is dropped so every
    frame carries the same energy weight. Returns an empty array when the window
    is too short to hold a single frame.
    """
    if sample_rate_hz <= 0 or frame_ms <= 0.0 or samples.size == 0:
        return np.zeros(0, dtype=np.float32)
    frame_len = int(sample_rate_hz * frame_ms / 1000.0)
    if frame_len <= 0:
        return np.zeros(0, dtype=np.float32)
    frame_count = samples.size // frame_len
    if frame_count == 0:
        return np.zeros(0, dtype=np.float32)
    frames = samples[: frame_count * frame_len].astype(np.float32).reshape(frame_count, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return (20.0 * np.log10(frame_rms + EPSILON)).astype(np.float32)


# Fewer frames than this (~400 ms at the 100 ms default) makes the percentile
# spread meaningless, so the texture metrics fail open with ``None``.
_MIN_TEXTURE_FRAMES = 4


def energy_contrast_db(
    samples: np.ndarray,
    sample_rate_hz: int,
    frame_ms: float = 100.0,
) -> float | None:
    """Level-invariant spread between loud and typical frames (p95 - p50, dB).

    A real acoustic event punches well above its own noise floor no matter how
    faint it is overall; featureless hiss stays flat. Returns ``None`` when the
    window is too short to measure.
    """
    frames_db = framed_rms_db(samples, sample_rate_hz, frame_ms=frame_ms)
    if frames_db.size < _MIN_TEXTURE_FRAMES:
        return None
    return float(np.percentile(frames_db, 95.0) - np.percentile(frames_db, 50.0))


def framed_spectral_flatness_median(
    samples: np.ndarray,
    sample_rate_hz: int,
    frame_ms: float = 100.0,
) -> float | None:
    """Median per-frame spectral flatness (geometric / arithmetic mean).

    Complements :func:`energy_contrast_db`: a steady tonal source (a distant
    hovering drone) has little energy contrast but very low flatness, so it is
    not mistaken for noise. Returns ``None`` when the window is too short.
    """
    if sample_rate_hz <= 0 or frame_ms <= 0.0 or samples.size == 0:
        return None
    frame_len = int(sample_rate_hz * frame_ms / 1000.0)
    if frame_len <= 0:
        return None
    frame_count = samples.size // frame_len
    if frame_count < _MIN_TEXTURE_FRAMES:
        return None
    frames = samples[: frame_count * frame_len].astype(np.float32).reshape(frame_count, frame_len)
    # Hann-windowed, unlike the whole-clip `spectral_features`: rectangular
    # framing leaks a tone across neighbouring bins and inflates the flatness of
    # exactly the tonal sources this metric exists to protect.
    frames = frames * np.hanning(frame_len).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) + EPSILON
    geometric_mean = np.exp(np.mean(np.log(spectrum), axis=1))
    arithmetic_mean = np.mean(spectrum, axis=1)
    flatness = geometric_mean / (arithmetic_mean + EPSILON)
    return float(np.median(flatness))


def write_wav_mono(path: Path, samples: np.ndarray, sample_rate_hz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(listening_pcm16le_bytes(np.asarray(samples).reshape(-1)))


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        channels = int(wav.getnchannels())
        sample_width = int(wav.getsampwidth())
        sample_rate_hz = int(wav.getframerate())
        frame_count = int(wav.getnframes())
        raw = wav.readframes(frame_count)

    if channels <= 0:
        raise ValueError("WAV must have at least one channel")

    if sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if data.size % channels != 0:
        raise ValueError("WAV payload does not align to channel count")

    frames = data.reshape(-1, channels)
    mono = np.mean(frames, axis=1, dtype=np.float32)
    return mono.astype(np.float32), sample_rate_hz
