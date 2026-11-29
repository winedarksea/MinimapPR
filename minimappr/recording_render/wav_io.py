"""PCM16 WAV read/write helpers for render intermediates and artifacts."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from minimappr.utils.pcm_sample_codec import listening_pcm16le_bytes


def _write_wav(path: Path, channels_first: NDArray, sample_rate_hz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(int(channels_first.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(sample_rate_hz))
        w.writeframes(listening_pcm16le_bytes(channels_first))


def _write_wav_mono(path: Path, samples: NDArray, sample_rate_hz: int) -> None:
    _write_wav(path, samples[np.newaxis, :], sample_rate_hz)


def _read_wav_channels(
    path: Path,
    *,
    expected_channels: int | None = None,
) -> tuple[NDArray[np.float32], int]:
    with wave.open(str(path), "rb") as wav_file:
        channel_count = int(wav_file.getnchannels())
        sample_width = int(wav_file.getsampwidth())
        sample_rate_hz = int(wav_file.getframerate())
        frame_count = int(wav_file.getnframes())
        raw = wav_file.readframes(frame_count)

    if expected_channels is not None and channel_count != expected_channels:
        raise ValueError(
            f"{path} has {channel_count} channels, expected {expected_channels}"
        )
    if sample_width != 2:
        raise ValueError(f"{path} must be 16-bit PCM, got {sample_width * 8} bits")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if data.size % channel_count != 0:
        raise ValueError(f"{path} sample count is not divisible by channel count")
    return data.reshape(-1, channel_count).T.astype(np.float32), sample_rate_hz
