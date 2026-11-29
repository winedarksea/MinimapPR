"""Sample-rate conversion, exact-length conform and encode headroom normalisation."""

from __future__ import annotations

from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly


def _resample(
    channels: NDArray[np.float32], from_hz: int, to_hz: int
) -> NDArray[np.float32]:
    """Polyphase resample a (C, N) or (1, N) array along axis 1."""
    if from_hz == to_hz:
        return channels
    g = gcd(to_hz, from_hz)
    up, down = to_hz // g, from_hz // g
    return resample_poly(channels, up, down, axis=1).astype(np.float32)


def _conform_channels_to_sample_count(
    channels: NDArray[np.float32],
    target_samples: int,
) -> NDArray[np.float32]:
    """Stretch/squeeze channels to exactly target_samples with polyphase resampling."""
    target_samples = max(1, int(target_samples))
    current_samples = int(channels.shape[1])
    if current_samples == target_samples:
        return channels.astype(np.float32, copy=False)
    if abs(current_samples - target_samples) <= 1:
        return _trim_or_pad_channels(channels, target_samples)

    g = gcd(current_samples, target_samples)
    up = target_samples // g
    down = current_samples // g
    conformed = resample_poly(channels, up, down, axis=1).astype(np.float32)
    return _trim_or_pad_channels(conformed, target_samples)


def _conform_mono_to_sample_count(
    mono: NDArray[np.float32],
    target_samples: int,
) -> NDArray[np.float32]:
    conformed = _conform_channels_to_sample_count(mono[np.newaxis, :], target_samples)
    return conformed[0]


def _trim_or_pad_channels(
    channels: NDArray[np.float32],
    target_samples: int,
) -> NDArray[np.float32]:
    target_samples = max(1, int(target_samples))
    current_samples = int(channels.shape[1])
    if current_samples > target_samples:
        return channels[:, :target_samples].astype(np.float32, copy=False)
    if current_samples < target_samples:
        pad = target_samples - current_samples
        return np.pad(channels, ((0, 0), (0, pad))).astype(np.float32)
    return channels.astype(np.float32, copy=False)


def _normalize_channels_for_encode(channels: NDArray[np.float32]) -> NDArray[np.float32]:
    peak = float(np.max(np.abs(channels))) if channels.size else 0.0
    if peak <= 0.98:
        return channels.astype(np.float32, copy=False)
    return (channels.astype(np.float32) * (0.98 / peak)).astype(np.float32)
