"""Do a node's microphones hear the same sound?

Self-noise and rain clicks are independent per microphone; a real sound
reaches all of them within the array's travel time. The score of a microphone
pair is the peak of its normalized cross-correlation over the lags the pair's
spacing allows, per band, on one ~80 ms window. A node's band score is the
weakest pair of its best three microphones (its best pair with fewer than four
live ones), so one dead or noisy microphone does not block a node. Two
microphones are not compared: with one pair, echo hides too many real calls.

Any band may pass, each against its own threshold: a narrow band has fewer
independent samples in the window, so its noise score is higher. Thresholds
are the measured noise maximum plus a margin, per lag class because a wide
array searches more lags (``scripts/measure_cross_channel_similarity_noise.py``
and ``docs/faint_call_admission_results.md``).

Same arithmetic as ``minimappr-core/src/stage1/cross_channel_similarity.rs``
(``tests/fixtures/cross_channel_similarity_parity_cases.json``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

SIMILARITY_WINDOW_SECONDS = 0.080
# Slower than any outdoor air, so cold never makes the true lag fall outside the search.
SLOWEST_SOUND_SPEED_MPS = 300.0
# About 8 cm: keeps a small array usable when its entered offsets are a little wrong or missing.
MINIMUM_PAIR_LAG_SECONDS = 0.00025
# Fades the window ends so out-of-band energy does not leak into a band.
EDGE_TAPER_SECONDS = 0.001
# Digital silence (-100 dBFS, as ``trigger_noise_floor_minimum_rms``): a channel
# at or under it is dead. A PCM16 step (3.1e-5) would be too high, a quiet
# site's microphones sit at 2.5e-5. Absolute, so that one very loud faulty
# microphone cannot make the healthy ones look dead.
DEAD_CHANNEL_MAXIMUM_RMS = 1.0e-5
MINIMUM_COMPARED_CHANNELS = 3
# Finds the loudest part of a long frame; a chip spans at least two.
LOUDEST_PART_BLOCK_SECONDS = 0.005
# Pairs grow with the square of the channel count; eight microphones are enough to agree.
MAX_COMPARED_CHANNELS = 8
# From this many live microphones on, three must agree; below it, two.
THREE_CHANNEL_AGREEMENT_MIN_CHANNELS = 4
# Correlation lag step: at least this many points per cycle of the band's top frequency.
LAG_POINTS_PER_CYCLE = 4
MAX_NYQUIST_FRACTION = 0.95
# Upper pair lag of each threshold column; a wider array uses the last one.
LAG_CLASS_MAX_SECONDS = (0.0005, 0.004, 0.020)


@dataclass(frozen=True, slots=True)
class SimilarityBand:
    name: str
    low_hz: float
    high_hz: float
    # Per agreement class, one threshold per ``LAG_CLASS_MAX_SECONDS`` entry:
    # two of two or three live microphones, three of four, three of five to eight.
    two_agree_thresholds: tuple[float, float, float]
    three_of_four_thresholds: tuple[float, float, float]
    three_of_many_thresholds: tuple[float, float, float]

    def threshold(self, live_channel_count: int, lag_class: int) -> float:
        if live_channel_count < THREE_CHANNEL_AGREEMENT_MIN_CHANNELS:
            return self.two_agree_thresholds[lag_class]
        if live_channel_count == THREE_CHANNEL_AGREEMENT_MIN_CHANNELS:
            return self.three_of_four_thresholds[lag_class]
        return self.three_of_many_thresholds[lag_class]


SIMILARITY_BANDS = (
    SimilarityBand("low", 100.0, 500.0, (0.90, 0.95, 0.97), (0.62, 0.77, 0.90), (0.80, 0.85, 0.90)),
    SimilarityBand("high", 1000.0, 8000.0, (0.48, 0.56, 0.62), (0.28, 0.32, 0.43), (0.33, 0.38, 0.45)),
    SimilarityBand("wide", 100.0, 16000.0, (0.36, 0.40, 0.48), (0.20, 0.23, 0.28), (0.25, 0.28, 0.32)),
)


@dataclass(frozen=True, slots=True)
class SimilarityDecision:
    # Also true for fewer than ``MINIMUM_COMPARED_CHANNELS`` channels (not
    # compared). False when a larger node has fewer than two live ones: a lone
    # channel is no agreement, and a fault looks just like it.
    same_sound: bool
    live_channel_count: int
    # Per ``SIMILARITY_BANDS``; None for a band above the sample rate's reach.
    band_scores: tuple[float | None, ...]
    band_thresholds: tuple[float, ...]


def pair_max_lag_seconds(sensor_offsets_m: np.ndarray) -> np.ndarray:
    """Channel x channel longest possible arrival difference."""
    offsets = np.asarray(sensor_offsets_m, dtype=np.float64)
    distances_m = np.linalg.norm(offsets[:, None, :] - offsets[None, :, :], axis=2)
    return np.maximum(distances_m / SLOWEST_SOUND_SPEED_MPS, MINIMUM_PAIR_LAG_SECONDS)


def live_channel_indices(channels_first: np.ndarray) -> np.ndarray:
    """Channels above digital silence once their mean is removed."""
    rms = np.std(channels_first, axis=1, dtype=np.float64)
    return np.flatnonzero(rms > DEAD_CHANNEL_MAXIMUM_RMS)


def similarity_window_bounds(
    audio: np.ndarray, sample_rate_hz: float, loud_start: int, loud_end: int, hold_seconds: float
) -> tuple[int, int]:
    """Sample range of ``audio`` to score for the loud frame ``loud_start:loud_end``.

    ``hold_seconds``: how long its sound may take to cross the array; nothing
    later is scored, it cannot be this frame's sound. A frame that fits is
    scored whole, with the audio before it. In a longer one the
    window keeps its length and goes to the loudest part: grown to the frame,
    it would bury a short call in noise, and trying several would give noise
    more chances. "Loudest" follows the median live channel, each at its
    highest within the crossing time, so a click on one microphone does not
    attract the window.
    """
    sample_count = audio.shape[1]
    shortest = _round_half_up(SIMILARITY_WINDOW_SECONDS * sample_rate_hz)
    hold = _round_half_up(hold_seconds * sample_rate_hz)
    frame_and_hold = loud_end - loud_start + hold
    window = min(max(shortest, frame_and_hold), shortest + hold)
    heard_everywhere = min(sample_count, loud_end + hold)
    if frame_and_hold <= window:
        return max(0, heard_everywhere - window), heard_everywhere
    searched = np.asarray(audio[:, loud_start:heard_everywhere], dtype=np.float64)
    live = live_channel_indices(searched)
    if live.size:
        searched = searched[live]
    searched = searched - searched.mean(axis=1, keepdims=True)
    block = max(1, _round_half_up(LOUDEST_PART_BLOCK_SECONDS * sample_rate_hz))
    energy = np.add.reduceat(np.square(searched), np.arange(0, searched.shape[1], block), axis=1)
    crossing_blocks = math.ceil(hold / block)
    if crossing_blocks:
        padded = np.pad(energy, ((0, 0), (0, crossing_blocks)))
        energy = np.lib.stride_tricks.sliding_window_view(padded, crossing_blocks + 1, axis=1).max(axis=2)
    middle_channel = (energy.shape[0] - 1) // 2
    loudest_block = int(np.argmax(np.partition(energy, middle_channel, axis=0)[middle_channel]))
    centre = loud_start + loudest_block * block + (crossing_blocks + 1) * block // 2
    start = max(0, min(centre - window // 2, heard_everywhere - window))
    return start, min(heard_everywhere, start + window)


def decide_same_sound(
    window: np.ndarray, sample_rate_hz: float, max_lag_seconds_by_pair: np.ndarray
) -> SimilarityDecision:
    """``window``: channels-first audio (``similarity_window_bounds``). O(pairs x
    N log N): call it off the event loop, and only for frames that would trigger."""
    not_scored = (None,) * len(SIMILARITY_BANDS), (1.0,) * len(SIMILARITY_BANDS)
    if window.shape[0] < MINIMUM_COMPARED_CHANNELS:
        return SimilarityDecision(True, window.shape[0], *not_scored)
    centred = np.asarray(window, dtype=np.float64)
    centred = centred - centred.mean(axis=1, keepdims=True)
    live = live_channel_indices(centred)[:MAX_COMPARED_CHANNELS]
    if live.size < 2:
        return SimilarityDecision(False, int(live.size), *not_scored)
    first, second = np.triu_indices(live.size, 1)
    pair_lags_seconds = max_lag_seconds_by_pair[live[first], live[second]]
    longest_lag_seconds = float(pair_lags_seconds.max())
    sample_count = centred.shape[1]
    fft_size = _next_power_of_two(sample_count + math.ceil(longest_lag_seconds * sample_rate_hz))
    spectra = np.fft.rfft(centred[live] * _edge_taper(sample_count, sample_rate_hz), fft_size, axis=1)
    three_must_agree = live.size >= THREE_CHANNEL_AGREEMENT_MIN_CHANNELS
    lag_class = _lag_class(longest_lag_seconds)
    scores: list[float | None] = []
    thresholds: list[float] = []
    for band in SIMILARITY_BANDS:
        thresholds.append(band.threshold(int(live.size), lag_class))
        pair_scores = _pair_scores(spectra, first, second, pair_lags_seconds, band, sample_rate_hz, fft_size)
        if pair_scores is None:
            scores.append(None)
        elif three_must_agree:
            scores.append(float(pair_scores[_triple_pair_indices(live.size)].min(axis=1).max()))
        else:
            scores.append(float(pair_scores.max()))
    same_sound = any(score is not None and score >= threshold for score, threshold in zip(scores, thresholds))
    return SimilarityDecision(same_sound, int(live.size), tuple(scores), tuple(thresholds))


def _pair_scores(
    spectra: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    pair_lags_seconds: np.ndarray,
    band: SimilarityBand,
    sample_rate_hz: float,
    fft_size: int,
) -> np.ndarray | None:
    bins_per_hz = fft_size / sample_rate_hz
    high_hz = min(band.high_hz, 0.5 * MAX_NYQUIST_FRACTION * sample_rate_hz)
    first_bin, last_bin = math.ceil(band.low_hz * bins_per_hz), math.floor(high_hz * bins_per_hz)
    if last_bin <= first_bin:
        return None
    in_band = spectra[:, first_bin : last_bin + 1]
    amplitude = np.sqrt(np.sum(np.abs(in_band) ** 2, axis=1))
    # Only as many correlation points as the band needs, not the whole FFT size.
    lag_count = _next_power_of_two(LAG_POINTS_PER_CYCLE * last_bin)
    lag_rate_hz = lag_count / bins_per_hz
    cross = np.zeros((first.size, lag_count // 2 + 1), dtype=np.complex128)
    scale = amplitude[first] * amplitude[second]
    cross[:, first_bin : last_bin + 1] = in_band[first] * in_band[second].conj() / np.where(scale > 0.0, scale, np.inf)[:, None]
    correlation = np.fft.irfft(cross, lag_count, axis=1) * (0.5 * lag_count)
    lag_limits = np.minimum(np.ceil(pair_lags_seconds * lag_rate_hz).astype(np.int64), lag_count // 2 - 1)
    lags = np.arange(-int(lag_limits.max()), int(lag_limits.max()) + 1)
    searched = np.abs(lags)[None, :] <= lag_limits[:, None]
    return np.where(searched, correlation[:, lags], -1.0).max(axis=1)


def _lag_class(longest_lag_seconds: float) -> int:
    for index, limit_seconds in enumerate(LAG_CLASS_MAX_SECONDS):
        if longest_lag_seconds <= limit_seconds:
            return index
    return len(LAG_CLASS_MAX_SECONDS) - 1


def _round_half_up(value: float) -> int:
    # Not round(): Python rounds half to even, Rust half away from zero.
    return math.floor(value + 0.5)


def _next_power_of_two(value: int) -> int:
    return 1 << max(0, (value - 1).bit_length())


@functools.lru_cache(maxsize=32)
def _edge_taper(sample_count: int, sample_rate_hz: float) -> np.ndarray:
    edge = min(sample_count // 2, max(1, int(EDGE_TAPER_SECONDS * sample_rate_hz)))
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(edge) + 0.5) / edge)
    taper = np.ones(sample_count)
    taper[:edge] = ramp
    taper[sample_count - edge :] = ramp[::-1]
    return taper


@functools.lru_cache(maxsize=MAX_COMPARED_CHANNELS)
def _triple_pair_indices(channel_count: int) -> np.ndarray:
    """Rows of the three pair indices (``triu_indices`` order) of every channel triple."""
    pair_index = {pair: index for index, pair in enumerate(combinations(range(channel_count), 2))}
    return np.array(
        [[pair_index[a, b], pair_index[a, c], pair_index[b, c]] for a, b, c in combinations(range(channel_count), 3)]
    )
