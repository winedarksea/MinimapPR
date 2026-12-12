"""The vectorised zero-run collapse matches the per-sample loop it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.assembly import _collapse_long_exact_zero_runs


def _reference_collapse(signal, *, sample_rate_hz, min_gap_seconds, crossfade_seconds):
    """Verbatim copy of the pre-vectorisation implementation."""
    arr = np.asarray(signal, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate_hz <= 0:
        return arr
    zero_mask = arr == 0.0
    if not bool(np.any(zero_mask)):
        return arr
    min_gap_samples = max(1, int(round(min_gap_seconds * float(sample_rate_hz))))
    if min_gap_samples <= 1:
        return arr
    keep_mask = np.ones(arr.size, dtype=np.bool_)
    removed_run_starts: list[int] = []
    in_zero_run = False
    run_start = 0
    for index, is_zero in enumerate(zero_mask):
        if is_zero and not in_zero_run:
            in_zero_run = True
            run_start = index
            continue
        if not is_zero and in_zero_run:
            run_length = index - run_start
            if run_length >= min_gap_samples:
                removed_run_starts.append(run_start)
                keep_mask[run_start:index] = False
            in_zero_run = False
    if in_zero_run:
        run_length = arr.size - run_start
        if run_length >= min_gap_samples:
            removed_run_starts.append(run_start)
            keep_mask[run_start:] = False
    compacted = arr[keep_mask]
    if compacted.size == 0:
        return arr
    fade_samples = int(round(crossfade_seconds * float(sample_rate_hz)))
    if fade_samples < 2 or not removed_run_starts:
        return compacted
    kept_prefix_counts = np.cumsum(keep_mask, dtype=np.int64)
    for run_start in removed_run_starts:
        boundary = int(kept_prefix_counts[run_start - 1]) if run_start > 0 else 0
        fade_len = min(fade_samples, boundary, compacted.size - boundary)
        if fade_len < 2:
            continue
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        compacted[boundary - fade_len:boundary] *= fade_out
        compacted[boundary:boundary + fade_len] *= fade_in
    return compacted


def _random_gapped_signal(rng: np.random.Generator, size: int) -> np.ndarray:
    signal = rng.standard_normal(size).astype(np.float32)
    for _ in range(rng.integers(0, 8)):
        start = int(rng.integers(0, size))
        signal[start : start + int(rng.integers(1, size // 3 + 2))] = 0.0
    return signal


def _assert_same(signal, sample_rate_hz, min_gap_seconds, crossfade_seconds) -> None:
    kwargs = {"sample_rate_hz": sample_rate_hz, "min_gap_seconds": min_gap_seconds, "crossfade_seconds": crossfade_seconds}
    expected = _reference_collapse(signal.copy(), **kwargs)
    actual = _collapse_long_exact_zero_runs(signal.copy(), **kwargs)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("seed", range(200))
def test_random_gapped_signals_match_the_loop(seed: int) -> None:
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 4000))
    sample_rate_hz = int(rng.choice([100, 1000, 16_000]))
    min_gap_seconds = float(rng.choice([0.0, 0.001, 0.01, 0.05, 0.5]))
    crossfade_seconds = float(rng.choice([0.0, 0.002, 0.01, 0.1]))
    _assert_same(_random_gapped_signal(rng, size), sample_rate_hz, min_gap_seconds, crossfade_seconds)


@pytest.mark.parametrize(
    "signal",
    [
        np.zeros(0, dtype=np.float32),
        np.zeros(500, dtype=np.float32),  # all zeros: nothing would survive, input returned
        np.ones(500, dtype=np.float32),  # no zeros
        np.r_[np.zeros(300), np.ones(200)].astype(np.float32),  # leading run
        np.r_[np.ones(200), np.zeros(300)].astype(np.float32),  # trailing run
        np.r_[np.ones(10), np.zeros(300), np.ones(10)].astype(np.float32),  # fade clipped by short sides
        np.r_[np.ones(200), -np.zeros(300), np.ones(200)].astype(np.float32),  # negative zero counts
        np.r_[np.ones(100), np.zeros(99), np.ones(100), np.zeros(100), np.ones(100)].astype(np.float32),  # at threshold
        np.tile(np.r_[np.zeros(150), np.ones(5)], 10).astype(np.float32),  # overlapping fades
    ],
)
def test_edge_cases_match_the_loop(signal: np.ndarray) -> None:
    _assert_same(signal, 1000, 0.1, 0.02)
    _assert_same(signal, 1000, 0.1, 0.0)
    _assert_same(signal, 0, 0.1, 0.02)
