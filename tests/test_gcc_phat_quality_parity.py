"""Python GCC-PHAT quality matches the Rust peak-to-sidelobe ratio.

The fixture is written by the Rust test
``minimappr-core/src/gcc_phat_quality_parity_tests.rs``
(``MINIMAPPR_REGENERATE_GCC_PHAT_QUALITY_FIXTURE=1 cargo test --lib gcc_phat_quality``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.gcc_phat_quality import gcc_phat_main_lobe_half_width_lags, peak_to_sidelobe_quality
from minimappr.core.localization import gcc_phat

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "gcc_phat_quality_parity_cases.json"
# Rust runs the FFTs in f32, Python in f64.
QUALITY_PARITY_TOLERANCE = 1.0e-6
FIXTURE_CASES = json.loads(FIXTURE_PATH.read_text())["cases"]
# Non-512 cases are powers of two only: Python correlates over 2*len bins, Rust
# over next_pow2(2*len), so other lengths put the sides on different FFT grids.


def _python_gcc_phat(case: dict) -> tuple[float, float]:
    band_hz = tuple(case["band_hz"]) if case["band_hz"] is not None else None
    return gcc_phat(
        signal=np.asarray(case["signal"], dtype=np.float32).astype(np.float64),
        reference_signal=np.asarray(case["reference_signal"], dtype=np.float32).astype(np.float64),
        sample_rate_hz=case["sample_rate_hz"],
        max_tau_s=case["max_tau_s"],
        interp=case["interp_factor"],
        band_hz=band_hz,
        phat_beta=case["phat_beta"],
        positive_peak_only=case["positive_peak_only"],
        phase_slope_max_tau_s=case["phase_slope_max_tau_s"],
    )


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=[case["name"] for case in FIXTURE_CASES])
def test_gcc_phat_quality_matches_rust(case: dict) -> None:
    # The fixture stores Rust's f32 inputs (max_tau_s, band edges) at full f64
    # precision, so both sides ceil the same f64 values.
    _, quality = _python_gcc_phat(case)
    assert quality == pytest.approx(case["rust_quality"], abs=QUALITY_PARITY_TOLERANCE)


def test_equal_maxima_pick_the_first_lag_like_rust() -> None:
    """Every lag of a silent pair ties; np.argmax and Rust both take the first."""
    case = next(case for case in FIXTURE_CASES if case["name"] == "silent_pair_every_lag_ties")
    tau_s, _ = _python_gcc_phat(case)
    assert tau_s == pytest.approx(case["rust_lag_seconds"], rel=1e-6)
    assert tau_s < 0.0


def test_positive_peak_search_keeps_the_true_lag_like_rust() -> None:
    """A tone's negative lobe inside the window: both engines keep the +2 sample lag."""
    case = next(case for case in FIXTURE_CASES if case["name"] == "positive_peak_only_tone_negative_lobe_in_window")
    tau_s, _ = _python_gcc_phat(case)
    sample_s = 1.0 / case["sample_rate_hz"]
    assert tau_s == pytest.approx(case["rust_lag_seconds"], abs=0.05 * sample_s)
    # A bare tone's sub-sample estimate is loose; the point is the lobe.
    assert tau_s == pytest.approx(2.0 * sample_s, abs=0.5 * sample_s)
    magnitude_tau_s, _ = _python_gcc_phat({**case, "positive_peak_only": False})
    assert magnitude_tau_s == pytest.approx(-1.2 * sample_s, abs=0.5 * sample_s)


def test_raised_phase_slope_bound_refines_a_wide_pair_like_rust() -> None:
    """A 437.5 us pair is past the default 200 us bound; raised to 1 ms, both
    engines take the same phase-slope lag (Settings localization_phase_slope_max_tau_seconds)."""
    case = next(case for case in FIXTURE_CASES if case["name"] == "phase_slope_bound_raised_past_a_wide_pair")
    tau_s, _ = _python_gcc_phat(case)
    sample_s = 1.0 / case["sample_rate_hz"]
    assert tau_s == pytest.approx(case["rust_lag_seconds"], abs=0.01 * sample_s)
    assert tau_s == pytest.approx(7.0 * sample_s, abs=0.1 * sample_s)
    parabolic_tau_s, _ = _python_gcc_phat({**case, "phase_slope_max_tau_s": 200e-6})
    assert parabolic_tau_s != tau_s


def test_quality_does_not_scale_with_interpolation_factor_cap() -> None:
    """The old raw-peak metric was capped at 1/interp; the ratio is not."""
    signal = np.random.default_rng(7).standard_normal(512)
    _, quality = gcc_phat(signal, signal, 16_000, max_tau_s=0.001, interp=4)
    assert quality > 1.0 / 4


def test_peak_to_sidelobe_quality_edge_cases() -> None:
    assert peak_to_sidelobe_quality(np.asarray([]), 0, 1, 1) == 0.0
    assert peak_to_sidelobe_quality(np.zeros(16), 0, 1, 1) == 0.0
    # Too short to hold any lag outside a 2-lag main lobe: unmeasurable.
    assert peak_to_sidelobe_quality(np.asarray([1.0, 0.5, 0.5, 0.5, 0.5]), 0, 2, 2) == 0.0
    isolated = np.zeros(32)
    isolated[0] = 1.0
    assert peak_to_sidelobe_quality(isolated, 0, 4, 1) == 1.0


def test_main_lobe_neighbours_are_not_sidelobes() -> None:
    magnitudes = np.zeros(64)
    for lag, value in [(0, 1.0), (1, 0.9), (-1, 0.9), (2, 0.6), (-2, 0.6), (8, 0.25)]:
        magnitudes[lag % 64] = value
    assert peak_to_sidelobe_quality(magnitudes, 0, 10, 2) == pytest.approx(1.0 / (1.0 + 0.25 / 3.0))


def test_main_lobe_zone_wraps_around_the_circle() -> None:
    # Lag -7 (index 9) is circularly 2 lags from the peak at lag 7, so it is in the zone.
    magnitudes = np.zeros(16)
    magnitudes[[7, 9, 5, 1]] = [1.0, 0.8, 0.8, 0.5]
    assert peak_to_sidelobe_quality(magnitudes, 7, 7, 2) == pytest.approx(1.0 / (1.0 + 0.5 / 3.0))


def test_main_lobe_half_width_matches_band_first_null() -> None:
    assert gcc_phat_main_lobe_half_width_lags(16_000, 4, None) == 4
    assert gcc_phat_main_lobe_half_width_lags(48_000, 1, None) == 1
    assert gcc_phat_main_lobe_half_width_lags(16_000, 4, (50.0, 3_430.0)) == 10
