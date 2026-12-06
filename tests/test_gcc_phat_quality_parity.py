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

from minimappr.core.gcc_phat_quality import peak_to_sidelobe_quality
from minimappr.core.localization import gcc_phat

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "gcc_phat_quality_parity_cases.json"
# Rust runs the FFTs in f32, Python in f64.
QUALITY_PARITY_TOLERANCE = 1.0e-6
FIXTURE_CASES = json.loads(FIXTURE_PATH.read_text())["cases"]


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=[case["name"] for case in FIXTURE_CASES])
def test_gcc_phat_quality_matches_rust(case: dict) -> None:
    band_hz = tuple(case["band_hz"]) if case["band_hz"] is not None else None
    _, quality = gcc_phat(
        signal=np.asarray(case["signal"], dtype=np.float32).astype(np.float64),
        reference_signal=np.asarray(case["reference_signal"], dtype=np.float32).astype(np.float64),
        sample_rate_hz=case["sample_rate_hz"],
        max_tau_s=case["max_tau_s"],
        interp=case["interp_factor"],
        band_hz=band_hz,
        phat_beta=case["phat_beta"],
    )
    assert quality == pytest.approx(case["rust_quality"], abs=QUALITY_PARITY_TOLERANCE)


def test_quality_does_not_scale_with_interpolation_factor_cap() -> None:
    """The old raw-peak metric was capped at 1/interp; the ratio is not."""
    signal = np.random.default_rng(7).standard_normal(512)
    _, quality = gcc_phat(signal, signal, 16_000, max_tau_s=0.001, interp=4)
    assert quality > 1.0 / 4


def test_peak_to_sidelobe_quality_edge_cases() -> None:
    assert peak_to_sidelobe_quality(np.asarray([])) == 0.0
    assert peak_to_sidelobe_quality(np.zeros(5)) == 0.0
    assert peak_to_sidelobe_quality(np.asarray([0.0, 2.0, 0.0])) == 1.0
    assert peak_to_sidelobe_quality(np.asarray([1.0, 3.0, 1.0, 1.0])) == pytest.approx(0.75)
