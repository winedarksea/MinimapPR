"""The alignment tool's sweep equals the bytes the Rust generator gives the field app."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.app_sweep_waveform import AppSweepSpec, app_sweep_pcm16, app_sweep_samples

CASES = json.loads((Path(__file__).parent / "fixtures" / "field_app_sweep_pcm16.json").read_text())["cases"]


def _spec(case: dict) -> AppSweepSpec:
    return AppSweepSpec(case["kind"], case["band_low_hz"], case["band_high_hz"], case["duration_s"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['kind']}-{c['band_low_hz']:.0f}-{c['duration_s']}")
def test_pcm16_equals_the_rust_generator(case: dict) -> None:
    pcm = app_sweep_pcm16(_spec(case), case["level_dbfs"])
    if "samples" in case:
        np.testing.assert_array_equal(pcm, case["samples"])
    assert pcm.shape[0] == case["sample_count"]
    assert hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest() == case["pcm16_sha256"]


def test_up_down_sweep_covers_the_band_both_ways() -> None:
    samples = app_sweep_samples(AppSweepSpec("updown_hfm", 400.0, 3200.0, 0.05))
    half = samples.shape[0] // 2

    def crossing_rate_hz(part: np.ndarray) -> float:
        return np.count_nonzero(np.diff(np.signbit(part))) / 2.0 / (part.shape[0] / 48_000.0)

    assert crossing_rate_hz(samples[60:360]) < 700.0 < 1500.0 < crossing_rate_hz(samples[half - 200 : half - 60])
    assert crossing_rate_hz(samples[-360:-60]) < 700.0 < 1500.0 < crossing_rate_hz(samples[half + 60 : half + 200])


@pytest.mark.parametrize(
    "spec", [AppSweepSpec("coded", 400.0, 3200.0, 0.05), AppSweepSpec("hfm", 3200.0, 400.0, 0.05)]
)
def test_unknown_waveforms_are_refused(spec: AppSweepSpec) -> None:
    with pytest.raises(ValueError):
        app_sweep_samples(spec)
