"""Listener gap concealment: Rust parity fixture and copy-only semantics."""

from __future__ import annotations

import json

import numpy as np
import pytest

from minimappr.core.listener_gap_concealment import (
    MAX_SPLINE_GAP_SAMPLES,
    conceal_listener_gaps,
    micro_fade_edge_samples,
)
from tests.listener_gap_concealment_parity_cases import FIXTURE_PATH, build_fixture

pytestmark = pytest.mark.parity


def test_fixture_is_current_with_the_python_implementation() -> None:
    stored = json.loads(FIXTURE_PATH.read_text())
    rebuilt = build_fixture()
    assert [case["name"] for case in stored["cases"]] == [case["name"] for case in rebuilt["cases"]]
    for stored_case, rebuilt_case in zip(stored["cases"], rebuilt["cases"], strict=True):
        np.testing.assert_allclose(
            stored_case["expected"], rebuilt_case["expected"], atol=stored["tolerance"], err_msg=stored_case["name"]
        )


def test_shared_constants_match_the_rust_source() -> None:
    from pathlib import Path

    rust_source = (Path(__file__).parents[1] / "minimappr-core" / "src" / "sensor_stream_buffer.rs").read_text()
    assert f"const MAX_SPLINE_GAP_SAMPLES: usize = {MAX_SPLINE_GAP_SAMPLES};" in rust_source
    assert "const MICRO_FADE_EDGE_SECONDS: f64 = 0.002;" in rust_source


def test_concealment_works_on_a_copy_and_counts_concealed_samples() -> None:
    samples = np.ones((2, 40), dtype=np.float32)
    coverage = np.ones((2, 40), dtype=np.bool_)
    samples[0, 10:14] = 0.0
    coverage[0, 10:14] = False
    samples[1, 5:30] = 0.0
    coverage[1, 5:30] = False
    original = samples.copy()
    concealed, concealed_count = conceal_listener_gaps(samples, coverage, 16_000)
    np.testing.assert_array_equal(samples, original)
    assert concealed_count == 4 + 25
    np.testing.assert_allclose(concealed[0, 10:14], 1.0)  # flat neighbours: spline stays flat
    assert concealed[1, 5] == pytest.approx(1.0) and concealed[1, 29] == pytest.approx(1.0)
    assert concealed[1, 17] == 0.0  # silence between the micro-fade edges


def test_shared_one_dimensional_coverage_applies_to_every_channel() -> None:
    samples = np.ones((3, 20), dtype=np.float32)
    coverage = np.ones(20, dtype=np.bool_)
    coverage[8:10] = False
    samples[:, 8:10] = 0.0
    concealed, concealed_count = conceal_listener_gaps(samples, coverage, 16_000)
    assert concealed_count == 6
    np.testing.assert_allclose(concealed, 1.0)


def test_coverage_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        conceal_listener_gaps(np.zeros(10, dtype=np.float32), np.ones(9, dtype=np.bool_), 16_000)


def test_micro_fade_edge_rounds_half_away_from_zero_like_rust() -> None:
    # 0.002 * 1250 = 2.5 exactly: Rust's f64::round gives 3, Python's round() 2.
    assert micro_fade_edge_samples(100, 1250) == 3
    assert micro_fade_edge_samples(100, 16_000) == 32
    assert micro_fade_edge_samples(20, 16_000) == 10
