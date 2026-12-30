"""The Python reference still makes the decisions in the shared parity fixture
(the Rust twin reads the same file in ``cross_channel_similarity_tests.rs``)."""

from __future__ import annotations

import base64
import json

import numpy as np
import pytest

from minimappr.core.cross_channel_similarity import decide_same_sound, pair_max_lag_seconds, similarity_window_bounds
from scripts.build_cross_channel_similarity_parity_cases import FIXTURE_PATH, PCM16_FULL_SCALE

pytestmark = pytest.mark.parity

FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CASES, WINDOW_CASES = FIXTURE["cases"], FIXTURE["window_cases"]


def _received(case: dict) -> np.ndarray:
    channels = [np.frombuffer(base64.b64decode(text), dtype="<i2") for text in case["pcm16le_b64_by_channel"]]
    return (np.stack(channels) / PCM16_FULL_SCALE).astype(np.float32)


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_python_reproduces_the_shared_similarity_fixture(case: dict) -> None:
    decision = decide_same_sound(_received(case), case["sample_rate_hz"], pair_max_lag_seconds(np.array(case["sensor_offsets_m"])))
    expected = case["expected"]
    assert decision.same_sound is expected["same_sound"]
    assert decision.live_channel_count == expected["live_channel_count"]
    assert decision.band_thresholds == pytest.approx(expected["band_thresholds"])
    for score, expected_score in zip(decision.band_scores, expected["band_scores"], strict=True):
        assert score == (None if expected_score is None else pytest.approx(expected_score, abs=1e-9))


@pytest.mark.parametrize("case", WINDOW_CASES, ids=[case["name"] for case in WINDOW_CASES])
def test_python_reproduces_the_shared_window_placement(case: dict) -> None:
    bounds = similarity_window_bounds(
        _received(case), case["sample_rate_hz"], case["loud_start"], case["loud_end"], case["hold_seconds"]
    )
    assert bounds == (case["expected_start"], case["expected_end"])
