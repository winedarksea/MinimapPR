"""Rust <-> Python parity of the per-pair coverage rule and pair weights.

The sidecar mirrors ``core/localization_pair_coverage.py`` in
``minimappr-core/src/localization_pair_coverage.rs``: the joint covered
fraction after forward gap dilation, the ``localization_pair_min_covered_fraction``
admission floor and the linear pair weight. Its SRP solve weights the grid
sum, reference-TDOA fit and covariance rows by that weight. The Rust side runs
the sidecar's hidden ``srp-oracle`` with coverage masks on the tetra call
scene of ``tests/test_localization_pair_coverage.py``.
"""

from __future__ import annotations

import itertools
import json
import subprocess

import numpy as np
import pytest

from minimappr.core.localization_pair_coverage import PairCoveragePolicy, SensorPairCoverage
from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available
from tests.tetra_call_scene import (
    SAMPLE_RATE_HZ,
    SOUND_SPEED_MPS,
    TETRA_POSITIONS,
    WINDOW_SAMPLES,
    bearing_error_deg,
    bird_call_windows,
    conditioned_windows,
)

pytestmark = [
    pytest.mark.parity,
    pytest.mark.skipif(not cargo_is_available(), reason="cargo toolchain required for the srp-oracle"),
]

SENSOR_IDS = sorted(TETRA_POSITIONS)
# Rust works in f32; its steering bearing must sit close to the truth.
BEARING_TOLERANCE_DEG = 6.0


def _mask(*gaps: tuple[int, int]) -> np.ndarray:
    mask = np.ones(WINDOW_SAMPLES, dtype=np.bool_)
    for gap_start, gap_length in gaps:
        mask[gap_start : gap_start + gap_length] = False
    return mask


# (masks per channel, min covered fraction, gap dilation seconds)
PAIR_RULE_CASES = {
    "disjoint_gaps_fail_jointly": ([_mask((0, 128)), _mask((640, 128)), _mask(), _mask()], 0.85, 0.0),
    "overlapping_gaps_count_once": ([_mask((100, 128)), _mask((164, 128)), _mask(), _mask()], 0.85, 0.0),
    "light_gap_one_channel": ([_mask((600, 80)), _mask(), _mask(), _mask()], 0.85, 0.0),
    "dilation_lengthens_gaps": ([_mask((0, 40), (500, 40), (1000, 40)), _mask(), _mask((300, 60)), _mask()], 0.85, 0.01),
    # 0.00028125 s * 16 kHz = 4.5 samples exactly: both round half to even (4).
    "dilation_half_sample_rounds_to_even": ([_mask((10, 30), (700, 30)), _mask(), _mask(), _mask((300, 50))], 0.85, 0.00028125),
    "lowered_floor_admits_more": ([_mask((0, 200)), _mask((640, 200)), _mask(), _mask()], 0.6, 0.0),
    "zero_floor_refuses_pairs_sharing_no_audio": (
        [_mask((0, 640)), _mask((640, 640)), _mask((0, 640)), _mask()],
        0.0,
        0.0,
    ),
}


def _rust_oracle(windows: dict[str, np.ndarray], masks: list[np.ndarray] | None, floor: float, dilation_s: float) -> dict:
    payload: dict = {
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "sound_speed_mps": SOUND_SPEED_MPS,
        "mic_positions_m": [TETRA_POSITIONS[sensor_id].tolist() for sensor_id in SENSOR_IDS],
        "channels": [np.asarray(windows[sensor_id], dtype=np.float64).tolist() for sensor_id in SENSOR_IDS],
        "pair_min_covered_fraction": floor,
        "pair_coverage_gap_dilation_seconds": dilation_s,
    }
    if masks is not None:
        payload["coverage_masks"] = [mask.tolist() for mask in masks]
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "srp-oracle"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def _python_coverage(masks: list[np.ndarray], floor: float, dilation_s: float) -> SensorPairCoverage | None:
    policy = PairCoveragePolicy(minimum_pair_covered_fraction=floor, gap_dilation_seconds=dilation_s)
    return SensorPairCoverage.from_coverage_masks(
        policy, {sensor_id: mask for sensor_id, mask in zip(SENSOR_IDS, masks)}, SAMPLE_RATE_HZ
    )


@pytest.mark.parametrize("case", sorted(PAIR_RULE_CASES))
def test_pair_rule_and_weights_match_python(case: str) -> None:
    masks, floor, dilation_s = PAIR_RULE_CASES[case]
    windows = conditioned_windows(bird_call_windows(1, 120.0)[0])
    python_coverage = _python_coverage(masks, floor, dilation_s)
    assert python_coverage is not None
    rust = _rust_oracle(windows, masks, floor, dilation_s)
    rust_pairs = {(pair["ch_a"], pair["ch_b"]): pair for pair in rust["pair_coverage"]}
    assert len(rust_pairs) == 6
    for channel_a, channel_b in itertools.combinations(range(len(SENSOR_IDS)), 2):
        sensor_a, sensor_b = SENSOR_IDS[channel_a], SENSOR_IDS[channel_b]
        rust_pair = rust_pairs[(channel_a, channel_b)]
        # Both count samples in f64: the fractions are identical, not just close.
        assert rust_pair["covered_fraction"] == python_coverage.pair_covered_fraction(sensor_a, sensor_b)
        assert rust_pair["admitted"] == python_coverage.admits_pair(sensor_a, sensor_b)
        assert rust_pair["weight"] == python_coverage.scaled_pair_weight(sensor_a, sensor_b, 1.0)
    measured = {(pair["ch_a"], pair["ch_b"]) for pair in rust["pair_tdoas"]}
    admitted = {key for key, pair in rust_pairs.items() if pair["admitted"]}
    assert measured == admitted


def test_full_coverage_masks_reproduce_the_maskless_solve_exactly() -> None:
    windows = conditioned_windows(bird_call_windows(4, 250.0)[0])
    full = [_mask() for _ in SENSOR_IDS]
    assert _python_coverage(full, 0.85, 0.0) is None
    without_masks = _rust_oracle(windows, None, 0.85, 0.0)
    with_full_masks = _rust_oracle(windows, full, 0.85, 0.0)
    assert with_full_masks.pop("pair_coverage") is None
    without_masks.pop("pair_coverage")
    # Wall-time fields (for the Python-vs-Rust scorecard) differ run to run.
    for result in (with_full_masks, without_masks):
        result.pop("compute_seconds")
        result.pop("compute_seconds_runs")
    assert with_full_masks == without_masks


@pytest.mark.parametrize(("seed", "azimuth_deg"), [(2, 30.0), (1, 120.0), (4, 250.0)])
def test_a_light_gap_downweights_its_pairs_and_keeps_the_bearing(seed: int, azimuth_deg: float) -> None:
    windows, direction = bird_call_windows(seed, azimuth_deg)
    gapped = {sensor_id: window.copy() for sensor_id, window in windows.items()}
    gapped[SENSOR_IDS[0]][600:680] = 0.0  # 5 ms lost: 93.75 % covered
    conditioned = conditioned_windows(gapped)
    masks = [_mask((600, 80)), _mask(), _mask(), _mask()]
    weighted = _rust_oracle(conditioned, masks, 0.85, 0.0)
    unweighted = _rust_oracle(conditioned, None, 0.85, 0.0)
    weights = {(pair["ch_a"], pair["ch_b"]): pair["weight"] for pair in weighted["pair_coverage"]}
    assert weights == {pair: (0.9375 if 0 in pair else 1.0) for pair in itertools.combinations(range(4), 2)}
    # Tau estimation is unchanged; only the solve's weights move.
    assert weighted["pair_tdoas"] == unweighted["pair_tdoas"]
    solve_fields = ("position_m", "position_covariance_m2", "residual_rms_seconds")
    assert [weighted[field] for field in solve_fields] != [unweighted[field] for field in solve_fields]
    assert bearing_error_deg(weighted["position_m"], direction) < BEARING_TOLERANCE_DEG


def test_a_heavy_gap_drops_every_pair_of_the_gapped_channel() -> None:
    windows, _ = bird_call_windows(0, 120.0)
    gapped = {sensor_id: window.copy() for sensor_id, window in windows.items()}
    gap_start = WINDOW_SAMPLES // 2 - 160
    gapped[SENSOR_IDS[0]][gap_start : gap_start + 320] = 0.0  # 75 % covered
    masks = [_mask((gap_start, 320)), _mask(), _mask(), _mask()]
    rust = _rust_oracle(conditioned_windows(gapped), masks, 0.85, 0.0)
    assert {(pair["ch_a"], pair["ch_b"]) for pair in rust["pair_tdoas"]} == {(1, 2), (1, 3), (2, 3)}
