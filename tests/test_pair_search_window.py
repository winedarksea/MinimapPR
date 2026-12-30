"""Per-pair lag search window: physical span plus a capped cross-node clock margin.

The fixture is shared with the Rust test in
``minimappr-core/src/pair_search_window.rs`` (both sides compute the same
cases; Rust in f32).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_overhaul_config import (
    RUST_FORWARDED_LOCALIZATION_SETTING_KEYS,
    sidecar_environment_variable_name,
)
from minimappr.core.pair_search_window import (
    CrossNodeClockSearchMargin,
    pair_clock_margin_seconds,
    pair_search_max_tau_seconds,
)
from minimappr.core.tdoa_measurements import measure_pair_tdoas

pytestmark = pytest.mark.parity

FIXTURE_CASES = json.loads((Path(__file__).parent / "fixtures" / "pair_search_window_cases.json").read_text())["cases"]
SAMPLE_RATE_HZ = 16_000
SOUND_SPEED_MPS = 343.0


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=[case["name"] for case in FIXTURE_CASES])
def test_pair_search_window_matches_the_shared_fixture(case: dict) -> None:
    margin = (
        None
        if case["clock_margin_sigma"] is None
        else CrossNodeClockSearchMargin(case["clock_margin_sigma"], case["clock_margin_max_seconds"])
    )
    window_s = pair_search_max_tau_seconds(
        baseline_m=case["baseline_m"],
        sound_speed_mps=case["sound_speed_mps"],
        sample_rate_hz=case["sample_rate_hz"],
        pair_clock_uncertainty_seconds=case["pair_clock_uncertainty_seconds"],
        clock_margin=margin,
    )
    assert window_s == pytest.approx(case["expected_max_tau_seconds"], rel=1e-12)


def test_margin_is_sigma_times_uncertainty_capped() -> None:
    margin = CrossNodeClockSearchMargin(clock_margin_sigma=3.0, clock_margin_max_seconds=0.1)
    assert pair_clock_margin_seconds(0.002, margin) == pytest.approx(0.006)
    assert pair_clock_margin_seconds(0.05, margin) == pytest.approx(0.1)
    assert pair_clock_margin_seconds(float("nan"), margin) == 0.0
    assert pair_clock_margin_seconds(0.002, None) == 0.0


def test_settings_defaults_match_the_module_defaults() -> None:
    assert CrossNodeClockSearchMargin.from_settings(Settings()) == CrossNodeClockSearchMargin()
    assert CrossNodeClockSearchMargin.from_settings(Settings().localization_config()) == CrossNodeClockSearchMargin()


def _two_node_pair_with_clock_offset(clock_offset_s: float):
    """Two single-mic nodes 10 m apart; node b's clock reads ``clock_offset_s`` late."""
    rng = np.random.default_rng(42)
    source = rng.standard_normal(SAMPLE_RATE_HZ)
    baseline_m = 10.0
    # Source on the a->b axis beyond b: the true lag is the full baseline / c.
    lag_samples = int(round((baseline_m / SOUND_SPEED_MPS + clock_offset_s) * SAMPLE_RATE_HZ))
    window_a = source + 0.05 * rng.standard_normal(source.size)
    window_b = np.roll(source, -lag_samples) + 0.05 * rng.standard_normal(source.size)
    return dict(
        sensor_positions={"a": np.zeros(3), "b": np.array([baseline_m, 0.0, 0.0])},
        sensor_windows={"a": window_a, "b": window_b},
        sensor_ids=["a", "b"],
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=SOUND_SPEED_MPS,
        max_tau_s=0.02,
        interpolation_factor=4,
        sensor_timing_uncertainty_seconds={"a": 0.002, "b": 0.002},
        gcc_phat_function=gcc_phat,
        sensor_node_ids={"a": "node-a", "b": "node-b"},
    ), lag_samples / SAMPLE_RATE_HZ


def test_clock_offset_past_the_baseline_is_found_inside_the_margin() -> None:
    """A 4 ms clock offset (1.4 sigma of two 2 ms NTP clocks) moves the lag
    past baseline / c: the physical window alone pins it to the edge."""
    common, offset_lag_s = _two_node_pair_with_clock_offset(clock_offset_s=0.004)
    with_margin = measure_pair_tdoas(**common, cross_node_tdoa_enabled=True)
    physical_only = measure_pair_tdoas(
        **common,
        cross_node_tdoa_enabled=True,
        cross_node_clock_search_margin=CrossNodeClockSearchMargin(clock_margin_sigma=0.0),
    )
    assert abs(with_margin[0].tdoa_seconds) == pytest.approx(offset_lag_s, abs=0.5 / SAMPLE_RATE_HZ)
    physical_window_s = 10.0 / SOUND_SPEED_MPS + 1.0 / SAMPLE_RATE_HZ
    assert abs(physical_only[0].tdoa_seconds) <= physical_window_s + 1e-9
    assert abs(abs(physical_only[0].tdoa_seconds) - offset_lag_s) > 0.003


def test_same_node_pair_ignores_the_clock_margin() -> None:
    common, _ = _two_node_pair_with_clock_offset(clock_offset_s=0.0)
    common["sensor_node_ids"] = {"a": "node-a", "b": "node-a"}
    seen_max_tau_s: list[float] = []

    def recording_gcc_phat(**kwargs):
        seen_max_tau_s.append(kwargs["max_tau_s"])
        return gcc_phat(**kwargs)

    common["gcc_phat_function"] = recording_gcc_phat
    measure_pair_tdoas(**common, cross_node_tdoa_enabled=True)
    assert seen_max_tau_s == [pytest.approx(0.02)]  # min(max_tau_s, 10 m / c)


CLOCK_MARGIN_SETTING_KEYS = (
    "localization_cross_node_clock_margin_sigma",
    "localization_cross_node_clock_margin_max_seconds",
)
SIDECAR_SOLVE_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src" / "localization_solve_config.rs"
)


@pytest.mark.parametrize("setting_key", CLOCK_MARGIN_SETTING_KEYS)
def test_clock_margin_keys_reach_the_sidecar_with_equal_defaults(setting_key: str) -> None:
    match = re.search(
        rf'env = "{sidecar_environment_variable_name(setting_key)}",\s*default_value_t = ([A-Za-z0-9.eE+-]+)',
        SIDECAR_SOLVE_CONFIG_PATH.read_text(),
    )
    assert match is not None, setting_key
    assert float(match.group(1)) == pytest.approx(float(getattr(Settings(), setting_key)))
    assert setting_key in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS


@pytest.mark.parametrize(
    "overrides",
    [
        {"localization_cross_node_clock_margin_sigma": -1.0},
        {"localization_cross_node_clock_margin_max_seconds": float("nan")},
    ],
)
def test_invalid_clock_margin_is_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(overrides))):
        Settings(**overrides)


def test_margin_applies_without_the_cross_node_lift_like_the_sidecar() -> None:
    """The lift flag (Python only) holds cross-node pairs to max_tau_s; the
    margin is still added first, so sigma alone switches it in both languages."""
    common, _ = _two_node_pair_with_clock_offset(clock_offset_s=0.0)
    common["max_tau_s"] = 1.0
    seen_max_tau_s: list[float] = []

    def recording_gcc_phat(**kwargs):
        seen_max_tau_s.append(kwargs["max_tau_s"])
        return gcc_phat(**kwargs)

    common["gcc_phat_function"] = recording_gcc_phat
    measure_pair_tdoas(**common, cross_node_tdoa_enabled=False)
    expected_s = 10.0 / SOUND_SPEED_MPS + 1.0 / SAMPLE_RATE_HZ + 3.0 * np.hypot(0.002, 0.002)
    assert seen_max_tau_s == [pytest.approx(expected_s)]


@pytest.mark.parametrize("cross_node_tdoa_enabled", [True, False])
def test_dispatch_carries_the_margin_whatever_the_cross_node_flag(cross_node_tdoa_enabled: bool) -> None:
    from minimappr.core.localization import LocalizationEngine
    from minimappr.core.localization_dispatch import build_localizer_from_settings

    settings = Settings(
        localization_cross_node_tdoa_enabled=cross_node_tdoa_enabled,
        localization_cross_node_clock_margin_sigma=2.0,
    )
    dispatcher = build_localizer_from_settings(settings)
    engine = dispatcher.algorithms["gcc_phat"]
    assert isinstance(engine, LocalizationEngine)
    assert engine.cross_node_tdoa_enabled is cross_node_tdoa_enabled
    assert engine.cross_node_clock_search_margin.clock_margin_sigma == pytest.approx(2.0)
