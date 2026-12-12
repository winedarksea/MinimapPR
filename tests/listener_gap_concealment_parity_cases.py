"""Inputs of the listener gap-concealment parity fixture, and its generator.

``tests/fixtures/listener_gap_concealment_parity_cases.json`` is read by
``tests/test_listener_gap_concealment.py`` and by the Rust test
``minimappr-core/src/sensor_stream_buffer_concealment_parity_tests.rs``.
Regenerate only on a deliberate contract change:
``python -m tests.listener_gap_concealment_parity_cases``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from minimappr.core.listener_gap_concealment import conceal_listener_gaps

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "listener_gap_concealment_parity_cases.json"


def _sine(sample_count: int, cycles_per_sample: float, amplitude: float = 0.5) -> list[float]:
    phase = 2.0 * np.pi * cycles_per_sample * np.arange(sample_count)
    return [float(np.float32(value)) for value in amplitude * np.sin(phase)]


def _gapped(samples: list[float], gaps: list[tuple[int, int]]) -> tuple[list[float], list[bool]]:
    values = list(samples)
    coverage = [True] * len(values)
    for start, count in gaps:
        for index in range(start, start + count):
            values[index] = 0.0
            coverage[index] = False
    return values, coverage


def case_inputs() -> list[dict]:
    cases = []

    def add(name: str, sample_rate_hz: int, samples: list[float], gaps: list[tuple[int, int]]) -> None:
        values, coverage = _gapped(samples, gaps)
        cases.append({"name": name, "sample_rate_hz": sample_rate_hz, "samples": values, "coverage": coverage})

    add("four-sample gap bridged by the spline", 16_000, _sine(24, 0.03), [(10, 4)])
    add("fifteen-sample gap is the last spline length", 16_000, _sine(40, 0.01), [(12, 15)])
    add("sixteen-sample gap micro-fades with edges capped at half the gap", 16_000, _sine(48, 0.01), [(16, 16)])
    add("64-sample gap at 16 kHz uses 32-sample (2 ms) edges", 16_000, _sine(96, 0.004, 0.8), [(16, 64)])
    add("long gap at 1 kHz uses 2-sample edges and silence between", 1_000, _sine(64, 0.02), [(20, 24)])
    add("spline overshoot is clamped to the neighbours", 16_000, [0.0, 0.0, 0.9, 1.0] + [0.0] * 6 + [-1.0, -0.9, 0.0, 0.0], [(4, 6)])
    add("adjacent gaps conceal left to right", 16_000, _sine(30, 0.05), [(5, 3), (9, 2), (12, 4)])
    add("gap at the window start stays zero", 16_000, _sine(20, 0.05), [(0, 5)])
    add("gap at the window end stays zero", 16_000, _sine(20, 0.05), [(14, 6)])
    add("one-sample gap", 48_000, _sine(12, 0.07), [(6, 1)])
    add("two-sample spline context at the window edge", 16_000, _sine(12, 0.05), [(1, 2), (9, 2)])
    add("fully covered window is unchanged", 16_000, _sine(16, 0.05), [])
    return cases


def build_fixture() -> dict:
    cases = []
    for case in case_inputs():
        samples = np.asarray(case["samples"], dtype=np.float32)
        coverage = np.asarray(case["coverage"], dtype=np.bool_)
        concealed, _ = conceal_listener_gaps(samples, coverage, case["sample_rate_hz"])
        cases.append({**case, "expected": [float(value) for value in concealed]})
    return {
        "description": (
            "Listener gap concealment parity: minimappr-core sensor_stream_buffer.rs "
            "conceal_missing_spans_in_window and minimappr/core/listener_gap_concealment.py must map "
            "(samples, coverage, sample_rate_hz) to expected within 1e-6. Spline for gaps <= 15 samples "
            "(clamped to the 4 neighbours), cos^2/sin^2 micro-fade with round(0.002*sr) edges capped at gap/2 "
            "for longer gaps, window-edge gaps untouched. Regenerate only on a deliberate contract change: "
            "python -m tests.listener_gap_concealment_parity_cases."
        ),
        "tolerance": 1e-6,
        "cases": cases,
    }


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps(build_fixture(), indent=1) + "\n")
