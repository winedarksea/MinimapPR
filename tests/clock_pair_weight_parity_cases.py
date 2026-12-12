"""Cross-language parity cases for the cross-node clock pair weight.

Python weights a measured pair by ``inverse_variance_pair_weight`` over the
pair's clock 1-sigma (``core/pair_timing_uncertainty.py``); the sidecar's SRP
weights a cross-node pair by ``minimappr-core/src/clock_pair_weight.rs``. At
measurement quality 1 the two must agree. The cases below are written with
their Python result to ``tests/fixtures/clock_pair_weight_parity_cases.json``;
the Rust test ``clock_pair_weight_matches_the_python_parity_fixture`` and
``tests/test_clock_step_trust.py`` both check against that file.

Regenerate after an intended change: ``python -m tests.clock_pair_weight_parity_cases``.
"""

from __future__ import annotations

import json
from pathlib import Path

from minimappr.core.pair_timing_uncertainty import (
    cross_node_pair_timing_uncertainty_seconds,
    inverse_variance_pair_weight,
    solver_reference_time_std_seconds,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "clock_pair_weight_parity_cases.json"

# (name, sample rate, interpolation factor, node a sigma, node b sigma); the
# sigmas are the shipped class defaults plus step penalties and residuals.
_CASES: tuple[tuple[str, int, int, float, float], ...] = (
    ("gps_gps_48k", 48_000, 4, 1.0e-6, 1.0e-6),
    ("gps_holdover_48k", 48_000, 4, 1.0e-6, 1.0e-4),
    ("gps_ntp_48k", 48_000, 4, 1.0e-6, 2.0e-3),
    ("ntp_ntp_16k", 16_000, 4, 2.0e-3, 2.0e-3),
    ("gps_free_running_48k", 48_000, 4, 1.0e-6, 5.0e-2),
    ("gps_step_penalty_25ms_48k", 48_000, 4, 1.0e-6, 2.5e-2),
    ("gps_residual_12ms_48k", 48_000, 4, 1.0e-6, 1.2e-2),
    ("zero_sigma_both", 48_000, 4, 0.0, 0.0),
    ("interp_one_16k", 16_000, 1, 1.0e-6, 1.0e-4),
    ("interp_zero_clamped", 16_000, 0, 1.0e-6, 1.0e-4),
)


def build_fixture() -> dict:
    cases = []
    for name, sample_rate_hz, interpolation_factor, node_a_sigma_s, node_b_sigma_s in _CASES:
        reference_time_std_s = solver_reference_time_std_seconds(sample_rate_hz, interpolation_factor)
        cases.append(
            {
                "name": name,
                "sample_rate_hz": sample_rate_hz,
                "interpolation_factor": interpolation_factor,
                "node_a_sigma_seconds": node_a_sigma_s,
                "node_b_sigma_seconds": node_b_sigma_s,
                "expected_reference_time_std_seconds": reference_time_std_s,
                "expected_weight": inverse_variance_pair_weight(
                    measurement_quality=1.0,
                    timing_uncertainty_seconds=cross_node_pair_timing_uncertainty_seconds(
                        node_a_sigma_s, node_b_sigma_s
                    ),
                    reference_time_std_seconds=reference_time_std_s,
                ),
            }
        )
    return {"cases": cases}


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps(build_fixture(), indent=2) + "\n")
