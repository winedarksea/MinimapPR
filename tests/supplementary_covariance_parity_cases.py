"""Cross-language parity cases for the shared-clock and plane-mirror covariance terms.

Python ``minimappr/core/clock_correlation_covariance.py`` /
``plane_mirror_covariance.py`` and Rust ``minimappr-core/src/tdoa_clock_correlation_covariance.rs`` /
``tdoa_plane_mirror_covariance.rs`` implement the same terms. The cases are
written with their Python result to ``tests/fixtures/supplementary_covariance_parity_cases.json``;
the Rust tests and ``tests/test_supplementary_covariance.py`` both check against it.

Regenerate after an intended change: ``python -m tests.supplementary_covariance_parity_cases``.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from minimappr.core.clock_correlation_covariance import clock_correlation_covariance_m2
from minimappr.core.node_position_covariance import WeightedTdoaRow
from minimappr.core.plane_mirror_covariance import CommonArrivalOffset, plane_mirror_covariance_m2

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "supplementary_covariance_parity_cases.json"
SOUND_SPEED_MPS = 343.0
REFERENCE_TIME_STD_S = 1.0 / (48_000 * 4)
NTP_OFFSET_STD_S = 2.0e-3
GPS_OFFSET_STD_S = 1.0e-6

# A level point network (1.2-1.8 m), a tilted one and a volumetric one.
LEVEL_POINT_NODES = [[0.0, 0.0, 1.5], [60.0, 0.0, 1.2], [0.0, 60.0, 1.8], [60.0, 60.0, 1.4], [30.0, -20.0, 1.6], [-25.0, 30.0, 1.3]]
TILTED_POINT_NODES = [[0.0, 0.0, 0.0], [400.0, 0.0, 10.0], [0.0, 400.0, 15.0], [400.0, 400.0, 25.0], [200.0, 150.0, 8.0]]
VOLUMETRIC_NODES = [[0.0, 0.0, 1.0], [20.0, 0.0, 12.0], [0.0, 20.0, 6.0], [20.0, 20.0, 1.5], [10.0, 10.0, 18.0]]
COLLINEAR_NODES = [[0.0, 0.0, 1.5], [30.0, 0.0, 1.5], [70.0, 0.0, 1.5], [120.0, 0.0, 1.5]]


def _inverse_variance_weight(quality: float, timing_uncertainty_s: float) -> float:
    return 1.0 / ((1.0 / quality) + (timing_uncertainty_s / REFERENCE_TIME_STD_S) ** 2)


def _all_pair_rows(clock_std_by_sensor: list[float], qualities: np.ndarray, embed_clock: bool) -> list[dict]:
    rows = []
    for index, (a, b) in enumerate(itertools.combinations(range(len(clock_std_by_sensor)), 2)):
        timing_s = float(np.hypot(clock_std_by_sensor[a], clock_std_by_sensor[b])) if embed_clock else 0.0
        rows.append({"sensor_a": a, "sensor_b": b, "weight": _inverse_variance_weight(float(qualities[index]), timing_s)})
    return rows


def _clock_cases() -> list[dict]:
    rng = np.random.default_rng(20261212)
    ntp_stds = [NTP_OFFSET_STD_S] * len(LEVEL_POINT_NODES)
    mixed_stds = [GPS_OFFSET_STD_S, NTP_OFFSET_STD_S, GPS_OFFSET_STD_S, 5.0e-2, NTP_OFFSET_STD_S]
    pair_count = lambda n: n * (n - 1) // 2  # noqa: E731
    return [
        {
            "name": "level_all_ntp_weights_embed_clock",
            "position_m": [35.0, 20.0, 8.0],
            "sensor_positions_m": LEVEL_POINT_NODES,
            "tdoa_rows": _all_pair_rows(ntp_stds, rng.uniform(0.3, 1.0, pair_count(6)), embed_clock=True),
            "additional_normal_matrix": [[0.0] * 3 for _ in range(3)],
            "clock_index_by_sensor": list(range(6)),
            "clock_offset_std_s": ntp_stds,
            "measurement_time_std_s": REFERENCE_TIME_STD_S,
        },
        {
            "name": "tilted_mixed_clocks_weights_embed_clock",
            "position_m": [150.0, 260.0, 30.0],
            "sensor_positions_m": TILTED_POINT_NODES,
            "tdoa_rows": _all_pair_rows(mixed_stds, rng.uniform(0.3, 1.0, pair_count(5)), embed_clock=True),
            "additional_normal_matrix": [[0.0] * 3 for _ in range(3)],
            "clock_index_by_sensor": list(range(5)),
            "clock_offset_std_s": mixed_stds,
            # A fit three times worse than stated: the term scales with the base.
            "measurement_time_std_s": 3.0 * REFERENCE_TIME_STD_S,
        },
        {
            "name": "volumetric_weights_omit_clock_with_constraint_rows",
            "position_m": [8.0, 14.0, 9.0],
            "sensor_positions_m": VOLUMETRIC_NODES,
            "tdoa_rows": _all_pair_rows(mixed_stds, rng.uniform(0.3, 1.0, pair_count(5)), embed_clock=False),
            "additional_normal_matrix": [[4.0e-9, 1.0e-9, 0.0], [1.0e-9, 2.0e-9, 0.0], [0.0, 0.0, 1.0e-10]],
            "clock_index_by_sensor": list(range(5)),
            "clock_offset_std_s": mixed_stds,
            "measurement_time_std_s": REFERENCE_TIME_STD_S,
        },
        {
            "name": "two_sensors_share_a_clock_one_unstated",
            "position_m": [20.0, 30.0, 5.0],
            "sensor_positions_m": VOLUMETRIC_NODES,
            "tdoa_rows": _all_pair_rows([NTP_OFFSET_STD_S, NTP_OFFSET_STD_S, 0.0, GPS_OFFSET_STD_S, NTP_OFFSET_STD_S], rng.uniform(0.3, 1.0, pair_count(5)), embed_clock=True),
            "additional_normal_matrix": [[0.0] * 3 for _ in range(3)],
            "clock_index_by_sensor": [0, 0, 5, 1, 2],
            "clock_offset_std_s": [NTP_OFFSET_STD_S, GPS_OFFSET_STD_S, NTP_OFFSET_STD_S],
            "measurement_time_std_s": REFERENCE_TIME_STD_S,
        },
    ]


def _arrivals(position_m: list[float], sensors: list[list[float]], rng: np.random.Generator, noise_s: float) -> list[float]:
    distances = np.linalg.norm(np.asarray(position_m)[None, :] - np.asarray(sensors), axis=1) / SOUND_SPEED_MPS
    arrivals = distances - distances[0] + rng.normal(0.0, noise_s, len(sensors))
    arrivals[0] = 0.0
    return [float(value) for value in arrivals]


def _per_sensor_offsets(std_s: float, sensor_count: int) -> list[dict]:
    """Point nodes: one sensor per node, so each node's clock is its own group."""
    return [{"sensor_indices": [index], "std_s": std_s} for index in range(sensor_count)]


def _mirror_cases() -> list[dict]:
    rng = np.random.default_rng(20261213)
    compact_planar_array = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0]]
    cases = []
    for name, sensors, position, truth, std_s, common_offsets in (
        ("level_network_bird_above", LEVEL_POINT_NODES, [35.0, 20.0, 9.0], None, 3.0e-4, []),
        ("level_network_fix_on_mirror", LEVEL_POINT_NODES, [35.0, 20.0, -6.0], [35.0, 20.0, 9.0], 3.0e-4, []),
        (
            "level_network_ntp_clocks_per_node",
            LEVEL_POINT_NODES, [35.0, 20.0, 9.0], None, 1.0e-5, _per_sensor_offsets(NTP_OFFSET_STD_S, len(LEVEL_POINT_NODES)),
        ),
        (
            "tilted_km_network_gps",
            TILTED_POINT_NODES, [150.0, 260.0, 40.0], None, 1.0e-5, _per_sensor_offsets(GPS_OFFSET_STD_S, len(TILTED_POINT_NODES)),
        ),
        ("volumetric_layout_sees_the_mirror", VOLUMETRIC_NODES, [8.0, 14.0, 9.0], None, 1.0e-5, []),
        # One node: its clock and GPS position move every arrival alike, so
        # they leave the array's own geometry (and its mirror) as it was.
        (
            "compact_planar_array_one_node_offset",
            compact_planar_array, [3.0, 4.0, 2.0], None, 5.0e-6,
            [{"sensor_indices": [0, 1, 2, 3], "std_s": NTP_OFFSET_STD_S}, {"sensor_indices": [0, 1, 2, 3], "std_s": 3.0 / SOUND_SPEED_MPS}],
        ),
        # A tetrahedron under the same shared offsets still rules its mirror out
        # (independent per-sensor stds of 2 ms would not).
        (
            "compact_tetrahedron_one_node_offset",
            [[0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.03, 0.052, 0.0], [0.03, 0.017, 0.049]], [3.0, 4.0, 2.0], None, 5.0e-6,
            [{"sensor_indices": [0, 1, 2, 3], "std_s": NTP_OFFSET_STD_S}, {"sensor_indices": [0, 1, 2, 3], "std_s": 3.0 / SOUND_SPEED_MPS}],
        ),
        ("collinear_layout_ring", COLLINEAR_NODES, [50.0, 25.0, 4.0], None, 1.0e-4, []),
        ("two_sensors_ring", COLLINEAR_NODES[:2], [10.0, -5.0, 6.0], None, 1.0e-4, []),
        # 2 mm across a 120 m line, under c * 1e-4 s = 34 mm: still a line.
        (
            "near_collinear_within_timing_is_a_ring",
            [[0.0, 0.0, 1.5], [30.0, 0.002, 1.5], [70.0, -0.002, 1.501], [120.0, 0.0, 1.5]],
            [50.0, 25.0, 4.0], None, 1.0e-4, [],
        ),
        ("coincident_sensors_have_no_geometry", [[5.0, 5.0, 1.5]] * 3 + [[5.0, 5.001, 1.5]], [20.0, 10.0, 3.0], None, 1.0e-4, []),
    ):
        cases.append(
            {
                "name": name,
                "position_m": position,
                "sensor_positions_m": sensors,
                "relative_arrival_s": _arrivals(truth or position, sensors, rng, std_s * 0.5),
                "measurement_time_std_s": std_s,
                "common_offsets": common_offsets,
            }
        )
    return cases


def _matrix_or_none(matrix: np.ndarray | None) -> list[list[float]] | None:
    return None if matrix is None else [[float(value) for value in row] for row in matrix]


def build_fixture() -> dict:
    clock_cases = []
    for case in _clock_cases():
        covariance = clock_correlation_covariance_m2(
            position_m=case["position_m"],
            sensor_positions_m=case["sensor_positions_m"],
            tdoa_rows=[WeightedTdoaRow(**row) for row in case["tdoa_rows"]],
            additional_normal_matrix=np.asarray(case["additional_normal_matrix"]),
            sound_speed_mps=SOUND_SPEED_MPS,
            reference_time_std_s=REFERENCE_TIME_STD_S,
            measurement_time_std_s=case["measurement_time_std_s"],
            clock_index_by_sensor=case["clock_index_by_sensor"],
            clock_offset_std_s=case["clock_offset_std_s"],
        )
        clock_cases.append({**case, "covariance_m2": _matrix_or_none(covariance)})
    mirror_cases = []
    for case in _mirror_cases():
        covariance = plane_mirror_covariance_m2(sound_speed_mps=SOUND_SPEED_MPS, **case_inputs(case))
        mirror_cases.append({**case, "covariance_m2": _matrix_or_none(covariance)})
    return {
        "sound_speed_mps": SOUND_SPEED_MPS,
        "reference_time_std_s": REFERENCE_TIME_STD_S,
        "clock_correlation_cases": clock_cases,
        "plane_mirror_cases": mirror_cases,
    }


def case_inputs(case: dict) -> dict:
    return {
        **{key: case[key] for key in ("position_m", "sensor_positions_m", "relative_arrival_s", "measurement_time_std_s")},
        "common_offsets": [
            CommonArrivalOffset(sensor_indices=tuple(offset["sensor_indices"]), std_s=offset["std_s"])
            for offset in case["common_offsets"]
        ],
    }


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps(build_fixture(), indent=1) + "\n")
    print(f"wrote {FIXTURE_PATH}")
