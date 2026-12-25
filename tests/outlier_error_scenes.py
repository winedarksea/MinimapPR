"""Pair delays with the errors a real site has, for scripts/measure_tdoa_outlier_scale.py.

``tests/pair_weight_scenes.py`` renders audio on a site whose sound speed and node
positions are known exactly. Real sites get both wrong, and over a long baseline
that makes every honest delay miss by milliseconds. Here the delays are computed,
not correlated, so many scenes with known errors are cheap; wrong peaks are drawn.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from minimappr.core.pair_timing_uncertainty import inverse_variance_pair_weight, solver_reference_time_std_seconds
from minimappr.core.tdoa_measurements import MAX_SELECTED_PAIR_COUNT, PairTdoaMeasurement
from tests.helpers import SIRITH_TETRA_SENSOR_OFFSETS_M

SAMPLE_RATE_HZ = 48_000
INTERPOLATION_FACTOR = 4
ASSUMED_SOUND_SPEED_MPS = 343.0
REFERENCE_STD_S = solver_reference_time_std_seconds(SAMPLE_RATE_HZ, INTERPOLATION_FACTOR)

SITE_DIAMETERS_M = (30, 100, 300, 1000)
# Nodes and microphones per node.
GEOMETRIES: dict[str, tuple[int, tuple[tuple[float, float, float], ...]]] = {
    "5 points": (5, ((0.0, 0.0, 0.0),)),
    "3 tetras": (3, tuple(SIRITH_TETRA_SENSOR_OFFSETS_M)),
}
CLOCK_STD_S = {"gps": 1.0e-6, "holdover": 1.0e-4, "ntp": 2.0e-3}
CLOCK_CLASSES = (*CLOCK_STD_S, "gps+ntp")
SOUND_SPEED_ERROR_FRACTION = 0.005  # about 3 C off
WIND_STD_MPS = 3.0  # per horizontal axis
NODE_POSITION_STD_M = 1.5  # per horizontal axis: a GPS-placed node
VERTICAL_POSITION_STD_M = 0.75
ENVIRONMENTS = {
    "exact": (),
    "sound speed": ("sound speed",),
    "wind": ("wind",),
    "position": ("position",),
    "all": ("sound speed", "wind", "position"),
}
ARRIVAL_JITTER_S = 10.0e-6
SAME_NODE_JITTER_SHARE = 0.2
SOURCE_RANGE_DIAMETERS = (0.2, 1.5)
# A wrong peak lies anywhere in most of the pair's own lag range.
WRONG_PEAK_LAG_SHARE = 0.8


@dataclass(frozen=True)
class OutlierSceneSpec:
    geometry: str
    diameter_m: int
    clock: str
    environment: str
    wrong_peak_rate: float
    seed: int


@dataclass
class OutlierScene:
    sensor_positions: dict[str, np.ndarray]
    sensor_node_ids: dict[str, str]
    sensor_clock_std_s: dict[str, float]
    measurements: list[PairTdoaMeasurement]
    source_m: np.ndarray
    aperture_m: float


def draw_outlier_scene(spec: OutlierSceneSpec) -> OutlierScene:
    """The same seed keeps layout, source and errors; only the named errors and wrong peaks are switched."""
    rng = np.random.default_rng([spec.seed, spec.diameter_m, *map(ord, spec.geometry)])
    count, offsets = GEOMETRIES[spec.geometry]
    angles = rng.uniform(0.0, 2.0 * np.pi) + np.arange(count) * 2.0 * np.pi / count + rng.uniform(-0.3, 0.3, count)
    radii = 0.5 * spec.diameter_m * rng.uniform(0.6, 1.0, count)
    nodes_m = np.column_stack((radii * np.cos(angles), radii * np.sin(angles), rng.uniform(1.5, 5.0, count)))
    source_range_m = spec.diameter_m * math.exp(rng.uniform(*np.log(SOURCE_RANGE_DIAMETERS)))
    azimuth = rng.uniform(0.0, 2.0 * np.pi)
    source_m = np.array([source_range_m * np.cos(azimuth), source_range_m * np.sin(azimuth), rng.uniform(1.0, 20.0)])

    drawn = ENVIRONMENTS[spec.environment]
    speed_draw, wind_draw = rng.standard_normal(), rng.standard_normal(2)
    position_draw, clock_draw = rng.standard_normal((count, 3)), rng.standard_normal(count)
    sound_speed_mps = ASSUMED_SOUND_SPEED_MPS * (1.0 + SOUND_SPEED_ERROR_FRACTION * speed_draw * ("sound speed" in drawn))
    wind_mps = np.append(WIND_STD_MPS * wind_draw, 0.0) * ("wind" in drawn)
    moved_m = position_draw * (NODE_POSITION_STD_M, NODE_POSITION_STD_M, VERTICAL_POSITION_STD_M) * ("position" in drawn)
    names = ("gps", "ntp") if spec.clock == "gps+ntp" else (spec.clock,)
    clock_std_s = [CLOCK_STD_S[names[node % len(names)]] for node in range(count)]

    positions, node_ids, stated_clock_s, arrival_s, jitter_s = {}, {}, {}, {}, {}
    for node, (channel, offset) in itertools.product(range(count), enumerate(offsets)):
        sensor = f"node-{node}:{channel}"
        positions[sensor], node_ids[sensor] = nodes_m[node] + np.asarray(offset), f"node-{node}"
        stated_clock_s[sensor] = clock_std_s[node]
        path_m = positions[sensor] + moved_m[node] - source_m
        distance_m = float(np.linalg.norm(path_m))
        arrival_s[sensor] = distance_m / (sound_speed_mps + float(wind_mps @ path_m) / distance_m) + clock_std_s[node] * clock_draw[node]
        jitter_s[sensor] = ARRIVAL_JITTER_S * rng.standard_normal()

    pairs = list(itertools.combinations(sorted(positions), 2))
    same = [pair for pair in pairs if node_ids[pair[0]] == node_ids[pair[1]]]
    cross = [pair for pair in pairs if node_ids[pair[0]] != node_ids[pair[1]]]
    kept = rng.permutation(len(cross))[: MAX_SELECTED_PAIR_COUNT - len(same)]
    measurements = []
    for a, b in (*same, *(cross[index] for index in sorted(kept))):
        same_node = node_ids[a] == node_ids[b]
        quality, wrong_draw, lag_draw = rng.uniform(0.3, 0.9), rng.random(), rng.uniform(-1.0, 1.0)
        delay_s = arrival_s[a] - arrival_s[b] + (jitter_s[a] - jitter_s[b]) * (SAME_NODE_JITTER_SHARE if same_node else 1.0)
        if not same_node and wrong_draw < spec.wrong_peak_rate:
            lag_range_s = float(np.linalg.norm(positions[a] - positions[b])) / ASSUMED_SOUND_SPEED_MPS
            delay_s = WRONG_PEAK_LAG_SHARE * lag_range_s * lag_draw
        measurements.append(
            PairTdoaMeasurement(
                sensor_a=a, sensor_b=b, tdoa_seconds=delay_s, correlation_peak=quality,
                weight=inverse_variance_pair_weight(
                    measurement_quality=quality,
                    timing_uncertainty_seconds=0.0 if same_node else math.hypot(stated_clock_s[a], stated_clock_s[b]),
                    reference_time_std_seconds=REFERENCE_STD_S,
                ),
            )
        )
    stacked = np.vstack(list(positions.values()))
    aperture_m = float(np.max(np.linalg.norm(stacked[:, None] - stacked[None], axis=2)))
    return OutlierScene(positions, node_ids, stated_clock_s, measurements, source_m, aperture_m)
