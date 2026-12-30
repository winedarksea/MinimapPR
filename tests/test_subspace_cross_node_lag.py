"""SRP/MUSIC/ESPRIT search a cross-node pair over its own baseline / c.

The long-range ladder (three tetras on an 80 m triangle) found the Python
Cartesian localizers holding cross-node pairs to ``localization_max_tau_seconds``
(20 ms, 6.9 m of path) while true lags reach 230 ms: every pair aliased onto a
wrong lag and faint howls solved 27-164 deg off, where the sidecar (whose
``pair_max_tau_s`` is the pair's baseline / c plus a clock margin) was within ~1 deg.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.core.sound_speed import speed_of_sound_mps
from tests.tdoa_solver_parity_cases import SIRITH_TETRA_OFFSETS_M

pytestmark = pytest.mark.parity

SAMPLE_RATE_HZ = 16_000
TEMPERATURE_C = 18.0
HUMIDITY_FRACTION = 0.6
# The ladder's triangle (80 m sides, centred on the origin).
NODE_ORIGINS_M = {
    "tetra-a": (0.0, 46.188, 1.5),
    "tetra-b": (-40.0, -23.094, 1.5),
    "tetra-c": (40.0, -23.094, 1.5),
}
SOURCE_M = np.asarray([22.0, -249.0, 3.0])


def _scene(rng: np.random.Generator):
    sensor_positions: dict[str, np.ndarray] = {}
    sensor_node_ids: dict[str, str] = {}
    for node_id, origin in NODE_ORIGINS_M.items():
        for index, offset in enumerate(SIRITH_TETRA_OFFSETS_M):
            sensor_id = f"{node_id}:ch{index}"
            sensor_positions[sensor_id] = np.asarray(origin) + np.asarray(offset)
            sensor_node_ids[sensor_id] = node_id
    sound_speed_mps = speed_of_sound_mps(temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION)
    call = rng.normal(0.0, 1.0, int(0.4 * SAMPLE_RATE_HZ))
    padded = np.concatenate([np.zeros(int(0.3 * SAMPLE_RATE_HZ)), call, np.zeros(int(0.3 * SAMPLE_RATE_HZ))])
    spectrum = np.fft.rfft(padded)
    frequencies_hz = np.fft.rfftfreq(padded.size, 1.0 / SAMPLE_RATE_HZ)
    nearest_m = min(float(np.linalg.norm(SOURCE_M - position)) for position in sensor_positions.values())
    windows = {
        sensor_id: np.fft.irfft(
            spectrum
            * np.exp(-2j * np.pi * frequencies_hz * (float(np.linalg.norm(SOURCE_M - position)) - nearest_m) / sound_speed_mps),
            n=padded.size,
        )
        + rng.normal(0.0, 0.05, padded.size)
        for sensor_id, position in sensor_positions.items()
    }
    return sensor_positions, sensor_node_ids, windows


def _bearing_error_deg(position_m) -> float:
    centroid_m = np.mean([np.asarray(origin) for origin in NODE_ORIGINS_M.values()], axis=0)
    claimed = math.degrees(math.atan2(position_m[1] - centroid_m[1], position_m[0] - centroid_m[0]))
    truth = math.degrees(math.atan2(SOURCE_M[1] - centroid_m[1], SOURCE_M[0] - centroid_m[0]))
    return abs((claimed - truth + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("algorithm", ["srp_phat", "music", "esprit"])
def test_cross_node_solve_over_an_80_m_triangle_finds_the_bearing(algorithm: str) -> None:
    sensor_positions, sensor_node_ids, windows = _scene(np.random.default_rng(3))
    localizer = build_localizer_from_settings(Settings()).algorithms[algorithm]
    result = localizer.localize(
        sensor_positions, windows, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION, sensor_node_ids=sensor_node_ids
    )
    assert _bearing_error_deg(result.position_m) < 1.0
    assert np.linalg.norm(np.asarray(result.position_m[:2]) - SOURCE_M[:2]) < 10.0


def test_builder_lifts_the_cross_node_lag_only_when_cross_node_tdoa_is_on() -> None:
    on = build_localizer_from_settings(Settings())
    off = build_localizer_from_settings(Settings(localization_cross_node_tdoa_enabled=False))
    for name in ("gcc_phat", "srp_phat", "music", "esprit"):
        margin = CrossNodeClockSearchMargin.from_settings(Settings())
        assert on.algorithms[name].cross_node_tdoa_enabled is True, name
        assert off.algorithms[name].cross_node_tdoa_enabled is False, name
        assert on.algorithms[name].cross_node_clock_search_margin == margin, name
        assert off.algorithms[name].cross_node_clock_search_margin == margin, name
