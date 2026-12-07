"""Same-node GCC-PHAT pairs must search no wider than baseline / c.

Live (2026-12-07, sirith-tetra-6b9b) the 2D tier reported same-node TDOAs of
0.2–19 ms on a 5 cm array whose physical maximum is ~155 µs: ``localize_2d``
searched every same-node pair over the ±20 ms global ceiling, so a strong echo
or interferer outside the physical window won the peak.
"""

from __future__ import annotations

import numpy as np

from minimappr.core.localization import LocalizationEngine
from tests.helpers import shift_signal

SAMPLE_RATE_HZ = 48_000
SOUND_SPEED_MPS = 343.2
# Three base mics of the Sirith tetra (sensor_offsets_m ch0..ch2), z = 0.
TETRA_BASE_OFFSETS_M = {
    "node-a:ch0": (-0.016238, 0.025, 0.0),
    "node-a:ch1": (0.027063, 0.0, 0.0),
    "node-a:ch2": (-0.016238, -0.025, 0.0),
}
SPURIOUS_ECHO_DELAY_S = 0.004
SPURIOUS_ECHO_GAIN = 3.0


def test_localize_2d_same_node_pairs_ignore_peaks_beyond_the_physical_baseline() -> None:
    rng = np.random.default_rng(7)
    source = rng.normal(0.0, 0.3, size=int(0.4 * SAMPLE_RATE_HZ)).astype(np.float32)
    source_direction = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
    positions = {sid: np.asarray(p, dtype=np.float64) for sid, p in TETRA_BASE_OFFSETS_M.items()}
    windows = {
        sid: shift_signal(source, SAMPLE_RATE_HZ, -float(np.dot(p, source_direction)) / SOUND_SPEED_MPS)
        for sid, p in positions.items()
    }
    # A louder copy 4 ms late on every non-reference channel: plain ±20 ms
    # search locks onto it; the physical window cannot contain it.
    reference_sensor = sorted(positions)[0]
    for sid in positions:
        if sid != reference_sensor:
            windows[sid] = windows[sid] + SPURIOUS_ECHO_GAIN * shift_signal(windows[sid], SAMPLE_RATE_HZ, SPURIOUS_ECHO_DELAY_S)
    node_ids = {sid: "node-a" for sid in positions}

    result = LocalizationEngine(max_tau_s=0.02, interp_factor=8).localize_2d(
        positions, windows, SAMPLE_RATE_HZ, 20.0, 0.5, fixed_z_m=0.0, sensor_node_ids=node_ids
    )

    assert result.tdoa_s
    reference_position = positions[result.reference_sensor]
    for sensor_id, tdoa_s in result.tdoa_s.items():
        physical_limit_s = float(np.linalg.norm(positions[sensor_id] - reference_position)) / SOUND_SPEED_MPS + 1.0 / SAMPLE_RATE_HZ
        assert abs(tdoa_s) <= physical_limit_s, (sensor_id, tdoa_s, physical_limit_s)
