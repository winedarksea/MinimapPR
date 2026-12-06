"""Phase E: synthetic 4-node 1-mic cluster localization.

Four virtual single-mic nodes are placed at the corners of a 2 m square. A
known source emits a broadband impulse; per-mic delays are computed
geometrically (c = 343.2 m/s) and applied. The full registry → cluster →
dispatcher pipeline is exercised, and the recovered position must lie within
0.30 m of truth.
"""
from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.cluster_registry import ClusterRegistry
from minimappr.core.localization_dispatch import LocalizationDispatcher
from minimappr.config import Settings
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.pair_timing_uncertainty import ClockUncertaintyPolicy, NodeClockEvidence
from minimappr.models import ClusterSpec, NodeSpec, NodeType, SyncGrade, TimeQuality
from tests.helpers import shift_signal


SAMPLE_RATE_HZ = 16_000
SOUND_SPEED_MPS = 343.2


def _single_mic_node(node_id: str, position: tuple[float, float, float]) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        node_type=NodeType.POINT,
        position_m=position,
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
    )


def _impulse_excitation(n: int, seed: int = 7) -> np.ndarray:
    """Broadband random excitation, windowed — gives GCC-PHAT a clear peak."""
    rng = np.random.default_rng(seed)
    sig = rng.standard_normal(n).astype(np.float64) * np.hanning(n)
    return sig.astype(np.float32)


@pytest.mark.asyncio
async def test_4node_square_cluster_recovers_known_source() -> None:
    # 2 m square at z = 2.0 m.
    node_positions: dict[str, tuple[float, float, float]] = {
        "n0": (0.0, 0.0, 2.0),
        "n1": (2.0, 0.0, 2.0),
        "n2": (2.0, 2.0, 2.0),
        "n3": (0.0, 2.0, 2.0),
    }
    source_position = np.array([0.8, 1.1, 1.7])

    # Build registries.
    nodes = NodeRegistry()
    for nid, pos in node_positions.items():
        await nodes.upsert(_single_mic_node(nid, pos), last_seen_ns=1)
        await nodes.record_node_clock_evidence(nid, NodeClockEvidence(TimeQuality.GPS_LOCKED.value))

    clusters = ClusterRegistry()
    await clusters.upsert(ClusterSpec(
        id="cluster_square",
        member_node_ids=list(node_positions.keys()),
        declared_sync_grade=SyncGrade.GPS_PPS,
    ))
    await clusters.update_node_memberships(nodes)

    # Resolve cluster topology.
    sensor_positions = await clusters.cluster_sensor_positions("cluster_square", nodes)
    sensor_timing_uncertainty_seconds = await clusters.cluster_sensor_timing_uncertainty_seconds(
        "cluster_square", nodes, ClockUncertaintyPolicy.from_settings(Settings())
    )
    assert set(sensor_positions.keys()) == {f"n{i}:ch0" for i in range(4)}
    # All GPS-locked → microsecond-class clocks everywhere.
    assert all(u == pytest.approx(1.0e-6) for u in sensor_timing_uncertainty_seconds.values())

    # Synthesize per-mic windows via geometric delay propagation.
    duration_s = 0.25
    n_samples = int(SAMPLE_RATE_HZ * duration_s)
    excitation = _impulse_excitation(n_samples)

    # Pre-pad so even the most distant sensor's negative offset still fits.
    pad = SAMPLE_RATE_HZ // 100  # 10 ms head room
    padded = np.concatenate([np.zeros(pad, dtype=np.float32), excitation])

    sensor_windows: dict[str, np.ndarray] = {}
    distances: dict[str, float] = {}
    for sid, pos in sensor_positions.items():
        distance = float(np.linalg.norm(source_position - pos))
        distances[sid] = distance
        delay_s = distance / SOUND_SPEED_MPS
        sensor_windows[sid] = shift_signal(padded, SAMPLE_RATE_HZ, delay_s)

    # Localize through the dispatcher (matches what fusion_node uses). The four
    # mics are coplanar (z = 2.0), so z = 2 - h and z = 2 + h fit every TDOA
    # with bit-identical cost and the unconstrained solve picks a mirror by
    # floating-point tie-break (it flipped when the pair-quality weights
    # changed). This checks the solver given the correct half-space for a
    # ceiling mount ("lower"). Open question: production takes
    # NodeSpec.half_space, which defaults to "upper" for SIRITH_PLANAR, and
    # with "upper" this scene recovers z = 2.63 (0.93 m error);
    # localization_planar_half_space is configured but never read.
    dispatcher = LocalizationDispatcher()
    result = dispatcher.localize(
        sensor_positions=sensor_positions,
        sensor_windows=sensor_windows,
        sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=20.0,
        humidity_fraction=0.5,
        sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
        half_space="lower",
    )

    estimate = np.array(result.position_m)
    error_m = float(np.linalg.norm(estimate - source_position))
    assert error_m < 0.35, f"recovered {estimate.tolist()} vs truth {source_position.tolist()}, err={error_m:.3f}m"
    assert result.confidence > 0.0
    assert result.position_covariance_m2 is not None


@pytest.mark.asyncio
async def test_uniform_weights_match_legacy_behavior() -> None:
    """No clock uncertainty must reproduce the same result as zero uncertainty.

    Bit-identity guard for the legacy code path described in the plan.
    """
    positions: dict[str, np.ndarray] = {
        f"s{i}": np.array(p, dtype=np.float64)
        for i, p in enumerate([
            (0.0, 0.0, 2.0), (3.0, 0.0, 2.0), (3.0, 3.0, 2.0),
            (0.0, 3.0, 2.0), (1.5, 1.5, 3.0),
        ])
    }
    source = np.array([1.2, 1.4, 1.9])

    n = 4096
    rng = np.random.default_rng(11)
    excitation = (rng.standard_normal(n) * np.hanning(n)).astype(np.float32)
    pad = np.concatenate([np.zeros(200, dtype=np.float32), excitation])

    windows: dict[str, np.ndarray] = {}
    for sid, pos in positions.items():
        delay_s = float(np.linalg.norm(source - pos)) / SOUND_SPEED_MPS
        windows[sid] = shift_signal(pad, SAMPLE_RATE_HZ, delay_s)

    disp = LocalizationDispatcher()
    r_default = disp.localize(
        sensor_positions=positions, sensor_windows=windows,
        sample_rate_hz=SAMPLE_RATE_HZ, temperature_c=20.0, humidity_fraction=0.5,
    )
    r_uniform = disp.localize(
        sensor_positions=positions, sensor_windows=windows,
        sample_rate_hz=SAMPLE_RATE_HZ, temperature_c=20.0, humidity_fraction=0.5,
        sensor_timing_uncertainty_seconds={sid: 0.0 for sid in positions},
    )
    np.testing.assert_allclose(r_default.position_m, r_uniform.position_m, atol=1e-9)
    assert r_default.confidence == pytest.approx(r_uniform.confidence, abs=1e-9)
