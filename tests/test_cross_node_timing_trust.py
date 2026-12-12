"""A FREE_RUNNING clock skewed past trust (incl. receipt-retimed frames) joins
no cross-node TDOA pair; its within-node pairs stay (core/cross_node_timing_trust.py)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.config import Settings
from minimappr.core import onset_srp_clustering as onset_module
from minimappr.core.cross_node_timing_trust import (
    MAX_TRUSTED_NODE_CLOCK_SKEW_NS,
    MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS,
    cross_node_pair_admitted,
    cross_node_timing_untrusted,
    admitted_pairs_among,
    refused_cross_node_pairs,
    trusted_reference_sensor,
)
from minimappr.core.fusion_node import FusionMetrics, FusionNode
from minimappr.core.localization import LocalizationEngine, gcc_phat
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.pair_timing_uncertainty import NodeClockEvidence, node_clock_evidence_from_frame
from minimappr.core.tdoa_measurements import (
    PairMeasurementStats,
    PairTdoaMeasurement,
    measure_pair_tdoas,
    solve_reference_tdoas,
)
from minimappr.models import LocalizationResult, NodeSpec, NodeType, TimeQuality
from minimappr.sim.synthetic_entity_scenarios import SYNTHETIC_ENTITY_SCENARIOS, _sensor_positions, render_node_audio

from tests.helpers import synthesize_multinode_windows

SAMPLE_RATE_HZ = 48_000
SOUND_SPEED_MPS = 343.2
SERVER_NOW_NS = 1_764_000_000_000_000_000
TETRA_CHANNELS = 4
TWO_NODE_ORIGINS_M = {"node-a": (0.0, 0.0, 0.0), "node-b": (12.0, 0.0, 0.0)}


def _two_tetra_scene(seed: int, source_m=(6.0, 5.0, 1.0)):
    rng = np.random.default_rng(seed)
    signal = rng.normal(0.0, 0.3, size=int(0.4 * SAMPLE_RATE_HZ)).astype(np.float32)
    return synthesize_multinode_windows(
        signal,
        SAMPLE_RATE_HZ,
        source_position_m=source_m,
        node_origins_m=TWO_NODE_ORIGINS_M,
        tetra_node_ids=tuple(TWO_NODE_ORIGINS_M),
        sound_speed_mps=SOUND_SPEED_MPS,
    )


def _node_b_sensors(node_ids: dict[str, str]) -> frozenset[str]:
    return frozenset(sensor_id for sensor_id, node_id in node_ids.items() if node_id == "node-b")


def _is_cross_node(pair, node_ids: dict[str, str]) -> bool:
    return node_ids[pair[0]] != node_ids[pair[1]]


@pytest.mark.parametrize(
    ("time_quality", "skew_ns", "expected"),
    [
        (TimeQuality.FREE_RUNNING, MAX_TRUSTED_NODE_CLOCK_SKEW_NS + 1, True),
        (TimeQuality.FREE_RUNNING, -(MAX_TRUSTED_NODE_CLOCK_SKEW_NS + 1), True),
        (TimeQuality.FREE_RUNNING, 1_000_000_000, False),
        (TimeQuality.GPS_LOCKED, MAX_TRUSTED_NODE_CLOCK_SKEW_NS * 10, False),
        (TimeQuality.NTP_DISCIPLINED, MAX_TRUSTED_NODE_CLOCK_SKEW_NS * 10, False),
    ],
)
def test_only_a_skewed_free_running_clock_is_untrusted_across_nodes(time_quality, skew_ns, expected) -> None:
    assert (
        cross_node_timing_untrusted(
            time_quality=time_quality,
            frame_start_time_ns=SERVER_NOW_NS + skew_ns,
            server_received_ns=SERVER_NOW_NS,
        )
        is expected
    )


def test_pair_admission_refuses_only_cross_node_pairs_with_an_untrusted_sensor() -> None:
    node_ids = {"a0": "node-a", "a1": "node-a", "b0": "node-b", "b1": "node-b", "c0": "node-c"}
    untrusted = frozenset({"b0", "b1"})

    def admitted(sensor_a: str, sensor_b: str) -> bool:
        return cross_node_pair_admitted(
            sensor_a, sensor_b, sensor_node_ids=node_ids, cross_node_untrusted_sensor_ids=untrusted
        )

    assert admitted("b0", "b1")  # within the untrusted node
    assert admitted("a0", "a1")
    assert admitted("a0", "c0")  # healthy cross-node pair
    assert not admitted("a0", "b0")
    assert not admitted("b1", "c0")


def test_pair_admission_fails_closed_without_node_membership() -> None:
    untrusted = frozenset({"b0"})
    with pytest.raises(ValueError):
        cross_node_pair_admitted("a0", "b0", sensor_node_ids=None, cross_node_untrusted_sensor_ids=untrusted)
    with pytest.raises(ValueError):
        cross_node_pair_admitted(
            "a0", "b0", sensor_node_ids={"b0": "node-b"}, cross_node_untrusted_sensor_ids=untrusted
        )
    # Nothing untrusted (or neither sensor untrusted): membership is not needed.
    assert cross_node_pair_admitted("a0", "b0", sensor_node_ids=None, cross_node_untrusted_sensor_ids=None)
    assert cross_node_pair_admitted("a0", "a1", sensor_node_ids=None, cross_node_untrusted_sensor_ids=untrusted)


def test_refused_pairs_are_counted_once_per_pair() -> None:
    node_ids = {"a0": "node-a", "a1": "node-a", "b0": "node-b"}
    refused = refused_cross_node_pairs(["a0", "a0", "b0"], node_ids, node_ids, frozenset({"b0"}))
    assert refused == {frozenset({"a0", "b0"}), frozenset({"a1", "b0"})}


def test_reference_group_is_the_one_with_the_most_usable_pairs() -> None:
    node_ids = {"a0": "node-a", "b0": "node-b", "b1": "node-b", "b2": "node-b"}
    untrusted = frozenset({"b0", "b1", "b2"})
    energies = {"a0": 1.0, "b0": 3.0, "b1": 2.0, "b2": 2.5}
    sensor_ids = sorted(node_ids)
    pairs = admitted_pairs_among(sensor_ids, node_ids, untrusted)
    # A trusted singleton has nothing to pair with; node b's own array does.
    assert trusted_reference_sensor(sensor_ids, energies, pairs, untrusted) == "b0"
    # Equal usable pairs: the trusted group wins over the louder untrusted one.
    node_ids.update({"a1": "node-a", "a2": "node-a"})
    energies.update({"a1": 1.0, "a2": 1.0})
    sensor_ids = sorted(node_ids)
    pairs = admitted_pairs_among(sensor_ids, node_ids, untrusted)
    assert node_ids[trusted_reference_sensor(sensor_ids, energies, pairs, untrusted)] == "node-a"


def test_reference_needs_a_sensor() -> None:
    with pytest.raises(ValueError):
        trusted_reference_sensor([], {}, [], None)


def test_firmware_freerunning_spelling_parses_as_free_running() -> None:
    from minimappr.models import AudioFrameIn

    frame = AudioFrameIn(
        start_time_ns=1, sample_rate_hz=16_000, channels=1, encoding="pcm16le", samples_b64="AAA=",
        time_quality="freerunning",  # exact minimap_node_core timeQualityToWire string
    )
    assert frame.time_quality is TimeQuality.FREE_RUNNING
    assert cross_node_timing_untrusted(
        time_quality=frame.time_quality,
        frame_start_time_ns=SERVER_NOW_NS - 2 * MAX_TRUSTED_NODE_CLOCK_SKEW_NS,
        server_received_ns=SERVER_NOW_NS,
    )


def test_skew_limit_matches_the_sidecar_constant() -> None:
    rust_source = (Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar/src/dsp_preprocess.rs").read_text()
    match = re.search(r"MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS: f64 = ([0-9.]+);", rust_source)
    assert match is not None
    assert float(match.group(1)) == MAX_TRUSTED_NODE_CLOCK_SKEW_SECONDS


@pytest.mark.asyncio
async def test_registry_flags_every_sensor_of_an_untrusted_node_only() -> None:
    registry = NodeRegistry()
    for node_id, origin in TWO_NODE_ORIGINS_M.items():
        await registry.upsert(
            NodeSpec(
                id=node_id,
                node_type=NodeType.SIRITH_TETRA,
                position_m=origin,
                sensor_offsets_m=[(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, 0.05, 0.0), (0.0, 0.0, 0.05)],
                capabilities=["audio"],
            ),
            last_seen_ns=SERVER_NOW_NS,
        )
    await registry.record_node_clock_evidence("node-a", NodeClockEvidence(TimeQuality.FREE_RUNNING.value))
    await registry.record_node_clock_evidence(
        "node-b", node_clock_evidence_from_frame(TimeQuality.FREE_RUNNING, None, cross_node_timing_untrusted=True)
    )
    untrusted = await registry.cross_node_untrusted_sensor_ids()
    node_ids = await registry.sensor_node_ids()
    assert untrusted == frozenset(sid for sid, node_id in node_ids.items() if node_id == "node-b")
    assert len(untrusted) == TETRA_CHANNELS


def _measure(positions, windows, node_ids, untrusted):
    stats = PairMeasurementStats()
    measurements = measure_pair_tdoas(
        sensor_positions=positions,
        sensor_windows=windows,
        sensor_ids=sorted(positions),
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=SOUND_SPEED_MPS,
        max_tau_s=0.02,
        interpolation_factor=4,
        sensor_timing_uncertainty_seconds=None,
        gcc_phat_function=gcc_phat,
        sensor_node_ids=node_ids,
        cross_node_search=CrossNodeClockSearchMargin(),
        stats=stats,
        cross_node_untrusted_sensor_ids=untrusted,
    )
    return measurements, stats


def test_measured_pairs_drop_the_untrusted_nodes_cross_pairs_and_keep_its_own() -> None:
    positions, windows, node_ids = _two_tetra_scene(23)
    healthy, healthy_stats = _measure(positions, windows, node_ids, None)
    assert healthy_stats.cross_node_pairs_measured == TETRA_CHANNELS * TETRA_CHANNELS
    assert healthy_stats.cross_node_pairs_untrusted_clock_excluded == 0

    measurements, stats = _measure(positions, windows, node_ids, _node_b_sensors(node_ids))
    pairs = [(m.sensor_a, m.sensor_b) for m in measurements]
    assert not any(_is_cross_node(pair, node_ids) for pair in pairs)
    assert stats.cross_node_pairs_measured == 0
    assert stats.cross_node_pairs_untrusted_clock_excluded == TETRA_CHANNELS * TETRA_CHANNELS
    intra_pairs_per_node = TETRA_CHANNELS * (TETRA_CHANNELS - 1) // 2
    assert sum(node_ids[a] == "node-b" for a, _ in pairs) == intra_pairs_per_node
    assert sum(node_ids[a] == "node-a" for a, _ in pairs) == intra_pairs_per_node


def test_engine_3d_and_2d_solves_report_excluded_pairs() -> None:
    positions, windows, node_ids = _two_tetra_scene(29)
    untrusted = _node_b_sensors(node_ids)
    engine = LocalizationEngine(max_tau_s=0.02, interp_factor=8, cross_node_search=CrossNodeClockSearchMargin())

    solved_3d = engine.localize(
        positions, windows, SAMPLE_RATE_HZ, 20.0, 0.5,
        sensor_node_ids=node_ids, cross_node_untrusted_sensor_ids=untrusted,
    )
    assert solved_3d.cross_node_pairs_measured == 0
    assert solved_3d.cross_node_pairs_untrusted_clock_excluded == TETRA_CHANNELS * TETRA_CHANNELS
    # The reference-relative delays never bridge the untrusted node to the other one.
    assert {node_ids[sid] for sid in solved_3d.tdoa_s} <= {node_ids[solved_3d.reference_sensor]}

    solved_2d = engine.localize_2d(
        positions, windows, SAMPLE_RATE_HZ, 20.0, 0.5,
        sensor_node_ids=node_ids, cross_node_untrusted_sensor_ids=untrusted,
    )
    assert solved_2d.cross_node_pairs_measured == 0
    assert solved_2d.cross_node_pairs_untrusted_clock_excluded == TETRA_CHANNELS

    healthy_2d = engine.localize_2d(positions, windows, SAMPLE_RATE_HZ, 20.0, 0.5, sensor_node_ids=node_ids)
    assert healthy_2d.cross_node_pairs_measured == TETRA_CHANNELS
    assert healthy_2d.cross_node_pairs_untrusted_clock_excluded == 0


def test_2d_reference_comes_from_the_trusted_group_when_the_loudest_sensor_is_untrusted() -> None:
    # Node b is loudest and untrusted: with it as the reference every pair to
    # node a and node c was refused, leaving node b's own array (fix ~(4, 4)).
    origins = {"node-a": (0.0, 0.0, 0.0), "node-b": (12.0, 0.0, 0.0), "node-c": (0.0, 12.0, 0.0)}
    truth_xy = np.asarray([6.0, 5.0])
    signal = np.random.default_rng(31).normal(0.0, 0.3, size=int(0.4 * SAMPLE_RATE_HZ)).astype(np.float32)
    positions, windows, node_ids = synthesize_multinode_windows(
        signal, SAMPLE_RATE_HZ, source_position_m=(6.0, 5.0, 0.0), node_origins_m=origins,
        tetra_node_ids=tuple(origins), sound_speed_mps=SOUND_SPEED_MPS,
    )
    loudest_node_gain = 3.0
    windows = {
        sid: (window * loudest_node_gain if node_ids[sid] == "node-b" else window) for sid, window in windows.items()
    }
    engine = LocalizationEngine(max_tau_s=0.02, interp_factor=8, cross_node_search=CrossNodeClockSearchMargin())
    healthy = engine.localize_2d(positions, windows, SAMPLE_RATE_HZ, 20.0, 0.5, sensor_node_ids=node_ids)
    gated = engine.localize_2d(
        positions, windows, SAMPLE_RATE_HZ, 20.0, 0.5,
        sensor_node_ids=node_ids, cross_node_untrusted_sensor_ids=_node_b_sensors(node_ids),
    )
    assert node_ids[gated.reference_sensor] != "node-b"
    assert gated.cross_node_pairs_measured == TETRA_CHANNELS  # node a <-> node c
    assert np.linalg.norm(np.asarray(gated.position_m[:2]) - truth_xy) < 0.25
    assert np.linalg.norm(np.asarray(healthy.position_m[:2]) - truth_xy) < 0.25
    assert gated.confidence >= 0.9 * healthy.confidence


def test_reference_delays_skip_a_group_the_pair_graph_does_not_connect() -> None:
    measurements = [
        PairTdoaMeasurement("a0", "a1", 1.0e-4, 1.0, 1.0),
        PairTdoaMeasurement("b0", "b1", 2.0e-4, 1.0, 1.0),
    ]
    delays = solve_reference_tdoas(measurements=measurements, sensor_ids=["a0", "a1", "b0", "b1"], reference_sensor="a0")
    assert set(delays) == {"a1"}
    assert delays["a1"] == pytest.approx(-1.0e-4)


def test_fusion_folds_excluded_pairs_into_its_funnel_counter() -> None:
    host = SimpleNamespace(_metrics=FusionMetrics())
    result = LocalizationResult(
        position_m=(0.0, 0.0, 0.0), confidence=0.5, gdop=1.0, reference_sensor="a0", tdoa_s={},
        cross_node_pairs_measured=0, cross_node_pairs_untrusted_clock_excluded=16,
    )
    FusionNode._record_cross_node_pair_stats(host, result)
    FusionNode._record_cross_node_pair_stats(host, result)
    assert host._metrics.localization_cross_node_pairs_untrusted_clock_excluded_count == 32


def test_onset_frames_never_correlate_an_untrusted_node_across_nodes(monkeypatch) -> None:
    scenario = next(s for s in SYNTHETIC_ENTITY_SCENARIOS if s.name == "one_bird_two_bouts")
    onset_rate_hz = 16_000
    audio = render_node_audio(scenario, onset_rate_hz, 0)
    node_positions = _sensor_positions(scenario)
    start, stop = int(0.7 * onset_rate_hz), int(2.2 * onset_rate_hz)
    signals, positions, node_ids = {}, {}, {}
    for node, channels in audio.items():
        for index in range(channels.shape[0]):
            sensor = f"{node}:ch{index}"
            signals[sensor] = channels[index, start:stop]
            positions[sensor] = node_positions[node][index]
            node_ids[sensor] = node
    untrusted_node = sorted(set(node_ids.values()))[0]
    untrusted = frozenset(sid for sid, node in node_ids.items() if node == untrusted_node)

    frames = []
    original_build_frame = onset_module._build_frame

    def recording_build_frame(*args, **kwargs):
        frame = original_build_frame(*args, **kwargs)
        if frame is not None:
            frames.append(frame)
        return frame

    monkeypatch.setattr(onset_module, "_build_frame", recording_build_frame)

    def run(cross_node_untrusted_sensor_ids):
        frames.clear()
        return onset_module.localize_onset_clusters(
            sensor_signals=signals,
            sensor_positions=positions,
            sensor_node_ids=node_ids,
            sample_rate_hz=onset_rate_hz,
            sound_speed_mps=SOUND_SPEED_MPS,
            config=Settings().onset_srp_clustering_config(),
            interpolation_factor=4,
            far_field_default_range_m=50.0,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        )

    healthy = run(None)
    assert healthy.cross_node_pairs_untrusted_clock_excluded == 0
    assert any(
        _is_cross_node((curve.sensor_a, curve.sensor_b), node_ids) and curve.sensor_b in untrusted
        for frame in frames
        for curve in frame.curves
    )

    gated = run(untrusted)
    assert gated.cross_node_pairs_untrusted_clock_excluded > 0
    curves = [(curve.sensor_a, curve.sensor_b) for frame in frames for curve in frame.curves]
    assert not any(_is_cross_node(pair, node_ids) and (set(pair) & untrusted) for pair in curves)
    # The untrusted node still contributes its own within-node curves.
    assert any(not _is_cross_node(pair, node_ids) and pair[0] in untrusted for pair in curves)
