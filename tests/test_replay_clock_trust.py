"""A bundle replay reaches the live capture's clock-trust decision
(sim/replay_clock.py, core/cross_node_timing_trust.py): skew is judged against
the recorded timeline, not the replay's wall clock."""

from __future__ import annotations

from pathlib import Path

import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable
from minimappr.core.cross_node_timing_trust import MAX_TRUSTED_NODE_CLOCK_SKEW_NS
from minimappr.models import TimeQuality
from minimappr.sim.replay import build_fusion_for_bundle, replay_bundle
from minimappr.sim.replay_clock import UnreportedBundleClockError
from minimappr.sim.sim_scenario_scoring import drain_fusion_queues
from tests.test_calibration_harness_synthetic import _StubToneClassifier, _build_synthetic_bundle

SKEWED_NODE_ID = "node-b"


def _recorded_as_free_running(bundle, *, skewed_node_offset_ns: int) -> None:
    """Rewrite the bundle's recorded frames as FREE_RUNNING; `node-b`'s packet
    clock additionally sits `skewed_node_offset_ns` from the capture timeline."""
    original = bundle.node_frame_timing

    def node_frame_timing(node_id: str) -> NodeFrameTimingTable:
        table = original(node_id)
        offset_ns = skewed_node_offset_ns if node_id == SKEWED_NODE_ID else 0
        frames = tuple(
            frame._replace(time_quality=TimeQuality.FREE_RUNNING.value, start_time_ns=frame.start_time_ns + offset_ns)
            for frame in table.frames
        )
        return NodeFrameTimingTable(node_id=table.node_id, sample_rate_hz=table.sample_rate_hz, frames=frames)

    bundle.node_frame_timing = node_frame_timing


async def _replay(tmp_path: Path, *, skewed_node_offset_ns: int):
    bundle = load_bundle(await _build_synthetic_bundle(tmp_path))
    _recorded_as_free_running(bundle, skewed_node_offset_ns=skewed_node_offset_ns)
    fusion, storage, _ = await build_fusion_for_bundle(
        bundle,
        tmp_path / "replay",
        overrides={"trigger_rms": 0.006, "classification_window_seconds": 1.0},
        classifier=_StubToneClassifier(),
    )
    try:
        assert await replay_bundle(fusion, bundle) > 0
        await drain_fusion_queues(fusion)
        return fusion._metrics, await fusion.registry.cross_node_untrusted_sensor_ids()
    finally:
        await fusion.stop()
        await storage.close()


@pytest.mark.asyncio
async def test_free_running_bundle_with_in_range_skew_keeps_cross_node_pairs(tmp_path: Path) -> None:
    # The capture is from Feb 2025: against the replay's wall clock every node
    # would read as skewed by months and lose all its cross-node pairs.
    metrics, untrusted = await _replay(tmp_path, skewed_node_offset_ns=0)
    assert untrusted == frozenset()
    assert metrics.localization_cross_node_pairs_untrusted_clock_excluded_count == 0
    assert metrics.localization_tier_full_3d_count + metrics.localization_tier_2d_count > 0


@pytest.mark.asyncio
async def test_free_running_bundle_skewed_at_capture_stays_untrusted(tmp_path: Path) -> None:
    metrics, untrusted = await _replay(tmp_path, skewed_node_offset_ns=2 * MAX_TRUSTED_NODE_CLOCK_SKEW_NS)
    # Same decision as live; its audio also lands on its own (skewed) packet
    # time, as it would live, so it shares no window with node-a.
    del metrics
    assert untrusted == frozenset(f"{SKEWED_NODE_ID}:ch{index}" for index in range(4))


@pytest.mark.asyncio
async def test_real_bundle_with_no_recorded_clock_class_needs_an_explicit_one(tmp_path: Path) -> None:
    # The synthetic capture records frames with no clock class (like a real
    # pre-table capture, and unlike a simulator bundle): never silently GPS.
    bundle = load_bundle(await _build_synthetic_bundle(tmp_path))
    fusion, storage, _ = await build_fusion_for_bundle(
        bundle, tmp_path / "replay", overrides={}, classifier=_StubToneClassifier()
    )
    try:
        with pytest.raises(UnreportedBundleClockError):
            await replay_bundle(fusion, bundle)
    finally:
        await fusion.stop()
        await storage.close()
