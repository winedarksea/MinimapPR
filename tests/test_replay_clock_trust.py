"""A bundle replay reaches the live capture's clock-trust decision
(sim/replay_clock.py, core/cross_node_timing_trust.py): skew is judged against
the recorded timeline, not the replay's wall clock."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable
from minimappr.core.cross_node_timing_trust import MAX_TRUSTED_NODE_CLOCK_SKEW_NS
from minimappr.models import IngestFrameRequest, TimeQuality
from minimappr.utils.audio import encode_pcm16le_b64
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


@pytest.mark.asyncio
async def test_live_frame_after_a_replay_is_judged_against_the_wall_clock(tmp_path: Path) -> None:
    bundle = load_bundle(await _build_synthetic_bundle(tmp_path))
    _recorded_as_free_running(bundle, skewed_node_offset_ns=0)
    fusion, storage, _ = await build_fusion_for_bundle(
        bundle,
        tmp_path / "replay",
        overrides={"trigger_rms": 0.006, "classification_window_seconds": 1.0},
        classifier=_StubToneClassifier(),
    )
    try:
        assert await replay_bundle(fusion, bundle) > 0
        assert fusion._ingest_processor.clock_trust_receipt_ns is None
        live_node = bundle.manifest["nodes"][0]
        live_node_spec = next(
            runtime.spec for runtime in await fusion.registry.list_nodes() if runtime.spec.id == live_node["node_id"]
        )

        async def ingest_live_frame(start_time_ns: int) -> frozenset[str]:
            samples = np.zeros((len(live_node["channel_sensor_ids"]), 1024), dtype=np.float32)
            await fusion.ingest(
                IngestFrameRequest(
                    node=live_node_spec,
                    frame={
                        "start_time_ns": start_time_ns,
                        "sample_rate_hz": live_node["sample_rate_hz"],
                        "channels": samples.shape[0],
                        "encoding": "pcm16le",
                        "samples_b64": encode_pcm16le_b64(samples),
                        "sequence": 1_000_000,
                        "time_quality": TimeQuality.FREE_RUNNING.value,
                    },
                )
            )
            return await fusion.registry.cross_node_untrusted_sensor_ids()

        # Packet time on the 2025 capture timeline: in range during the
        # replay, months off against today's wall clock.
        assert set(live_node["channel_sensor_ids"]) <= await ingest_live_frame(int(live_node["audio_start_time_ns"]))
        assert not set(live_node["channel_sensor_ids"]) & await ingest_live_frame(time.time_ns())
    finally:
        await fusion.stop()
        await storage.close()
