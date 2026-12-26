"""Omni-scan detections: the node's own clock quality, and their own delay statistic."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.node_latest_clock_quality import NodeLatestClockQuality
from minimappr.core.pipeline_realtime import DetectionDelaySource, PipelineRealtimeTracker
from minimappr.models import IngestFrameRequest, NodeSpec, NodeType, TimeQuality
from minimappr.utils.audio import encode_pcm16le_b64
from tests.test_fusion_node_omni_scan_and_method_stamping import T0_NS, _fusion, _scan

RATE_HZ = 16_000
FRAME_SAMPLES = 1_600
NS = 1_000_000_000


def _node(node_id: str, boot_count: int = 1) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
        metadata={"boot_count": boot_count},
    )


async def _send(fusion, node: NodeSpec, sequence: int, time_quality: str) -> None:
    first_sample = sequence * FRAME_SAMPLES
    response = await fusion.ingest(
        IngestFrameRequest(
            node=node,
            frame={
                "start_time_ns": T0_NS + first_sample * NS // RATE_HZ,
                "start_sample_index": first_sample,
                "end_sample_index": first_sample + FRAME_SAMPLES,
                "sample_rate_hz": RATE_HZ,
                "channels": 1,
                "encoding": "pcm16le",
                "samples_b64": encode_pcm16le_b64(np.zeros((1, FRAME_SAMPLES), dtype=np.float32)),
                "sequence": sequence,
                "time_quality": time_quality,
            },
        )
    )
    assert response.accepted


async def test_omni_detections_carry_the_nodes_latest_clock_quality(tmp_path: Path) -> None:
    fusion, storage, _registry = await _fusion(tmp_path, trigger_rms=1.0)
    locked, other = _node("locked"), _node("other")
    await _send(fusion, locked, 0, "free_running")
    await _send(fusion, locked, 2, "gps_locked")
    await _send(fusion, locked, 1, "free_running")  # sent before frame 2, delivered after it
    await _send(fusion, other, 0, "ntp_disciplined")

    await fusion.ingest_continuous_scan_result(_scan(locked))
    detections = await storage.list_detections(limit=10)
    assert [detection["time_quality"] for detection in detections] == ["gps_locked"]
    assert fusion.registry.latest_clock_quality.get("other") is TimeQuality.NTP_DISCIPLINED

    await fusion.registry.delete_node("locked")
    assert fusion.registry.latest_clock_quality.get("locked") is None
    await storage.close()


def test_a_reboot_replaces_the_clock_quality_although_its_sequence_restarts() -> None:
    latest = NodeLatestClockQuality()
    latest.record("a", boot_session="boot-1", frame_sequence=900, time_quality=TimeQuality.GPS_LOCKED)
    latest.record("a", boot_session="boot-2", frame_sequence=0, time_quality=TimeQuality.FREE_RUNNING)
    assert latest.get("a") is TimeQuality.FREE_RUNNING
    # A node that reports no boot session: a lower sequence may be a reboot.
    latest.record("b", boot_session="", frame_sequence=900, time_quality=TimeQuality.GPS_LOCKED)
    latest.record("b", boot_session="", frame_sequence=0, time_quality=TimeQuality.FREE_RUNNING)
    assert latest.get("b") is TimeQuality.FREE_RUNNING


def test_trigger_and_omni_delays_are_reported_apart_and_the_combined_fields_stay() -> None:
    tracker = PipelineRealtimeTracker(("localization",))
    tracker.record_completed(event_time_ns=T0_NS, completed_time_ns=T0_NS + 2 * NS)
    tracker.record_completed(
        event_time_ns=T0_NS, completed_time_ns=T0_NS + 28 * NS, source=DetectionDelaySource.OMNI_SCAN
    )
    tracker.record_completed(event_time_ns=T0_NS, completed_time_ns=T0_NS + NS)

    snapshot = tracker.snapshot(now_ns=T0_NS)
    trigger, omni = snapshot["completed_by_source"]["trigger"], snapshot["completed_by_source"]["omni_scan"]
    assert (trigger["last_completed_lag_seconds"], trigger["max_completed_lag_seconds"]) == (1.0, 2.0)
    assert trigger["completed_events"] == 2
    assert (omni["last_completed_lag_seconds"], omni["completed_events"]) == (28.0, 1)
    assert (snapshot["last_completed_lag_seconds"], snapshot["max_completed_lag_seconds"]) == (1.0, 28.0)
    assert (snapshot["completed_events"], snapshot["last_completed_event_time_ns"]) == (3, T0_NS)


async def test_fusion_status_counts_a_scan_detection_as_omni_delay(tmp_path: Path) -> None:
    fusion, storage, _registry = await _fusion(tmp_path, trigger_rms=1.0)
    node = _node("scanned")
    await _send(fusion, node, 0, "gps_locked")
    scan = _scan(node)
    scan.end_time_ns = time.time_ns() - 5 * NS
    await fusion.ingest_continuous_scan_result(scan)

    by_source = (await fusion.status())["realtime"]["completed_by_source"]
    assert by_source["trigger"]["completed_events"] == 0
    assert by_source["omni_scan"]["completed_events"] == 1
    assert by_source["omni_scan"]["last_completed_lag_seconds"] == pytest.approx(5.0, abs=2.0)
    await storage.close()
