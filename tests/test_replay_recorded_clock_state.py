"""A replay gives ingest each frame's recorded boot, holdover and receipt timing (frame timing schema 2)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.binary_ingest import parse_binary_ingest_payload
from minimappr.calibration.bundle import load_bundle
from minimappr.core.captured_packet_timing import captured_frame_timing_from_packet
from minimappr.core.node_boot_session import boot_session_from_node_metadata
from minimappr.models import IngestFrameRequest, NodeType, TimeQuality
from minimappr.sim.replay import build_fusion_for_bundle, replay_bundle
from minimappr.sim.replay_clock import replay_frame_clock
from minimappr.sim.replay_frames import BundleReplayError, ReplayUploadFraming, bundle_node_uploads
from minimappr.sim.synthetic_entity_scenarios import SYNTHETIC_ENTITY_SCENARIOS, render_scenario_bundle
from minimappr.sim.use_case_replay_bridge import BundleReplayRequest, replay_bundle_through_full_app
from minimappr.utils.audio import encode_pcm16le_b64
from tests.replay_recorded_state_bundles import contiguous_frame_timing, rewrite_bundle
from tests.test_calibration_harness_synthetic import _build_synthetic_bundle, _StubToneClassifier

NODE_ID = "node-a"
OTHER_NODE_ID = "node-b"
FRAME_SAMPLES = 1024
REBOOT_AT_FRAME = 7
HOLDOVER = {
    "time_quality": TimeQuality.GPS_HOLDOVER.value,
    "holdover_active": True,
    "holdover_age_ms": 34_000,
    "predicted_clock_error_ns": 85_000,
}


def _recorded_facts(frame_index: int) -> dict:
    """A reboot at frame 7, GPS lost for frames 3 to 5, nothing reported on frame 0."""
    if frame_index == 0:
        return {}
    second_run = frame_index >= REBOOT_AT_FRAME
    return {
        "boot_session": "boot-8" if second_run else "boot-7",
        "boot_id": 2002 if second_run else 1001,
        "holdover_active": False,
        "start_time_is_packet_time": True,
        **(HOLDOVER if 3 <= frame_index <= 5 else {}),
    }


async def _bundle_with_timing(tmp_path: Path, facts_of_frame, **rewrite):
    source = await _build_synthetic_bundle(tmp_path)
    frames = {
        node_id: contiguous_frame_timing(source, node_id, frame_samples=FRAME_SAMPLES, facts_of_frame=facts)
        for node_id, facts in ((NODE_ID, facts_of_frame), (OTHER_NODE_ID, lambda _index: {}))
    }
    return load_bundle(rewrite_bundle(source, tmp_path / "timed.zip", frame_timing=frames, **rewrite))


async def _fusion_for(tmp_path: Path, bundle):
    fusion, storage, _ = await build_fusion_for_bundle(
        bundle, tmp_path / "replay", overrides={"trigger_rms": 0.9}, classifier=_StubToneClassifier()
    )
    return fusion, storage


async def _timing_live_ingest_recorded(tmp_path: Path, bundle) -> list:
    """Replay with a capture session open: what live ingest records about the replayed frames."""
    node = bundle.node_manifest(NODE_ID)
    recorded = bundle.node_frame_timing(NODE_ID).frames
    fusion, storage = await _fusion_for(tmp_path, bundle)
    try:
        capture = await fusion.buffer.start_capture("again", node["channel_sensor_ids"], max_duration_seconds=8.0)
        await replay_bundle(fusion, bundle, frame_samples=FRAME_SAMPLES)
        start_ns = int(node["audio_start_time_ns"])
        # Up to the last whole recorded frame; the padded tail is no recorded packet.
        end_ns = start_ns + len(recorded) * FRAME_SAMPLES * 1_000_000_000 // bundle.node_audio(NODE_ID)[1]
        return capture.frame_timings_in_range(node["channel_sensor_ids"][0], start_ns, end_ns)[: len(recorded)]
    finally:
        await fusion.stop()
        await storage.close()


def _facts(frame) -> tuple:
    return (
        frame.time_quality,
        frame.boot_session,
        frame.boot_id,
        frame.holdover_active,
        frame.holdover_age_ms,
        frame.predicted_clock_error_ns,
    )


async def test_an_in_process_replay_captured_again_records_the_same_boots_and_holdover(tmp_path: Path) -> None:
    bundle = await _bundle_with_timing(tmp_path, _recorded_facts)
    captured_again = await _timing_live_ingest_recorded(tmp_path, bundle)
    assert [_facts(frame) for frame in captured_again] == [_facts(f) for f in bundle.node_frame_timing(NODE_ID).frames]


async def test_a_frame_timed_by_receipt_is_timed_by_receipt_again(tmp_path: Path) -> None:
    bundle = await _bundle_with_timing(
        tmp_path, lambda _index: {"start_time_is_packet_time": False, "time_quality": TimeQuality.FREE_RUNNING.value}
    )
    fusion, storage = await _fusion_for(tmp_path, bundle)
    try:
        node = bundle.node_manifest(NODE_ID)
        capture = await fusion.buffer.start_capture("again", node["channel_sensor_ids"], max_duration_seconds=8.0)
        await replay_bundle(fusion, bundle, frame_samples=FRAME_SAMPLES)
        assert set(node["channel_sensor_ids"]) <= await fusion.registry.cross_node_untrusted_sensor_ids()
        start_ns = int(node["audio_start_time_ns"])
        frames = capture.frame_timings_in_range(node["channel_sensor_ids"][0], start_ns, start_ns + 1_000_000_000)
        assert frames and {frame.start_time_is_packet_time for frame in frames} == {False}
        # At its recorded receipt, not at the replay's wall clock.
        assert abs(frames[0].start_time_ns - start_ns) < 1_000_000
    finally:
        await fusion.stop()
        await storage.close()


async def test_replay_frames_end_where_the_recorded_clock_changes_and_skip_lost_packets(tmp_path: Path) -> None:
    packet_samples, changed_at, lost = 480, 3, range(9, 14)  # none on the 1024-sample replay grid
    source = await _build_synthetic_bundle(tmp_path)

    def timing(node_id: str) -> list:
        packets = contiguous_frame_timing(
            source,
            node_id,
            frame_samples=packet_samples,
            facts_of_frame=lambda index: {
                "time_quality": (TimeQuality.GPS_LOCKED if index < changed_at else TimeQuality.NTP_DISCIPLINED).value
            },
        )
        return [packet for index, packet in enumerate(packets) if index not in lost]

    frames = {node_id: timing(node_id) for node_id in (NODE_ID, OTHER_NODE_ID)}
    bundle = load_bundle(rewrite_bundle(source, tmp_path / "timed.zip", frame_timing=frames))
    node = bundle.node_manifest(NODE_ID)
    sensor_id, start_ns = node["channel_sensor_ids"][0], int(node["audio_start_time_ns"])
    fusion, storage = await _fusion_for(tmp_path, bundle)
    try:
        capture = await fusion.buffer.start_capture("again", node["channel_sensor_ids"], max_duration_seconds=8.0)
        await replay_bundle(fusion, bundle, frame_samples=FRAME_SAMPLES)
        captured = capture.frame_timings_in_range(sensor_id, start_ns, start_ns + 500_000_000)
        coverage = capture.extract_held_range([sensor_id], start_ns, start_ns + 500_000_000)[3]
    finally:
        await fusion.stop()
        await storage.close()
    locked = [frame for frame in captured if frame.time_quality == TimeQuality.GPS_LOCKED.value]
    assert sum(frame.sample_count for frame in locked) == changed_at * packet_samples
    expected = np.ones(coverage.shape[-1], dtype=bool)
    expected[lost.start * packet_samples : lost.stop * packet_samples] = False
    assert np.array_equal(np.atleast_2d(coverage)[0], expected)


async def test_the_receipt_of_a_receipt_timed_frame_is_its_recorded_end(tmp_path: Path) -> None:
    bundle = await _bundle_with_timing(tmp_path, lambda _: {"start_time_is_packet_time": False})
    table = bundle.node_frame_timing(NODE_ID)
    recorded = table.frames[2]
    clock = replay_frame_clock(
        table=table,
        sample_offset=recorded.sample_offset,
        sample_count=recorded.sample_count,
        sample_rate_hz=table.sample_rate_hz,
        wav_time_ns=0,
        unreported_time_quality=TimeQuality.GPS_LOCKED,
        node_id=NODE_ID,
    )
    assert clock.timed_by_receipt
    assert clock.receipt_time_ns == recorded.start_time_ns + recorded.sample_count * 1_000_000_000 // table.sample_rate_hz


def _decoded_uploads(bundle, framing: ReplayUploadFraming) -> list:
    uploads = bundle_node_uploads(bundle, NODE_ID, framing, node_type=NodeType.SIRITH_TETRA)
    return [parse_binary_ingest_payload(upload.payload) for upload in uploads]


@pytest.mark.parametrize("changed", ["both", "boot_id_only", "boot_session_only"])
async def test_uploads_carry_boot_and_holdover_and_split_at_a_reboot(tmp_path: Path, changed: str) -> None:
    def facts(frame_index: int) -> dict:
        recorded = _recorded_facts(max(1, frame_index))
        if changed == "boot_id_only":  # a power cut restarts the counter
            recorded["boot_session"] = "boot-7"
        if changed == "boot_session_only":
            recorded["boot_id"] = None
        return recorded

    bundle = await _bundle_with_timing(tmp_path, facts)
    uploads = _decoded_uploads(bundle, ReplayUploadFraming(frames_per_upload=5))
    recorded = bundle.node_frame_timing(NODE_ID).frames
    sent = [
        captured_frame_timing_from_packet(
            sample_count=FRAME_SAMPLES,
            start_time_ns=buffered.frame.start_time_ns,
            start_time_is_packet_time=True,
            time_quality=buffered.frame.time_quality.value,
            sequence=buffered.frame.sequence,
            boot_session=boot_session_from_node_metadata(upload.node.metadata),
            timing_diagnostics=buffered.frame.timing_diagnostics,
        )
        for upload in uploads
        for buffered in upload.buffered_frames
    ]
    assert [_facts(frame) for frame in sent] == [_facts(frame) for frame in recorded]
    assert [len(upload.buffered_frames) for upload in uploads[:3]] == [5, 2, 5]
    # The firmware counts its samples from zero after a reboot.
    first_indices = [upload.buffered_frames[0].frame.start_sample_index for upload in uploads[:4]]
    assert first_indices == [0, 5 * FRAME_SAMPLES, 0, 5 * FRAME_SAMPLES]


async def test_frames_that_report_nothing_new_are_sent_without_sections(tmp_path: Path) -> None:
    bundle = await _bundle_with_timing(tmp_path, lambda _index: {})
    uploads = _decoded_uploads(bundle, ReplayUploadFraming(frames_per_upload=5))
    for upload in uploads:
        for buffered in upload.buffered_frames:
            assert not {"clock_holdover", "transport_health"} & set(buffered.frame.timing_diagnostics)
    assert [upload.buffered_frames[0].frame.start_sample_index for upload in uploads[:2]] == [0, 5 * FRAME_SAMPLES]


async def test_a_live_frame_ingested_during_a_replay_keeps_the_live_clock(tmp_path: Path) -> None:
    """Both ways: the replay must not lend its clock, and the live frame must not take the replay's away."""
    bundle = await _bundle_with_timing(tmp_path, lambda _index: {"time_quality": TimeQuality.FREE_RUNNING.value})
    fusion, storage = await _fusion_for(tmp_path, bundle)
    live_node_id = "live-node"
    replay_ingest = fusion.ingest
    replayed_untrusted, live_untrusted = [], []

    def live_request(sequence: int) -> IngestFrameRequest:
        samples = np.zeros((1, FRAME_SAMPLES), dtype=np.float32)
        return IngestFrameRequest(
            node={"id": live_node_id, "node_type": "point", "position_m": (0.0, 5.0, 0.0), "sensor_offsets_m": [(0, 0, 0)]},
            frame={
                "start_time_ns": time.time_ns(),
                "sample_rate_hz": 48_000,
                "channels": 1,
                "encoding": "pcm16le",
                "samples_b64": encode_pcm16le_b64(samples),
                "sequence": sequence,
                "time_quality": TimeQuality.FREE_RUNNING.value,
            },
        )

    async def ingest_with_a_live_frame_in_between(request, **options):
        response = await replay_ingest(request, **options)
        await replay_ingest(live_request(len(live_untrusted) + 1))
        untrusted = await fusion.registry.cross_node_untrusted_sensor_ids()
        live_untrusted.append(f"{live_node_id}:ch0" in untrusted)
        replayed_untrusted.append(f"{request.node.id}:ch0" in untrusted)
        return response

    fusion.ingest = ingest_with_a_live_frame_in_between
    try:
        assert await replay_bundle(fusion, bundle, frame_samples=FRAME_SAMPLES) > 0
    finally:
        await fusion.stop()
        await storage.close()
    assert live_untrusted and not any(live_untrusted)
    assert not any(replayed_untrusted)


async def test_the_operator_can_state_an_unreported_clock_class_in_the_bundle(tmp_path: Path) -> None:
    source = await _build_synthetic_bundle(tmp_path)
    stated = rewrite_bundle(
        source,
        tmp_path / "stated.zip",
        edit_expectations=lambda expectations: expectations.setdefault("runtime", {}).update(
            unreported_time_quality="ntp_disciplined"
        ),
    )
    bundle = load_bundle(stated)
    fusion, storage = await _fusion_for(tmp_path, bundle)
    try:
        assert await replay_bundle(fusion, bundle) > 0
    finally:
        await fusion.stop()
        await storage.close()


async def test_the_full_app_replay_refuses_to_guess_a_clock_class(tmp_path: Path) -> None:
    source = await _build_synthetic_bundle(tmp_path)
    facts = {node["node_id"]: {"node_type": "sirith_tetra"} for node in load_bundle(source).manifest["nodes"]}
    bundle_path = rewrite_bundle(source, tmp_path / "typed.zip", node_facts=facts)
    request = BundleReplayRequest(
        bundle_path=bundle_path, work_directory=tmp_path / "app", detection_wait_seconds=0.0, detection_settle_seconds=0.0
    )
    with pytest.raises(BundleReplayError, match="unreported_time_quality"):
        # The app starts its own event loop.
        await asyncio.to_thread(replay_bundle_through_full_app, request)


async def test_the_replay_scripts_scenes_need_no_stated_clock_class(tmp_path: Path) -> None:
    """``scripts/measure_replay_entity_baseline.py`` and the other scene gates replay these bundles as they are."""
    scenario = SYNTHETIC_ENTITY_SCENARIOS[0]
    bundle = load_bundle(render_scenario_bundle(scenario, tmp_path / "scene.zip"))
    fusion, storage = await _fusion_for(tmp_path, bundle)
    try:
        assert await replay_bundle(fusion, bundle) > 0
    finally:
        await fusion.stop()
        await storage.close()
