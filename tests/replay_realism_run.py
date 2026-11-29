"""Replay a calibration bundle through the real sidecar and the full app (E4).

The app launches the worktree's sidecar; the bundle's per-frame uploads are
posted by ``minimappr/sim/use_case_replay_bridge.py`` with packet time shifted
to just behind receipt time (deliberately apart from it, as in the E2
acceptance run).
Collects the stored Rust-handoff detections and every localization /
classifier-render manifest still in the sidecar's SSE replay ring.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.sim.replay_frames import ReplayUploadFraming, earliest_packet_time_ns
from minimappr.sim.replay_sidecar import SidecarReplaySummary
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_classifier_mode import ClassifierMode
from minimappr.sim.use_case_replay_bridge import (
    BundleReplayRequest,
    IngestBackend,
    ManifestCollection,
    replay_bundle_through_full_app,
)
from tests.acoustic_scene_synthesis import AcousticScene
from tests.mixed_cluster_acceptance_scene import (
    APP_ENVIRONMENT,
    PACKET_TIME_BEHIND_RECEIPT_NS,
    SOURCE_DURATION_SECONDS,
    manifest_digest,
)
from tests.replay_realism_bundles import (
    FRAMES_PER_UPLOAD,
    PRE_ROLL_SECONDS,
    PacketClockDrift,
    PacketTimestampStep,
    ReplayNodePlan,
    build_replay_scene,
    render_captures_at_node_rates,
    write_replay_bundle,
)

DETECTION_WAIT_SECONDS = 15.0
DETECTION_SETTLE_SECONDS = 3.0
PRE_ROLL_NS = int(round(PRE_ROLL_SECONDS * 1e9))
EVENT_TRIGGER_ATTEMPT_KINDS = frozenset({"event_trigger_absolute_rms", "event_trigger_noise_floor_relative"})


@dataclass(slots=True)
class ReplayRunResult:
    scene: AcousticScene
    replay_summary: SidecarReplaySummary
    packet_time_shift_ns: int
    emission_packet_time_ns: int
    detections: list[dict]
    manifests: list[dict]

    def digest(self) -> str:
        manifest_lines = manifest_digest({str(index): manifest for index, manifest in enumerate(self.manifests)})
        detection_lines = [
            f"detection {detection['source_node_id']} {detection.get('reporting_modality')} "
            f"t={(int(detection['timestamp_ns']) - self.emission_packet_time_ns) / 1e9:+.3f}s from emission "
            f"render={detection['feature_summary'].get('rust_render_start_ns')}..{detection['feature_summary'].get('rust_render_end_ns')} "
            f"fallback={detection['feature_summary'].get('rust_fallback_reason')}"
            for detection in self.detections
        ]
        return "\n".join(manifest_lines + detection_lines)

    def event_arrival_span_ns(self, source_duration_seconds: float) -> tuple[int, int]:
        first_arrival_s, last_arrival_end_s = self.scene.emission_to_arrival_span_seconds(source_duration_seconds)
        return (
            self.emission_packet_time_ns + int(first_arrival_s * 1e9),
            self.emission_packet_time_ns + int(last_arrival_end_s * 1e9),
        )


def run_bundle_through_full_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    bundle_path: Path,
    scene: AcousticScene,
    node_order: Sequence[str],
    awaited_detection_node_ids: Sequence[str],
    localization_solver: str = "rust",
    extra_env: dict[str, str] | None = None,
) -> ReplayRunResult:
    """Wait (bounded) until each of ``awaited_detection_node_ids`` has a stored
    detection whose render covers the event, then let later renders settle.

    A thin E4 profile over ``minimappr/sim/use_case_replay_bridge.py``: real
    sidecar, stub classifier, uploads as fast as the sidecar accepts them,
    manifests from the SSE replay ring.
    """
    del monkeypatch  # the bridge scopes the app environment itself
    awaited_node_ids = set(awaited_detection_node_ids)
    unshifted_first_packet_time_ns = earliest_packet_time_ns(
        load_bundle(bundle_path), ReplayUploadFraming(frames_per_upload=FRAMES_PER_UPLOAD)
    )

    def awaited_nodes_reported(detections: list[dict], packet_time_shift_ns: int) -> bool:
        emission_packet_time_ns = unshifted_first_packet_time_ns + packet_time_shift_ns + PRE_ROLL_NS
        probe = ReplayRunResult(scene, SidecarReplaySummary(), packet_time_shift_ns, emission_packet_time_ns, detections, [])
        return {detection["source_node_id"] for detection in event_detections(probe)} >= awaited_node_ids

    request = BundleReplayRequest(
        bundle_path=bundle_path,
        work_directory=tmp_path,
        backend=IngestBackend.RUST_SIDECAR,
        classifier_mode=ClassifierMode.STUB,
        app_environment={
            **APP_ENVIRONMENT,
            "MINIMAPPR_LOCALIZATION_SINGLE_NODE_SOLVER": localization_solver,
            **(extra_env or {}),
        },
        node_order=tuple(node_order),
        frames_per_upload=FRAMES_PER_UPLOAD,
        packet_time_behind_receipt_ns=PACKET_TIME_BEHIND_RECEIPT_NS,
        pacing=None,
        detection_wait_seconds=DETECTION_WAIT_SECONDS,
        detection_settle_seconds=DETECTION_SETTLE_SECONDS,
        detections_complete=awaited_nodes_reported,
        rust_handoff_detections_only=True,
        manifest_collection=ManifestCollection.SSE_REPLAY_RING,
    )
    try:
        replay = replay_bundle_through_full_app(request)
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))
    return ReplayRunResult(
        scene=scene,
        replay_summary=replay.replay_summary,
        packet_time_shift_ns=replay.packet_time_shift_ns,
        emission_packet_time_ns=unshifted_first_packet_time_ns + replay.packet_time_shift_ns + PRE_ROLL_NS,
        detections=replay.detections,
        manifests=replay.manifests,
    )


def event_detections(result: ReplayRunResult) -> list[dict]:
    """Stored detections whose classifier render overlaps the event."""
    event_start_ns, event_end_ns = result.event_arrival_span_ns(SOURCE_DURATION_SECONDS)
    return [
        detection
        for detection in result.detections
        if int(detection["feature_summary"].get("rust_render_start_ns") or 0) <= event_end_ns
        and int(detection["feature_summary"].get("rust_render_end_ns") or 0) >= event_start_ns
    ]


def node_of_sensor(sensor_id: str) -> str:
    return sensor_id.rsplit(":ch", 1)[0]


def run_replay_scenario(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    node_plans: Sequence[ReplayNodePlan],
    *,
    arrival_order: Sequence[str],
    step: PacketTimestampStep | PacketClockDrift | None = None,
    extra_env: dict[str, str] | None = None,
) -> ReplayRunResult:
    scene = build_replay_scene(node_plans)
    bundle_path = write_replay_bundle(
        tmp_path,
        scene=scene,
        node_plans=node_plans,
        captures=render_captures_at_node_rates(scene, node_plans),
        step=step,
    )
    return run_bundle_through_full_app(
        monkeypatch,
        tmp_path,
        bundle_path=bundle_path,
        scene=scene,
        node_order=arrival_order,
        awaited_detection_node_ids=arrival_order,
        extra_env=extra_env,
    )


def event_srp_solves(result: ReplayRunResult) -> list[dict]:
    """``localization_result`` manifests of event-triggered SRP solves."""
    solves = []
    for manifest in result.manifests:
        localization = manifest.get("localization") or {}
        provenance = localization.get("solve_provenance") or {}
        if (
            manifest.get("manifest_type") == "localization_result"
            and localization.get("resolved_algorithm") == "srp_phat"
            and provenance.get("attempt_kind") in EVENT_TRIGGER_ATTEMPT_KINDS
        ):
            solves.append(manifest)
    return solves


def pair_sensor_ids(manifest: dict) -> list[tuple[str, str]]:
    sensors = manifest["localization"]["solve_provenance"]["sensors"]
    return [
        (sensors[int(pair["ch_a"])]["sensor_id"], sensors[int(pair["ch_b"])]["sensor_id"])
        for pair in manifest["localization"]["pair_tdoas"]
    ]


def lag_errors_seconds(manifest: dict, result: ReplayRunResult) -> dict[tuple[str, str], float]:
    """Rust ``lag_seconds`` is arrival(a) - arrival(b); truth lag is arrival(b) - arrival(a)."""
    return {
        (sensor_a, sensor_b): float(pair["lag_seconds"]) + result.scene.arrival_lag_seconds(sensor_a, sensor_b)
        for (sensor_a, sensor_b), pair in zip(pair_sensor_ids(manifest), manifest["localization"]["pair_tdoas"])
    }


def solve_digest(manifest: dict) -> str:
    provenance = manifest["localization"]["solve_provenance"]
    return (
        f"reporter={provenance['reporting_node_id']} rate={provenance['solve_sample_rate_hz']} "
        f"active={[provenance['sensors'][index]['sensor_id'] for index in provenance['active_sensor_indices']]} "
        f"excluded={[(entry['sensor_id'], entry['reason']) for entry in provenance['excluded_sensors']]} "
        f"pairs={len(manifest['localization']['pair_tdoas'])}"
    )
