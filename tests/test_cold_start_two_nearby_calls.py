"""Cold start and two nearby calls through the full app on both ingest backends (C7).

Scenes (``minimappr-sim/scenarios/cold_start_two_nearby_calls_*.toml``): one
tetra, or two tetras 21 m apart. A call starts 0.15 s into the stream (cold
start: the solve span reaches back before the first buffered sample), two
sources on opposite sides of tetra-a call 0.3 s apart (inside the 0.5 s
trigger cooldown, so inside the same-event window), and the same two sources
call again 1.5 s / 3.2 s apart as the control.

Per scene and backend the test prints (run with ``-s``):

* per true call, the stored detections matched to it (by detection time
  against the call's arrival at the reporting node): duplicated (> 1) and
  missing (0) calls;
* channels missing from each detection's solve (``source_sensors``): the
  reporting node's own channels, and, on the two-node scene, detections with
  no cross-node channel;
* reversed bearings: horizontal azimuth from the reporting node to the
  detection position against truth, error > 90 deg. A single-array far fix is
  ``range_asymptotic`` (bearing only) and its position a placeholder along the
  ray, so only the azimuth is scored; fixes within 1 m of the node are counted
  separately (collapsed onto the node).

Asserts plumbing plus bounds that hold today; the counts are the measurement.
Skips when the simulator or the sidecar cannot be built (no cargo).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_classifier_mode import ClassifierMode
from minimappr.sim.use_case_replay_bridge import (
    BundleReplayRequest,
    BundleReplayResult,
    IngestBackend,
    render_scenario_bundle,
    replay_bundle_through_full_app,
)

SCENARIO_DIRECTORY = Path(__file__).resolve().parents[1] / "minimappr-sim" / "scenarios"
SCENES = {
    "single_tetra": SCENARIO_DIRECTORY / "cold_start_two_nearby_calls_single_tetra.toml",
    "two_tetra": SCENARIO_DIRECTORY / "cold_start_two_nearby_calls_two_tetra.toml",
}
APP_ENVIRONMENT = {
    "MINIMAPPR_TRIGGER_RMS": "0.003",
    "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": "0.5",
    "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS": "3.0",
    "MINIMAPPR_REPORTING_WINDOW_SECONDS": "0.25",
}
DETECTION_WAIT_SECONDS = 25.0
DETECTION_SETTLE_SECONDS = 2.0
NANOSECONDS_PER_SECOND = 1_000_000_000
# A detection belongs to a call heard at the node from slightly before its
# arrival (onset picking) to this long after the call ends (event span).
MATCH_EARLY_SECONDS = 0.1
MATCH_LATE_SECONDS = 0.5
REVERSED_BEARING_DEG = 90.0
COLLAPSED_ONTO_NODE_M = 1.0


@dataclass(frozen=True)
class TrueCall:
    event_id: str
    start_s: float
    end_s: float
    position_m: np.ndarray


@dataclass
class SceneCounts:
    detections: int = 0
    unmatched_detections: int = 0
    duplicated_calls: int = 0
    missing_calls: int = 0
    reversed_bearings: int = 0
    collapsed_onto_node: int = 0
    detections_missing_own_channels: int = 0
    missing_own_channel_count: int = 0
    detections_without_cross_node_channels: int = 0
    per_call: dict[str, list[str]] = field(default_factory=dict)


def _true_calls(bundle) -> tuple[list[TrueCall], int]:
    start_ns = int(bundle.manifest["time_window"]["start_ns"])
    calls = [
        TrueCall(
            event_id=event["event_id"],
            start_s=(int(event["start_ns"]) - start_ns) / NANOSECONDS_PER_SECOND,
            end_s=(int(event["end_ns"]) - start_ns) / NANOSECONDS_PER_SECOND,
            position_m=np.asarray(event["position_m"], dtype=np.float64),
        )
        for event in bundle.events
        if not event.get("is_echo_source")
    ]
    return sorted(calls, key=lambda call: call.start_s), start_ns


def _azimuth_deg(vector: np.ndarray) -> float:
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def _azimuth_error_deg(a_deg: float, b_deg: float) -> float:
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def score_scene(result: BundleReplayResult, bundle) -> SceneCounts:
    calls, start_ns = _true_calls(bundle)
    sound_speed_mps = float(bundle.manifest["environment"]["speed_of_sound_mps"])
    nodes = {node["node_id"]: node for node in bundle.manifest["nodes"]}
    counts = SceneCounts(detections=len(result.detections))
    matched: dict[str, list[str]] = {call.event_id: [] for call in calls}
    for detection in sorted(result.detections, key=lambda row: row["timestamp_ns"]):
        node = nodes[detection["source_node_id"]]
        node_position_m = np.asarray(node["position_m"], dtype=np.float64)
        time_s = (result.bundle_time_ns(int(detection["timestamp_ns"])) - start_ns) / NANOSECONDS_PER_SECOND
        candidates = []
        for call in calls:
            travel_s = float(np.linalg.norm(call.position_m - node_position_m)) / sound_speed_mps
            if call.start_s + travel_s - MATCH_EARLY_SECONDS <= time_s <= call.end_s + travel_s + MATCH_LATE_SECONDS:
                candidates.append((abs(time_s - (call.start_s + travel_s)), call))
        sensors = set(detection.get("source_sensors") or [])
        own_missing = [sensor for sensor in node["channel_sensor_ids"] if sensor not in sensors]
        if own_missing:
            counts.detections_missing_own_channels += 1
            counts.missing_own_channel_count += len(own_missing)
        if len(nodes) > 1 and not any(
            sensor in sensors for other_id, other in nodes.items() if other_id != node["node_id"] for sensor in other["channel_sensor_ids"]
        ):
            counts.detections_without_cross_node_channels += 1
        description = (
            f"t={time_s:.3f}s node={node['node_id']} mode={detection.get('spatial_display_mode')}"
            f"/{(detection.get('feature_summary') or {}).get('localization_range_projection_mode')}"
            f" pos={[round(value, 1) for value in detection['position_m']]} sensors={len(sensors)}"
        )
        if not candidates:
            counts.unmatched_detections += 1
            print(f"    unmatched detection {description}")
            continue
        call = min(candidates, key=lambda pair: pair[0])[1]
        offset_m = np.asarray(detection["position_m"], dtype=np.float64) - node_position_m
        if detection.get("spatial_display_mode") != "node_only":
            if float(np.hypot(offset_m[0], offset_m[1])) < COLLAPSED_ONTO_NODE_M:
                counts.collapsed_onto_node += 1
                description += " COLLAPSED"
            error_deg = _azimuth_error_deg(_azimuth_deg(offset_m), _azimuth_deg(call.position_m - node_position_m))
            description += f" az_err={error_deg:.0f}deg"
            if error_deg > REVERSED_BEARING_DEG:
                counts.reversed_bearings += 1
                description += " REVERSED"
        matched[call.event_id].append(description)
    for call in calls:
        rows = matched[call.event_id]
        counts.duplicated_calls += int(len(rows) > 1)
        counts.missing_calls += int(not rows)
    counts.per_call = matched
    return counts


def _print_counts(scene: str, backend: IngestBackend, counts: SceneCounts, wall_seconds: float) -> None:
    print(f"\n[C7 cold-start/two-call] scene={scene} backend={backend.value} wall={wall_seconds:.1f}s")
    for event_id, rows in counts.per_call.items():
        print(f"  {event_id}: {len(rows)} detection(s)")
        for row in rows:
            print(f"    {row}")
    print(
        "  counts: "
        f"detections={counts.detections} unmatched={counts.unmatched_detections} "
        f"duplicated_calls={counts.duplicated_calls} missing_calls={counts.missing_calls} "
        f"reversed_bearings={counts.reversed_bearings} collapsed_onto_node={counts.collapsed_onto_node} "
        f"detections_missing_own_channels={counts.detections_missing_own_channels} "
        f"(channels={counts.missing_own_channel_count}) "
        f"detections_without_cross_node_channels={counts.detections_without_cross_node_channels}"
    )


@pytest.fixture(scope="module")
def scene_bundles(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("cold_start_two_calls")
    try:
        return {scene: render_scenario_bundle(path, directory / f"{scene}.zip") for scene, path in SCENES.items()}
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))


@pytest.mark.parametrize("backend", list(IngestBackend), ids=lambda backend: backend.value)
@pytest.mark.parametrize("scene", list(SCENES))
def test_cold_start_and_two_nearby_calls(scene: str, backend: IngestBackend, scene_bundles, tmp_path: Path) -> None:
    bundle_path = scene_bundles[scene]
    bundle = load_bundle(bundle_path)
    request = BundleReplayRequest(
        bundle_path=bundle_path,
        work_directory=tmp_path,
        backend=backend,
        classifier_mode=ClassifierMode.STUB,
        app_environment=APP_ENVIRONMENT,
        detection_wait_seconds=DETECTION_WAIT_SECONDS,
        detection_settle_seconds=DETECTION_SETTLE_SECONDS,
        wait_for_sidecar_to_reach_capture_end=backend is IngestBackend.RUST_SIDECAR,
    )
    try:
        result = replay_bundle_through_full_app(request)
    except RustBinaryUnavailable as unavailable:
        pytest.skip(str(unavailable))
    counts = score_scene(result, bundle)
    _print_counts(scene, backend, counts, result.total_wall_seconds)

    assert result.upload_receipts and all(receipt.accepted for receipt in result.upload_receipts)
    assert {detection["source_node_id"] for detection in result.detections} <= set(result.node_ids)
    assert counts.detections > 0, "no detection stored"
    calls, _ = _true_calls(bundle)
    # Bounds that hold today; tighten as the defects in the C7 report are fixed.
    assert counts.missing_calls < len(calls)
    assert counts.detections_missing_own_channels == 0
