"""Drone flyby use-case gate (plan 0E): is a passing drone on the operator's map?

Renders moving drone sources (real Doppler; ``minimappr-sim`` trajectories)
from the git-ignored drone dataset over ambient beds, replays each scene
through the full app on the Rust sidecar and/or Python direct ingest with real
or stub classifiers, records what the browser would see (``/ws/live`` and the
3 s track poll, ``drone_flyby_live_feed_recorder``) and scores it
(``drone_flyby_scoring``). One gate result per (scene, backend).

Criteria (Wave 3 bar, ``FlybyCriteriaConfig``), on the live-feed view:
first visible track <= 2 s after the flyby becomes audible, median update
interval <= continuous-source cadence x 1.5, one track per flyby at 25 m/s,
and no drone-labelled track in any view on ambient-only audio.

Usage::

    python -m minimappr.sim.drone_flyby_gate --backend both --classifier real --run-label wave0-baseline
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.ground_truth_events import parse_ground_truth_events, site_frame_from_manifest
from minimappr.core.detector_family_config import (
    DetectorFamily,
    DetectorFamilyEnables,
    resolve_detector_family_policies,
)
from minimappr.sim.drone_flyby_fix_rate import sidecar_fix_rate_metrics
from minimappr.sim.pipeline_load_recorder import PipelineLoadRecorder
from minimappr.sim.long_range_ladder_app_environment import production_default_environment
from minimappr.sim.drone_flyby_gate_config import (
    ALL_FLYBY_GATE_SCENES,
    DRONE_INDIVIDUAL_ID,
    DRONE_LABEL_TOKEN,
    GATE_NAME,
    DroneFlybyGateConfig,
    FlybySceneKind,
)
from minimappr.sim.drone_flyby_live_feed_recorder import LiveFeedRecorder, LiveFeedRecording
from minimappr.sim.drone_flyby_scene_preparation import PreparedFlybyScene, prepare_flyby_scenes
from minimappr.sim.drone_flyby_scoring import (
    VIEW_LIVE_DETECTION,
    VIEW_LIVE_FEED,
    VIEW_STORAGE_POLL,
    VisibleTrackUpdate,
    association_radius_m,
    audible_drone_event,
    audio_instant_wall_ns,
    live_detection_track_updates,
    live_feed_track_updates,
    prefixed,
    score_flyby_view,
    storage_poll_track_updates,
    track_count_metrics,
)
from minimappr.sim.replay_sidecar import ReplayPacing
from minimappr.sim.use_case_classifier_mode import ClassifierMode, real_classifier_unavailable_reason
from minimappr.sim.use_case_gate_results import (
    DEFAULT_RESULTS_DOCUMENT,
    DEFAULT_RESULTS_ROOT,
    GateCriterion,
    GateResult,
    build_gate_result,
    record_gate_result_row,
    write_gate_result,
)
from minimappr.sim.use_case_replay_bridge import (
    DEFAULT_LEGACY_FRAME_SAMPLES,
    BundleReplayRequest,
    BundleReplayResult,
    IngestBackend,
    replay_bundle_through_full_app,
)

NANOSECONDS_PER_SECOND = 1_000_000_000
BACKEND_CHOICE_BOTH = "both"
# Speeds within this of the single-track threshold count as at it (TOML rounding).
SPEED_COMPARISON_TOLERANCE_MPS = 1e-6
LOCALIZATION_RESULT_MANIFEST_TYPE = "localization_result"


@dataclass(slots=True)
class FlybySceneOutcome:
    prepared: PreparedFlybyScene
    backend: IngestBackend
    classifier_mode: ClassifierMode
    replay: BundleReplayResult
    recording: LiveFeedRecording
    metrics: dict[str, Any]
    criteria: list[GateCriterion]


def continuous_source_cadence_seconds(effective_settings: Mapping[str, Any]) -> float:
    """The continuous-source family's cadence from the run's Settings (built-in default when not overridden)."""
    policies = resolve_detector_family_policies(
        effective_settings.get("localization_detector_family_policies") or {}, DetectorFamilyEnables()
    )
    cadence_seconds = policies.policy(DetectorFamily.CONTINUOUS_SOURCE).cadence_seconds
    if cadence_seconds is None:
        raise ValueError("continuous_source policy has no cadence_seconds")
    return float(cadence_seconds)


def scene_criteria(
    prepared: PreparedFlybyScene, cadence_seconds: float, config: DroneFlybyGateConfig
) -> list[GateCriterion]:
    criteria_config = config.criteria
    # Every scene: the feed was actually observed. Without these an empty
    # recording (dead websocket, failed polls) would pass "no drone track".
    recording_health_criteria = [
        GateCriterion("live_feed_recorder_without_errors", "recorder_error_count", "==", 0.0),
        GateCriterion("storage_polled", "storage_poll_count", ">", 0.0),
    ]
    if prepared.scene.kind is FlybySceneKind.AMBIENT_ONLY:
        return [
            *recording_health_criteria,
            GateCriterion(
                "no_drone_track_on_ambient",
                "drone_labelled_track_count_any_view",
                "<=",
                criteria_config.ambient_maximum_drone_track_count,
            ),
        ]
    criteria = [
        *recording_health_criteria,
        GateCriterion("flyby_audible", "audible_seconds", ">", 0.0),
        GateCriterion(
            "first_visible_track_latency",
            f"{VIEW_LIVE_FEED}.first_visible_track_latency_seconds",
            "<=",
            criteria_config.first_visible_track_max_latency_seconds,
        ),
        GateCriterion(
            "median_update_interval",
            f"{VIEW_LIVE_FEED}.median_update_interval_seconds",
            "<=",
            cadence_seconds * criteria_config.update_interval_cadence_multiplier,
        ),
    ]
    if prepared.geometry is None:
        raise ValueError(f"flyby scene {prepared.scene.name} has no geometry")
    if prepared.geometry.speed_mps >= criteria_config.single_track_minimum_speed_mps - SPEED_COMPARISON_TOLERANCE_MPS:
        criteria.append(
            GateCriterion(
                "one_track_per_flyby",
                f"{VIEW_LIVE_FEED}.drone_track_count",
                "==",
                criteria_config.single_track_required_count,
            )
        )
    return criteria


def visible_track_views(
    recording: LiveFeedRecording, packet_time_shift_ns: int, config: DroneFlybyGateConfig
) -> dict[str, list[VisibleTrackUpdate]]:
    return {
        VIEW_LIVE_FEED: live_feed_track_updates(recording, packet_time_shift_ns, config.live_feed),
        VIEW_LIVE_DETECTION: live_detection_track_updates(recording, packet_time_shift_ns),
        VIEW_STORAGE_POLL: storage_poll_track_updates(recording, packet_time_shift_ns),
    }


def _pipeline_metrics(
    replay: BundleReplayResult, recording: LiveFeedRecording, cadence_seconds: float, config: DroneFlybyGateConfig
) -> dict[str, Any]:
    counts = recording.message_type_counts()
    return {
        "cadence_seconds": cadence_seconds,
        "replay_wall_seconds": replay.replay_wall_seconds,
        "total_wall_seconds": replay.total_wall_seconds,
        "stored_detection_count": len(replay.detections),
        "stored_drone_labelled_detection_count": sum(
            DRONE_LABEL_TOKEN in str(detection.get("label") or "").lower() for detection in replay.detections
        ),
        "stored_track_count": len(replay.tracks),
        "sidecar_localization_result_count": sum(
            manifest.get("manifest_type") == LOCALIZATION_RESULT_MANIFEST_TYPE for manifest in replay.manifests
        ),
        "live_message_count": len(recording.messages),
        # Track messages the frontend parses but drops (wrong tag).
        "live_dropped_track_event_count": sum(
            counts.get(event_type, 0) for event_type in config.live_feed.frontend_dropped_track_event_types
        ),
        "live_track_removed_event_count": sum(
            counts.get(event_type, 0) for event_type in config.live_feed.frontend_track_removed_event_types
        ),
        "storage_poll_count": len(recording.storage_snapshots),
        "recorder_error_count": len(recording.errors),
    }


def score_scene(
    prepared: PreparedFlybyScene, replay: BundleReplayResult, recording: LiveFeedRecording, config: DroneFlybyGateConfig
) -> dict[str, Any]:
    cadence_seconds = continuous_source_cadence_seconds(replay.effective_settings)
    metrics = _pipeline_metrics(replay, recording, cadence_seconds, config)
    views = visible_track_views(recording, replay.packet_time_shift_ns, config)
    metrics["drone_labelled_track_count_any_view"] = len(
        {update.track_id for updates in views.values() for update in updates if update.is_drone_labelled}
    )
    if prepared.scene.kind is FlybySceneKind.AMBIENT_ONLY:
        for view_name, updates in views.items():
            metrics.update(prefixed(view_name, track_count_metrics(updates)))
        return metrics
    audibility, geometry = prepared.audibility, prepared.geometry
    if audibility is None or geometry is None:
        raise ValueError(f"flyby scene {prepared.scene.name} was prepared without audibility or geometry")
    audio_start_ns = audibility.window_start_ns[0]
    radius_m = association_radius_m(geometry.closest_approach_m, config.scoring)
    metrics.update(
        {
            "closest_approach_m": geometry.closest_approach_m,
            "speed_mps": geometry.speed_mps,
            "association_radius_m": radius_m,
            "peak_snr_db": audibility.peak_snr_db,
            "audible_seconds": audibility.audible_seconds,
        }
    )
    if audibility.audible_start_ns is None or audibility.audible_end_ns is None:
        return metrics
    metrics["audible_start_seconds"] = (audibility.audible_start_ns - audio_start_ns) / NANOSECONDS_PER_SECOND
    metrics["audible_end_seconds"] = (audibility.audible_end_ns - audio_start_ns) / NANOSECONDS_PER_SECOND
    frame_duration_ns = int(round(DEFAULT_LEGACY_FRAME_SAMPLES / prepared.sample_rate_hz * NANOSECONDS_PER_SECOND))
    audible_onset_wall_ns = audio_instant_wall_ns(
        recording.uploads, replay.replay_time_ns(audibility.audible_start_ns), frame_duration_ns
    )
    bundle = load_bundle(prepared.bundle_path)
    drone_event = audible_drone_event(
        parse_ground_truth_events(bundle.events, site_frame_from_manifest(bundle.manifest)),
        DRONE_INDIVIDUAL_ID,
        audibility.audible_start_ns,
        audibility.audible_end_ns,
    )
    for view_name, updates in views.items():
        metrics.update(
            prefixed(view_name, score_flyby_view(updates, drone_event, audible_onset_wall_ns, radius_m, config.scoring))
        )
    return metrics


def run_flyby_scene(
    prepared: PreparedFlybyScene,
    backend: IngestBackend,
    classifier_mode: ClassifierMode,
    work_directory: Path,
    config: DroneFlybyGateConfig,
    app_environment: Mapping[str, str],
) -> FlybySceneOutcome:
    recorder = LiveFeedRecorder(config.live_feed)
    load_recorder = PipelineLoadRecorder()
    replay = replay_bundle_through_full_app(
        BundleReplayRequest(
            bundle_path=prepared.bundle_path,
            work_directory=work_directory / backend.value / prepared.scene.name,
            backend=backend,
            classifier_mode=classifier_mode,
            app_environment=dict(app_environment),
            pacing=ReplayPacing(speedup=config.replay.replay_speedup),
            detection_wait_seconds=config.replay.detection_wait_seconds,
            detection_settle_seconds=config.replay.detection_settle_seconds,
            observers=(recorder, load_recorder),
        )
    )
    metrics = score_scene(prepared, replay, recorder.recording, config)
    # Wave 2: classification backlog and fix rate (continuous-source flip bar).
    metrics.update(load_recorder.load.as_metrics())
    audibility = prepared.audibility
    if audibility is not None and audibility.audible_start_ns is not None and audibility.audible_end_ns is not None:
        metrics.update(
            sidecar_fix_rate_metrics(
                replay.manifests,
                audible_start_ns=replay.replay_time_ns(audibility.audible_start_ns),
                audible_end_ns=replay.replay_time_ns(audibility.audible_end_ns),
                cadence_seconds=metrics["cadence_seconds"],
            )
        )
    return FlybySceneOutcome(
        prepared=prepared,
        backend=backend,
        classifier_mode=classifier_mode,
        replay=replay,
        recording=recorder.recording,
        metrics=metrics,
        criteria=scene_criteria(prepared, metrics["cadence_seconds"], config),
    )


def flyby_app_environment(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Shipped behaviour for every key the bridge base environment bench-tunes
    (its zero cooldown would make the cadence criterion meaningless), then the
    caller's overrides (e.g. a candidate flag)."""
    return {**production_default_environment(), **dict(overrides or {})}


def run_drone_flyby_gate(
    backends: Sequence[IngestBackend],
    classifier_mode: ClassifierMode,
    work_directory: Path,
    *,
    config: DroneFlybyGateConfig | None = None,
    scenes: Sequence = ALL_FLYBY_GATE_SCENES,
    app_environment: Mapping[str, str] | None = None,
) -> list[FlybySceneOutcome]:
    """Render once, then replay every scene on every backend.

    Raises ``FlybyDatasetUnavailable`` / ``RustBinaryUnavailable`` (callers skip)
    and ``RuntimeError`` when real classifiers were asked for but are absent."""
    config = config or DroneFlybyGateConfig()
    if classifier_mode is ClassifierMode.REAL:
        reason = real_classifier_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"real classifier mode is unavailable: {reason}")
    prepared_scenes = prepare_flyby_scenes(scenes, work_directory, config)
    environment = flyby_app_environment(app_environment)
    return [
        run_flyby_scene(prepared, backend, classifier_mode, work_directory, config, environment)
        for backend in backends
        for prepared in prepared_scenes
    ]


def gate_result_for(outcome: FlybySceneOutcome, run_label: str) -> GateResult:
    audibility = outcome.prepared.audibility
    return build_gate_result(
        gate=GATE_NAME,
        scenario=outcome.prepared.scene.name,
        backend=outcome.backend.value,
        classifier_mode=outcome.classifier_mode.value,
        metrics=outcome.metrics,
        criteria=outcome.criteria,
        effective_settings=outcome.replay.effective_settings,
        run_label=run_label,
        notes="live_feed = /ws/live track messages the frontend accepts; storage_poll = its 3 s /api/v1/tracks poll",
        extra={
            "live_message_type_counts": outcome.recording.message_type_counts(),
            "recorder_errors": outcome.recording.errors,
            "best_node_snr_db": list(audibility.best_node_snr_db) if audibility is not None else None,
        },
    )


def record_outcomes(
    outcomes: Sequence[FlybySceneOutcome], run_label: str, results_root: Path, document_path: Path | None
) -> list[tuple[GateResult, Path]]:
    """One JSON per (scene, backend) under ``<results_root>/drone_flyby/<scene>/``; optional markdown rows."""
    written = []
    for outcome in outcomes:
        result = gate_result_for(outcome, run_label)
        json_path = write_gate_result(result, results_root)
        if document_path is not None:
            record_gate_result_row(result, json_path, document_path)
        written.append((result, json_path))
    return written


def _parse_app_environment(entries: Sequence[str]) -> dict[str, str]:
    environment = {}
    for entry in entries:
        key, separator, value = entry.partition("=")
        if not separator or not key:
            raise SystemExit(f"--app-env expects KEY=VALUE, got {entry!r}")
        environment[key] = value
    return environment


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--backend", choices=[backend.value for backend in IngestBackend] + [BACKEND_CHOICE_BOTH], default=BACKEND_CHOICE_BOTH
    )
    parser.add_argument("--classifier", choices=[mode.value for mode in ClassifierMode], default=ClassifierMode.REAL.value)
    parser.add_argument("--run-label", default="latest")
    parser.add_argument("--scene", action="append", choices=[scene.name for scene in ALL_FLYBY_GATE_SCENES])
    parser.add_argument("--work-directory", type=Path, default=None, help="default: a new temporary directory")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--document-path", type=Path, default=DEFAULT_RESULTS_DOCUMENT)
    parser.add_argument("--no-document", action="store_true", help="write JSON results only")
    parser.add_argument("--app-env", action="append", default=[], help="KEY=VALUE app environment override")
    return parser


def _summary_line(result: GateResult) -> str:
    criteria_text = ", ".join(
        f"{outcome.criterion.name}={outcome.observed!r}{'' if outcome.passed else ' FAIL'}" for outcome in result.outcomes
    )
    return f"{result.scenario:34s} {result.backend:14s} {'PASS' if result.passed else 'FAIL'}  {criteria_text}"


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _argument_parser().parse_args(argv)
    backends = (
        list(IngestBackend) if arguments.backend == BACKEND_CHOICE_BOTH else [IngestBackend(arguments.backend)]
    )
    scenes = [scene for scene in ALL_FLYBY_GATE_SCENES if not arguments.scene or scene.name in arguments.scene]
    work_directory = arguments.work_directory or Path(tempfile.mkdtemp(prefix="drone_flyby_gate_"))
    outcomes = run_drone_flyby_gate(
        backends,
        ClassifierMode(arguments.classifier),
        work_directory,
        scenes=scenes,
        app_environment=_parse_app_environment(arguments.app_env),
    )
    written = record_outcomes(
        outcomes, arguments.run_label, arguments.results_root, None if arguments.no_document else arguments.document_path
    )
    for result, json_path in written:
        print(_summary_line(result))
        print(f"    {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
