"""Wave 2 integrator wiring (use-case plan 2G): Python direct ingest's one
detector-family path (impulse 2A, sustained narrowband 2C, continuous-source
cadence 2D) through ``FusionNode.ingest``, the family solve window/clip,
the new Settings keys and their handoff, the node trigger-state reset, the
bearing-fusion source velocity and the drone gate's shipped environment.
Every flag defaults off, so default runs are unchanged."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.base import ClassificationResult
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.classifiers.score_pooling import (
    ClassifierScorePoolingRequest,
    current_classifier_score_pooling_request,
    product_score_pooling_override,
)
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.bearing_fusion_track_velocity import track_velocity_on_cone
from minimappr.core.classification import ClassificationOrchestrator
from minimappr.core.detector_family_config import DetectorFamily
from minimappr.core.faint_continuous_detection_settings import FAINT_CONTINUOUS_DETECTION_SETTING_KEYS
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.impulse_detector_family import (
    CLASSIFIER_CLIP_END_FEATURE_KEY,
    CLASSIFIER_CLIP_START_FEATURE_KEY,
)
from minimappr.core.ingest_node_state_reset import NodeTriggerStateResetTracker
from minimappr.core.ingest_relative_trigger import NoiseFloorRelativeTrigger
from minimappr.core.localization import LocalizationEngine
from minimappr.core.localization_event_timing import DerivedEventTiming
from minimappr.core.multi_node_bearing_fusion import BearingObservation
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.python_ingest_detector_family_solve import (
    candidate_is_continuous_source_cadence,
    family_classification_features,
    family_classification_score_pooling_request,
    family_classifier_clip_span,
    family_node_local_window_seconds,
    family_solve_reads_every_covered_sensor,
    family_solve_window,
)
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment
from minimappr.models import GeoPoint, IngestFrameRequest, NodeSpec, NodeType, TrackState
from minimappr.sim.drone_flyby_gate import flyby_app_environment
from minimappr.storage.db import Storage
from minimappr.utils.audio import encode_pcm16le_b64

NANOSECONDS_PER_SECOND = 1_000_000_000
SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 1024
FRAME_DURATION_NS = FRAME_SAMPLES * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ
START_TIME_NS = 1_739_810_500_000_000_000
QUIET_NOISE_RMS = 0.002


async def _ignore_live_payload(payload: dict) -> None:
    return None


async def _fusion(tmp_path: Path, **overrides) -> tuple[FusionNode, Storage]:
    settings = Settings(
        db_path=tmp_path / "wave2.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        fusion_worker_count=1,
        max_sensor_buffer_seconds=8.0,
        classification_window_seconds=0.0,
        **overrides,
    )
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=_ignore_live_payload,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    return fusion, storage


_NODE = NodeSpec(
    id="tetra-a",
    node_type=NodeType.SIRITH_TETRA,
    position_m=(0.0, 0.0, 1.5),
    sensor_offsets_m=[(0.03, 0.0, 0.0), (-0.03, 0.0, 0.0), (0.0, 0.03, 0.0), (0.0, 0.0, 0.03)],
    capabilities=["audio"],
    metadata={"boot_count": 1},
)


def _noise(seed: int, rms: float) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, rms, size=(4, FRAME_SAMPLES)).astype(np.float32)


def _shared_sound(seed: int, rms: float) -> np.ndarray:
    """One sound on every microphone plus a little noise of their own; a trigger
    needs the microphones to agree."""
    sound = np.random.default_rng(10_000 + seed).normal(0.0, rms, size=FRAME_SAMPLES)
    return (sound + _noise(seed, 0.1 * rms)).astype(np.float32)


async def _ingest(fusion: FusionNode, frame_index: int, samples: np.ndarray):
    return await fusion.ingest(
        IngestFrameRequest(
            node=_NODE,
            frame={
                "start_time_ns": START_TIME_NS + frame_index * FRAME_DURATION_NS,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "channels": 4,
                "encoding": "pcm16le",
                "samples_b64": encode_pcm16le_b64(samples),
                "sequence": frame_index,
                "time_quality": "gps_locked",
            },
        )
    )


def _drain_queued_candidates(fusion: FusionNode) -> list:
    candidates = []
    while not fusion._localization_queue.empty():
        candidates.append(fusion._localization_queue.get_nowait())
    return candidates


# --- one family path through Python ingest -----------------------------------


async def test_a_chip_the_broadband_gate_misses_opens_an_impulse_solve(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path, localization_impulse_family_enabled=True, trigger_rms=1.0)
    try:
        quiet_frames = 40  # ~2.6 s: past the floor's warm-up
        for frame_index in range(quiet_frames):
            response = await _ingest(fusion, frame_index, _noise(frame_index, QUIET_NOISE_RMS))
            assert response.triggered is False
        chip = _noise(quiet_frames, QUIET_NOISE_RMS)
        chip[:, 300:380] += np.random.default_rng(7).normal(0.0, 5 * QUIET_NOISE_RMS, size=(4, 80)).astype(np.float32)
        response = await _ingest(fusion, quiet_frames, chip)
        assert response.triggered is True
        (candidate,) = _drain_queued_candidates(fusion)
        assert candidate.attempt_kind == "event_trigger_impulse"
        opening = candidate.detector_family_opening
        assert opening.detector_family is DetectorFamily.IMPULSE
        assert candidate.event_time_ns == opening.candidate.event_time_ns
        # Committed once enqueued: a second chip inside the family cooldown is held.
        response = await _ingest(fusion, quiet_frames + 1, chip)
        assert response.triggered is False
        clip = family_classifier_clip_span(candidate)
        features = family_classification_features(candidate)
        assert (features[CLASSIFIER_CLIP_START_FEATURE_KEY], features[CLASSIFIER_CLIP_END_FEATURE_KEY]) == (
            clip.start_ns,
            clip.end_ns,
        )
        pooling = family_classification_score_pooling_request(candidate)
        assert pooling.pooling is ClassifierScorePooling.MAX_OVER_FRAMES
    finally:
        await storage.close()


async def test_an_open_source_solves_on_the_exact_cadence_after_one_event_fix(tmp_path: Path) -> None:
    fusion, storage = await _fusion(
        tmp_path, localization_continuous_source_cadence_enabled=True, trigger_rms=0.001, trigger_cooldown_seconds=0.8
    )
    try:
        responses = [await _ingest(fusion, index, _shared_sound(index, 0.05)) for index in range(48)]  # ~3 s
        candidates = _drain_queued_candidates(fusion)
        event_fixes = [candidate for candidate in candidates if candidate.attempt_kind is None]
        cadence_fixes = [candidate for candidate in candidates if candidate_is_continuous_source_cadence(candidate)]
        assert len(event_fixes) == 1, "cadence fixes hold the broadband trigger off (exact cadence)"
        assert len(cadence_fixes) >= 4
        assert all(candidate.attempt_kind == "continuous_source_cadence" for candidate in cadence_fixes)
        # Only the event fix is a trigger for the node.
        assert sum(response.triggered for response in responses) == 1
        cadence_times = [candidate.event_time_ns for candidate in cadence_fixes]
        gaps_seconds = np.diff(cadence_times) / NANOSECONDS_PER_SECOND
        assert np.all(gaps_seconds <= 0.5 + FRAME_DURATION_NS / NANOSECONDS_PER_SECOND + 1e-9)
    finally:
        await storage.close()


async def test_default_settings_build_no_family_dispatcher(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path)
    try:
        assert fusion._ingest_processor._detector_family_dispatcher is None
        assert fusion._ingest_processor._relative_trigger is not None
        assert fusion._ingest_processor._same_sound_gate is not None
    finally:
        await storage.close()


def test_family_solve_window_reads_the_policy_window_plus_cross_node_padding() -> None:
    from minimappr.core.fusion_stage_carriers import EventCandidate
    from minimappr.core.ingest_detector_families import DetectorFamilyTriggerOpening
    from minimappr.core.ingest_detector_family_types import DetectorFamilyCandidate
    from minimappr.models import TimeQuality

    policy = Settings(localization_continuous_source_cadence_enabled=True).detector_family_policy_set().policy(
        DetectorFamily.CONTINUOUS_SOURCE
    )
    opening = DetectorFamilyTriggerOpening(
        candidate=DetectorFamilyCandidate(DetectorFamily.CONTINUOUS_SOURCE, event_time_ns=5 * NANOSECONDS_PER_SECOND),
        trigger=None,
        policy=policy,
    )
    candidate = EventCandidate(
        id="evt",
        source_node_id="tetra-a",
        event_time_ns=5 * NANOSECONDS_PER_SECOND,
        sample_rate_hz=SAMPLE_RATE_HZ,
        source_type="audio",
        time_quality=TimeQuality.GPS_LOCKED,
        source_observation_ids=[],
        detector_family_opening=opening,
    )
    timing = DerivedEventTiming(
        cross_node_lag_seconds=0.3, event_span_seconds=0.68, coverage_total_cap_seconds=2.0, lag_bounded=False
    )
    center_ns, family_timing = family_solve_window(
        candidate, event_timing=timing, node_local_window_seconds=0.08, max_buffer_seconds=32.0
    )
    assert center_ns == 5 * NANOSECONDS_PER_SECOND
    assert family_timing.event_span_seconds == pytest.approx(policy.solve_window_seconds + (0.68 - 0.08))
    assert candidate_is_continuous_source_cadence(candidate)


def test_a_point_family_derives_its_cross_node_padding_from_its_own_window() -> None:
    """Sidecar parity (`derived_event_timing_for_node_local_window`): the
    impulse span is its 0.04 s window plus 2 x (lag - half that window), not
    the global 0.08 s window's padding."""
    from minimappr.core.fusion_stage_carriers import EventCandidate
    from minimappr.core.ingest_detector_families import DetectorFamilyTriggerOpening
    from minimappr.core.ingest_detector_family_types import DetectorFamilyCandidate
    from minimappr.core.localization_event_timing import CrossNodeGeometry, EventTimingConfig, derive_event_timing
    from minimappr.models import TimeQuality

    settings = Settings(localization_impulse_family_enabled=True)
    policy = settings.detector_family_policy_set().policy(DetectorFamily.IMPULSE)

    def candidate_with(opening):
        return EventCandidate(
            id="evt",
            source_node_id="tetra-a",
            event_time_ns=5 * NANOSECONDS_PER_SECOND,
            sample_rate_hz=SAMPLE_RATE_HZ,
            source_type="audio",
            time_quality=TimeQuality.GPS_LOCKED,
            source_observation_ids=[],
            detector_family_opening=opening,
        )

    impulse = candidate_with(
        DetectorFamilyTriggerOpening(
            candidate=DetectorFamilyCandidate(DetectorFamily.IMPULSE, event_time_ns=5 * NANOSECONDS_PER_SECOND),
            trigger=None,
            policy=policy,
        )
    )
    # Only a sustained call skips the broadband sensor-energy selection.
    assert not family_solve_reads_every_covered_sensor(impulse)
    assert not family_solve_reads_every_covered_sensor(candidate_with(None))
    sustained_policy = Settings(localization_sustained_narrowband_family_enabled=True).detector_family_policy_set()
    sustained = candidate_with(
        DetectorFamilyTriggerOpening(
            candidate=DetectorFamilyCandidate(
                DetectorFamily.SUSTAINED_NARROWBAND,
                event_time_ns=5 * NANOSECONDS_PER_SECOND,
                span_start_ns=4 * NANOSECONDS_PER_SECOND,
                span_end_ns=6 * NANOSECONDS_PER_SECOND,
            ),
            trigger=None,
            policy=sustained_policy.policy(DetectorFamily.SUSTAINED_NARROWBAND),
        )
    )
    assert family_solve_reads_every_covered_sensor(sustained)
    global_window = settings.localization_window_seconds
    assert family_node_local_window_seconds(sustained, global_window) == global_window
    family_window = family_node_local_window_seconds(impulse, global_window)
    assert family_window == pytest.approx(policy.solve_window_seconds)
    assert family_node_local_window_seconds(candidate_with(None), global_window) == global_window
    # A 10 m baseline: lag 29 ms, inside the global window's tolerance, beyond the impulse one's.
    geometry = CrossNodeGeometry(max_cross_node_distance_m=10.0)
    timing = derive_event_timing(
        geometry, 343.0, EventTimingConfig.from_settings(settings, node_local_window_seconds=family_window)
    )
    _, family_timing = family_solve_window(
        impulse, event_timing=timing, node_local_window_seconds=family_window, max_buffer_seconds=32.0
    )
    lag_seconds = 10.0 / 343.0
    assert family_timing.event_span_seconds == pytest.approx(family_window + 2.0 * (lag_seconds - 0.5 * family_window))


# --- classification pooling ----------------------------------------------------


class _RequestRecordingClassifier:
    def __init__(self) -> None:
        self.requests: list[ClassifierScorePoolingRequest] = []

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        self.requests.append(current_classifier_score_pooling_request())
        return ClassificationResult(label="Gunshot", confidence=0.9, scores={"Gunshot": 0.9}, features={})

    def cancel_pending(self) -> None:
        return None


def test_a_product_pooling_override_wins_over_the_configured_request() -> None:
    classifier = _RequestRecordingClassifier()
    configured = ClassifierScorePoolingRequest(ClassifierScorePooling.MEAN, include_segment_rows=True)
    impulse = ClassifierScorePoolingRequest(ClassifierScorePooling.MAX_OVER_FRAMES, include_segment_rows=True)
    orchestrator = ClassificationOrchestrator(
        classifier=classifier,
        storage=None,
        taxonomy_provider=None,
        environment_provider=None,
        score_pooling_request=configured,
    )

    async def classify_twice() -> None:
        with product_score_pooling_override(impulse):
            await orchestrator.rerun_classifier_on_prepared_signal(np.zeros(160, dtype=np.float32), SAMPLE_RATE_HZ)
        with product_score_pooling_override(None):
            await orchestrator.rerun_classifier_on_prepared_signal(np.zeros(160, dtype=np.float32), SAMPLE_RATE_HZ)

    asyncio.run(classify_twice())
    assert classifier.requests == [impulse, configured]


# --- Settings registration and handoff -----------------------------------------


def test_new_keys_reach_flat_config_restart_lists_and_the_sidecar_env() -> None:
    from minimappr.api import config_patch_restart_keys as restart_keys

    restart_required = restart_keys.python_ingest_restart_required_keys()
    for key in (
        *FAINT_CONTINUOUS_DETECTION_SETTING_KEYS,
        "trigger_noise_floor_relative_enabled",
        "trigger_short_block_excess_enabled",
        "omni_scan_min_rms",
        "localization_impulse_family_enabled",
    ):
        assert key in restart_required, key
    assert "dsp_stream_inactivity_evict_seconds" in restart_keys.rust_ingest_restart_required_keys()
    environment = build_ingest_sidecar_environment(
        Settings(dsp_stream_inactivity_evict_seconds=120), default_classifier_command_json_builder=lambda _: None
    )
    assert environment["MINIMAPPR_DSP_STREAM_INACTIVITY_EVICT_SECONDS"] == "120"


def test_new_keys_validate() -> None:
    with pytest.raises(ValueError, match="omni_scan_relative_db"):
        Settings(omni_scan_relative_db=0.0)
    with pytest.raises(ValueError, match="dsp_stream_inactivity_evict_seconds"):
        Settings(dsp_stream_inactivity_evict_seconds=0)
    timing = Settings(multi_node_bearing_propagation_margin_seconds=0.5).bearing_fusion_timing_config()
    assert timing.propagation_margin_seconds == 0.5
    gate = Settings(omni_scan_noise_floor_relative_enabled=True, omni_scan_relative_db=6.0).omni_scan_noise_floor_gate_config()
    assert (gate.enabled, gate.relative_db) == (True, 6.0)


# --- node trigger-state reset ---------------------------------------------------


def test_a_reboot_or_a_long_gap_resets_the_node_trigger_state() -> None:
    tracker = NodeTriggerStateResetTracker(inactivity_reset_seconds=60.0)
    assert tracker.observe("a", "boot-1", 0) is False
    assert tracker.observe("a", "boot-1", 30 * NANOSECONDS_PER_SECOND) is False
    assert tracker.observe("a", "boot-2", 31 * NANOSECONDS_PER_SECOND) is True
    assert tracker.observe("a", "boot-2", 200 * NANOSECONDS_PER_SECOND) is True
    trigger = NoiseFloorRelativeTrigger(Settings().relative_trigger_config())
    trigger.observe("a", 0.01, 0.02)
    assert trigger.floor_rms("a") is not None
    trigger.forget_node("a")
    assert trigger.floor_rms("a") is None


# --- bearing fusion source velocity ----------------------------------------------


def _cone() -> BearingObservation:
    return BearingObservation(
        node_id="a",
        origin_m=np.zeros(3),
        direction=np.array([1.0, 0.0, 0.0]),
        lateral_std_m=10.0,
        confidence=0.8,
        event_time_ns=0,
        range_prior_m=100.0,
        expiry_ns=1,
    )


def _track(track_id: str, position_m, velocity_mps) -> TrackState:
    return TrackState(
        id=track_id, label="drone", position_m=position_m, velocity_mps=velocity_mps, first_seen_ns=0, last_seen_ns=0
    )


def test_the_one_moving_track_on_the_cone_supplies_the_velocity() -> None:
    moving = _track("t1", (500.0, 20.0, 0.0), (0.0, 15.0, 0.0))
    behind = _track("t2", (-500.0, 0.0, 0.0), (5.0, 0.0, 0.0))
    off_cone = _track("t3", (100.0, 300.0, 0.0), (5.0, 0.0, 0.0))
    velocity = track_velocity_on_cone(_cone(), [moving, behind, off_cone], max_miss_sigma=3.0)
    np.testing.assert_allclose(velocity, [0.0, 15.0, 0.0])
    second_on_cone = _track("t4", (300.0, -10.0, 0.0), (1.0, 0.0, 0.0))
    assert track_velocity_on_cone(_cone(), [moving, second_on_cone], max_miss_sigma=3.0) is None
    stationary = _track("t5", (300.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert track_velocity_on_cone(_cone(), [stationary], max_miss_sigma=3.0) is None


# --- drone flyby gate environment ------------------------------------------------


def test_the_drone_gate_runs_the_shipped_cooldown_unless_overridden() -> None:
    shipped = flyby_app_environment()
    assert float(shipped["MINIMAPPR_TRIGGER_COOLDOWN_SECONDS"]) == Settings().trigger_cooldown_seconds
    overridden = flyby_app_environment({"MINIMAPPR_TRIGGER_COOLDOWN_SECONDS": "0.1"})
    assert overridden["MINIMAPPR_TRIGGER_COOLDOWN_SECONDS"] == "0.1"
