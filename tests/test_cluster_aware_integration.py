from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.cluster_registry import ClusterRegistry
from minimappr.core.fusion_node import EventCandidate, FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.pair_timing_uncertainty import NodeClockEvidence
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import ClusterSpec, GeoPoint, LocalizationResult, NodeSpec, NodeType, SyncGrade, TimeQuality
from minimappr.storage.db import Storage


SAMPLE_RATE_HZ = 16_000
START_TIME_NS = 1_000_000_000
SAMPLE_COUNT = 640
WINDOW_SECONDS = SAMPLE_COUNT / SAMPLE_RATE_HZ
EVENT_TIME_NS = START_TIME_NS + int(round((WINDOW_SECONDS / 2.0) * 1_000_000_000))


class _CapturingLocalizer:
    def __init__(self) -> None:
        self.calls = 0
        self.sensor_ids: list[str] = []
        self.sensor_timing_uncertainty_seconds: dict[str, float] | None = None
        self.cross_node_untrusted_sensor_ids: frozenset[str] | None = None

    def localize(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
    ) -> LocalizationResult:
        del sensor_windows, sample_rate_hz, temperature_c, humidity_fraction
        self.calls += 1
        self.sensor_ids = sorted(sensor_positions.keys())
        self.sensor_timing_uncertainty_seconds = sensor_timing_uncertainty_seconds
        self.cross_node_untrusted_sensor_ids = cross_node_untrusted_sensor_ids
        return LocalizationResult(
            position_m=(1.0, 1.0, 2.0),
            confidence=0.8,
            gdop=1.0,
            reference_sensor=self.sensor_ids[0],
            tdoa_s={},
        )


def _single_mic_node(node_id: str, position_m: tuple[float, float, float]) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        node_type=NodeType.POINT,
        position_m=position_m,
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
    )


async def _build_fusion(
    tmp_path: Path,
    *,
    cluster_aware_localization: bool,
    localizer,
    cluster_registry: ClusterRegistry,
) -> tuple[FusionNode, Storage, NodeRegistry, MultiSensorBuffer]:
    settings = Settings(
        db_path=tmp_path / "cluster_aware.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        trigger_rms=0.001,
        trigger_cooldown_seconds=0.0,
        localization_window_seconds=WINDOW_SECONDS,
        classification_window_seconds=WINDOW_SECONDS,
        max_sensor_buffer_seconds=2.0,
        min_sensors_for_3d=4,
        min_sensors_for_2d=3,
        fusion_worker_count=1,
        fusion_event_queue_size=8,
        cluster_aware_localization=cluster_aware_localization,
    )
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)

    storage = Storage(settings.db_path)
    await storage.initialize()
    registry = NodeRegistry()
    buffer = MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds)
    tracker = TrackManager(settings)
    coordinate_frame = LocalCoordinateFrame(
        origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0),
        mode="flat",
    )
    zone_matcher = ZoneMatcher(storage=storage)

    async def _live(payload: dict) -> None:
        _ = payload

    fusion = FusionNode(
        settings=settings,
        registry=registry,
        buffer=buffer,
        localizer=localizer,
        classifier=HeuristicClassifier(),
        tracker=tracker,
        storage=storage,
        live_callback=_live,
        coordinate_frame=coordinate_frame,
        zone_matcher=zone_matcher,
        cluster_registry=cluster_registry,
    )
    return fusion, storage, registry, buffer


@pytest.mark.asyncio
async def test_cluster_aware_localization_uses_cluster_sensor_scope(tmp_path: Path) -> None:
    cluster_registry = ClusterRegistry()
    localizer = _CapturingLocalizer()
    fusion, storage, registry, buffer = await _build_fusion(
        tmp_path,
        cluster_aware_localization=True,
        localizer=localizer,
        cluster_registry=cluster_registry,
    )

    nodes = {
        "n0": (0.0, 0.0, 2.0),
        "n1": (2.0, 0.0, 2.0),
        "n2": (2.0, 2.0, 2.0),
        "n3": (0.0, 2.0, 2.0),
    }
    try:
        for node_id, position in nodes.items():
            await registry.upsert(_single_mic_node(node_id, position), last_seen_ns=START_TIME_NS)
        for node_id in ("n0", "n1", "n2"):
            await registry.record_node_clock_evidence(node_id, NodeClockEvidence(TimeQuality.GPS_LOCKED.value))
        await registry.record_node_clock_evidence("n3", NodeClockEvidence(TimeQuality.NTP_DISCIPLINED.value))

        await cluster_registry.upsert(ClusterSpec(
            id="square",
            member_node_ids=list(nodes.keys()),
            declared_sync_grade=SyncGrade.GPS_PPS,
        ))
        await cluster_registry.update_node_memberships(registry)

        samples = np.ones(SAMPLE_COUNT, dtype=np.float32) * 0.1
        for node_id in nodes:
            await buffer.append(
                sensor_id=f"{node_id}:ch0",
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_TIME_NS,
                samples=samples,
            )

        localized = await fusion._localize_candidate(
            EventCandidate(
                id="evt-0001",
                source_node_id="n0",
                event_time_ns=EVENT_TIME_NS,
                sample_rate_hz=SAMPLE_RATE_HZ,
                source_type="raw_sensor",
                time_quality=TimeQuality.GPS_LOCKED,
                source_observation_ids=[],
            )
        )

        assert localized is not None
        assert localizer.calls == 1
        assert localizer.sensor_ids == ["n0:ch0", "n1:ch0", "n2:ch0", "n3:ch0"]
        assert localized.selected_sensor_ids == ["n0:ch0", "n1:ch0", "n2:ch0", "n3:ch0"]
        # Per-node clock 1σ from the class defaults; the NTP node is kept, with
        # a wider uncertainty, never dropped (P9).
        assert localizer.sensor_timing_uncertainty_seconds == {
            "n0:ch0": pytest.approx(1.0e-6),
            "n1:ch0": pytest.approx(1.0e-6),
            "n2:ch0": pytest.approx(1.0e-6),
            "n3:ch0": pytest.approx(2.0e-3),
        }
        assert localizer.cross_node_untrusted_sensor_ids is None
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_cluster_solve_hands_the_localizer_a_skewed_free_running_member(tmp_path: Path) -> None:
    """A member whose clock is FREE_RUNNING and skewed past trust stays in the
    solve (its within-node pairs count) but is named so the localizer refuses
    its cross-node pairs (core/cross_node_timing_trust.py)."""
    cluster_registry = ClusterRegistry()
    localizer = _CapturingLocalizer()
    fusion, storage, registry, buffer = await _build_fusion(
        tmp_path,
        cluster_aware_localization=True,
        localizer=localizer,
        cluster_registry=cluster_registry,
    )
    nodes = {"n0": (0.0, 0.0, 2.0), "n1": (2.0, 0.0, 2.0), "n2": (2.0, 2.0, 2.0), "n3": (0.0, 2.0, 2.0)}
    try:
        for node_id, position in nodes.items():
            await registry.upsert(_single_mic_node(node_id, position), last_seen_ns=START_TIME_NS)
            await registry.record_node_clock_evidence(node_id, NodeClockEvidence(TimeQuality.GPS_LOCKED.value))
        await registry.record_node_clock_evidence(
            "n3", NodeClockEvidence(TimeQuality.FREE_RUNNING.value, cross_node_timing_untrusted=True)
        )
        await cluster_registry.upsert(
            ClusterSpec(id="square", member_node_ids=list(nodes), declared_sync_grade=SyncGrade.GPS_PPS)
        )
        await cluster_registry.update_node_memberships(registry)
        for node_id in nodes:
            await buffer.append(
                sensor_id=f"{node_id}:ch0",
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_TIME_NS,
                samples=np.ones(SAMPLE_COUNT, dtype=np.float32) * 0.1,
            )

        localized = await fusion._localize_candidate(
            EventCandidate(
                id="evt-skewed",
                source_node_id="n0",
                event_time_ns=EVENT_TIME_NS,
                sample_rate_hz=SAMPLE_RATE_HZ,
                source_type="raw_sensor",
                time_quality=TimeQuality.GPS_LOCKED,
                source_observation_ids=[],
            )
        )

        assert localized is not None
        assert localizer.sensor_ids == ["n0:ch0", "n1:ch0", "n2:ch0", "n3:ch0"]
        assert localizer.cross_node_untrusted_sensor_ids == frozenset({"n3:ch0"})
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_cluster_aware_localization_excludes_unplaced_cluster_member(tmp_path: Path) -> None:
    cluster_registry = ClusterRegistry()
    localizer = _CapturingLocalizer()
    fusion, storage, registry, buffer = await _build_fusion(
        tmp_path,
        cluster_aware_localization=True,
        localizer=localizer,
        cluster_registry=cluster_registry,
    )

    nodes = {
        "n0": (0.0, 0.0, 2.0),
        "n1": (2.0, 0.0, 2.0),
        "n2": (2.0, 2.0, 2.0),
        "n3": (0.0, 2.0, 2.0),
        # No-fix node: its registration position is a placeholder that must not join a solve.
        "n4": (50.0, 50.0, 2.0),
    }
    try:
        for node_id, position in nodes.items():
            await registry.upsert(_single_mic_node(node_id, position), last_seen_ns=START_TIME_NS)
            await registry.record_node_clock_evidence(node_id, NodeClockEvidence(TimeQuality.GPS_LOCKED.value))
        await registry.set_node_unplaced("n4", True)

        await cluster_registry.upsert(ClusterSpec(
            id="square",
            member_node_ids=list(nodes.keys()),
            declared_sync_grade=SyncGrade.GPS_PPS,
        ))
        await cluster_registry.update_node_memberships(registry)

        samples = np.ones(SAMPLE_COUNT, dtype=np.float32) * 0.1
        for node_id in nodes:
            await buffer.append(
                sensor_id=f"{node_id}:ch0",
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_TIME_NS,
                samples=samples,
            )

        localized = await fusion._localize_candidate(
            EventCandidate(
                id="evt-unplaced",
                source_node_id="n0",
                event_time_ns=EVENT_TIME_NS,
                sample_rate_hz=SAMPLE_RATE_HZ,
                source_type="raw_sensor",
                time_quality=TimeQuality.GPS_LOCKED,
                source_observation_ids=[],
            )
        )

        assert localizer.sensor_ids == ["n0:ch0", "n1:ch0", "n2:ch0", "n3:ch0"]
        assert localized is not None
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_sensor_whose_node_left_the_registry_leaves_the_solve(tmp_path: Path) -> None:
    """Selected, then its node vanished from the registry (deleted mid-solve):
    with an untrusted clock in the solve it has no node to pair by, so it is
    dropped rather than raising out of the solve (clock trust fails closed)."""
    cluster_registry = ClusterRegistry()
    localizer = _CapturingLocalizer()
    fusion, storage, registry, buffer = await _build_fusion(
        tmp_path, cluster_aware_localization=False, localizer=localizer, cluster_registry=cluster_registry
    )
    nodes = {f"n{index}": (2.0 * index, float(index % 2), 2.0) for index in range(5)}
    try:
        for node_id, position in nodes.items():
            await registry.upsert(_single_mic_node(node_id, position), last_seen_ns=START_TIME_NS)
            await registry.record_node_clock_evidence(node_id, NodeClockEvidence(TimeQuality.GPS_LOCKED.value))
            # Padded both sides: the solve's snapshot still holds n4 (deleted
            # after it), so the span covers its 8 m baseline, past one window.
            await buffer.append(
                sensor_id=f"{node_id}:ch0",
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_TIME_NS - int(round(WINDOW_SECONDS / 2.0 * 1_000_000_000)),
                samples=np.ones(2 * SAMPLE_COUNT, dtype=np.float32) * 0.1,
            )
        await registry.record_node_clock_evidence(
            "n1", NodeClockEvidence(TimeQuality.FREE_RUNNING.value, cross_node_timing_untrusted=True)
        )
        registered_sensor_node_ids = registry.sensor_node_ids

        async def sensor_node_ids_after_n4_deleted(sensor_ids=None):
            return {sid: node for sid, node in (await registered_sensor_node_ids(sensor_ids)).items() if node != "n4"}

        registry.sensor_node_ids = sensor_node_ids_after_n4_deleted
        localized = await fusion._localize_candidate(
            EventCandidate(
                id="evt-deleted-node",
                source_node_id="n0",
                event_time_ns=EVENT_TIME_NS,
                sample_rate_hz=SAMPLE_RATE_HZ,
                source_type="raw_sensor",
                time_quality=TimeQuality.GPS_LOCKED,
                source_observation_ids=[],
            )
        )

        assert localized is not None
        assert localizer.sensor_ids == ["n0:ch0", "n1:ch0", "n2:ch0", "n3:ch0"]
        assert localizer.cross_node_untrusted_sensor_ids == frozenset({"n1:ch0"})
    finally:
        await storage.close()


def test_settings_from_env_reads_cluster_aware_localization(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAPPR_CLUSTER_AWARE_LOCALIZATION", "true")

    settings = Settings.from_env()

    assert settings.cluster_aware_localization is True
    assert settings.localization_config().cluster_aware_localization is True