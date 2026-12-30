"""Continuous-source cadence (plan 2D): the Python scheduler against the shared
fixture (Rust twin: ``minimappr-core/src/detector_families/continuous_source_cadence_tests.rs``),
the ingest-facing per-gate wrapper, and the tracker rule that a cadence fix
may update but never start a track."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind
from minimappr.config import Settings
from minimappr.core.continuous_source_cadence import (
    CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND,
    CONTINUOUS_SOURCE_SITE_GATE_KEY,
    ContinuousSourceCadenceConfig,
    ContinuousSourceCadencePhase,
    ContinuousSourceCadenceScheduler,
    IngestContinuousSourceCadence,
    continuous_source_trigger_open,
)
from minimappr.core.detector_family_config import (
    DetectorFamily,
    DetectorFamilyEnables,
    builtin_detector_family_policy,
    resolve_detector_family_policies,
)
from minimappr.core.fusion_node import FusionMetrics
from minimappr.core.localized_render_handoff_hooks import SOLVE_ORIGIN_PYTHON_INGEST
from minimappr.core.position_observation import position_observation_from_localized_product
from minimappr.core.solve_track_start_policy import (
    DETECTOR_FAMILY_BY_ATTEMPT_KIND,
    track_start_denied_attempt_kinds,
)
from minimappr.core.tracking import TrackManager
from tests.test_position_observation_pipeline import (
    T0_NS,
    _localized_product,
    _observe,
    _pipeline,
    _visible_track,
)

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "continuous_source_cadence_cases.json"
CASES = json.loads(FIXTURE_PATH.read_text())["cases"]
NS_PER_100_MS = 100_000_000


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_python_scheduler_matches_the_shared_fixture(case: dict) -> None:
    scheduler = ContinuousSourceCadenceScheduler(ContinuousSourceCadenceConfig(**case["config"]))
    due, phases = [], []
    for index, frame in enumerate(case["frames"]):
        decision = scheduler.observe(**frame)
        if decision.cadence_solve_due:
            due.append(index)
        phases.append(decision.phase.value)
    assert due == case["expect_due_frame_indices"]
    assert phases == case["expect_phases"]


def test_config_comes_from_the_continuous_source_policy() -> None:
    policy = builtin_detector_family_policy(DetectorFamily.CONTINUOUS_SOURCE)
    config = ContinuousSourceCadenceConfig.from_policy(policy)
    assert config is not None and config.cadence_seconds == policy.cadence_seconds == 0.5
    assert ContinuousSourceCadenceConfig.from_policy(builtin_detector_family_policy(DetectorFamily.BROADBAND)) is None


def test_ingest_wrapper_is_off_by_default_and_keyed_per_gate() -> None:
    assert IngestContinuousSourceCadence.from_policy_set(Settings().detector_family_policy_set()) is None
    enabled = Settings(localization_continuous_source_cadence_enabled=True)
    cadence = IngestContinuousSourceCadence.from_policy_set(enabled.detector_family_policy_set())
    assert cadence is not None

    def feed(gate_key: str, frame_index: int) -> bool:
        return cadence.observe_frame(
            gate_key=gate_key,
            audio_end_ns=T0_NS + frame_index * NS_PER_100_MS,
            trigger_open_evidence=True,
            other_solve_opened=False,
        )

    site_due = [index for index in range(11) if feed(CONTINUOUS_SOURCE_SITE_GATE_KEY, index)]
    assert site_due == [5, 10]
    assert cadence.phase(CONTINUOUS_SOURCE_SITE_GATE_KEY) is ContinuousSourceCadencePhase.OPEN
    # Another gate has its own schedule.
    assert cadence.phase("node-b") is ContinuousSourceCadencePhase.CLOSED
    assert not feed("node-b", 10)
    cadence.forget_gate(CONTINUOUS_SOURCE_SITE_GATE_KEY)
    assert cadence.phase(CONTINUOUS_SOURCE_SITE_GATE_KEY) is ContinuousSourceCadencePhase.CLOSED


def test_trigger_open_is_the_ingest_level_condition_without_the_cooldown() -> None:
    assert continuous_source_trigger_open(frame_energy=0.02, trigger_rms=0.015, relatively_loud=False)
    assert continuous_source_trigger_open(frame_energy=0.001, trigger_rms=0.015, relatively_loud=True)
    assert not continuous_source_trigger_open(frame_energy=0.001, trigger_rms=0.015, relatively_loud=False)


def test_attempt_kind_family_map_covers_every_attempt_kind() -> None:
    assert set(DETECTOR_FAMILY_BY_ATTEMPT_KIND) == set(SolveAttemptKind)
    assert DETECTOR_FAMILY_BY_ATTEMPT_KIND[SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE] is DetectorFamily.CONTINUOUS_SOURCE


def test_default_policy_denies_track_start_only_to_cadence_solves() -> None:
    assert track_start_denied_attempt_kinds(Settings().detector_family_policy_set()) == {
        CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND
    }
    overridden = resolve_detector_family_policies({"impulse": {"may_start_track": False}}, DetectorFamilyEnables())
    assert SolveAttemptKind.EVENT_TRIGGER_IMPULSE.value in track_start_denied_attempt_kinds(overridden)


def _python_cadence_product(candidate_id: str, position_m, event_time_ns: int = T0_NS):
    product = _localized_product(candidate_id=candidate_id, position_m=position_m, event_time_ns=event_time_ns)
    product.candidate.attempt_kind = CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND
    return product


def test_python_ingest_cadence_candidate_is_not_event_triggered() -> None:
    observation = position_observation_from_localized_product(
        _python_cadence_product("evt-cadence", (1.0, 2.0, 3.0)),
        reporting_modality="localized",
        solve_origin=SOLVE_ORIGIN_PYTHON_INGEST,
    )
    assert observation.attempt_kind == CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND
    assert not observation.event_triggered
    trigger_observation = position_observation_from_localized_product(
        _localized_product(candidate_id="evt-trigger", position_m=(1.0, 2.0, 3.0)),
        reporting_modality="localized",
        solve_origin=SOLVE_ORIGIN_PYTHON_INGEST,
    )
    assert trigger_observation.attempt_kind is None and trigger_observation.event_triggered


async def test_cadence_fix_updates_but_never_starts_a_track() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(tracker, metrics)
    await _observe(pipeline, _python_cadence_product("evt-cadence-1", (5.0, 5.0, 1.0)), SOLVE_ORIGIN_PYTHON_INGEST)
    rust_cadence = _localized_product(
        candidate_id="rust-cadence",
        position_m=(60.0, 0.0, 1.0),
        solve_id="solve-cadence",
        attempt_kind=CONTINUOUS_SOURCE_CADENCE_ATTEMPT_KIND,
    )
    await _observe(pipeline, rust_cadence, SOLVE_ORIGIN_PYTHON_INGEST)
    await pipeline.drain()
    assert await tracker.snapshot(include_hidden=True) == []
    assert metrics.position_observations_track_not_started == 2

    existing = await _visible_track(tracker, (100.0, 0.0, 1.0))
    await _observe(
        pipeline,
        _python_cadence_product("evt-cadence-2", (100.5, 0.0, 1.0), event_time_ns=T0_NS + 500_000_000),
        SOLVE_ORIGIN_PYTHON_INGEST,
    )
    await pipeline.drain()
    [track] = await tracker.snapshot()
    assert track.id == existing.id and track.update_count == 2


async def test_policy_override_denies_an_event_family_track_start() -> None:
    tracker, metrics = TrackManager(Settings()), FusionMetrics()
    pipeline = _pipeline(
        tracker, metrics, localization_detector_family_policies={"broadband": {"may_start_track": False}}
    )
    await _observe(pipeline, _localized_product(candidate_id="evt-1", position_m=(1.0, 1.0, 1.0), solve_id="solve-1"), SOLVE_ORIGIN_PYTHON_INGEST)
    await pipeline.drain()
    assert await tracker.snapshot(include_hidden=True) == []
