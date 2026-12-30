"""Plan 3E continuous-source classifier clips: the shared clip rule (Rust
twin ``dsp_continuous_classifier_clip_tests.rs``), Python direct ingest's
clip product, and the Settings handoff."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.config import Settings
from minimappr.core.continuous_classifier_clip import (
    ContinuousClassifierClipConfig,
    ContinuousClassifierClipRateLimiter,
    continuous_classifier_clip_admitted,
    continuous_classifier_clip_span,
    seconds_to_nanoseconds_half_away_from_zero,
)
from minimappr.core.continuous_classifier_clip_settings import (
    CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS,
    continuous_classifier_clip_setting_errors,
    sidecar_continuous_classifier_clip_environment,
)
from minimappr.core.continuous_source_cadence import (
    IngestContinuousSourceCadence,
    continuous_source_cadence_solve_center_time_ns,
)
from minimappr.core.detector_family_config import (
    DetectorFamily,
    DetectorFamilyEnables,
    resolve_detector_family_policies,
)
from minimappr.core.fusion_stage_carriers import EventCandidate, LocalizedCandidate
from minimappr.core.ingest_detector_families import DetectorFamilyTriggerOpening
from minimappr.core.ingest_detector_family_adapters import ContinuousSourceIngestFamily
from minimappr.core.ingest_detector_family_types import DetectorFamilyCandidate, IngestDetectorFamilyFrame
from minimappr.core.python_ingest_continuous_classifier_clip import (
    CLASSIFIER_CLIP_END_FEATURE_KEY,
    CLASSIFIER_CLIP_KIND_FEATURE_KEY,
    CLASSIFIER_CLIP_START_FEATURE_KEY,
    PythonIngestContinuousClassifierClips,
    python_direct_classifier_clip_kind,
)
from minimappr.models import TimeQuality

pytestmark = pytest.mark.parity

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "continuous_classifier_clip_cases.json"
NANOSECONDS_PER_SECOND = 1_000_000_000
SAMPLE_RATE_HZ = 16_000
SOLVE_CENTER_NS = 50 * NANOSECONDS_PER_SECOND


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _fixture()["bounds_cases"], ids=lambda case: case["name"])
def test_clip_span_matches_the_shared_fixture(case: dict) -> None:
    span = continuous_classifier_clip_span(
        solve_center_time_ns=case["solve_center_time_ns"],
        placement_window_seconds=case["placement_window_seconds"],
        clip_seconds=case["clip_seconds"],
    )
    assert (span.start_ns, span.end_ns) == (case["expected_clip_start_ns"], case["expected_clip_end_ns"])


@pytest.mark.parametrize("case", _fixture()["cadence_solve_centre_cases"], ids=lambda case: case["name"])
def test_cadence_solve_centre_matches_the_shared_fixture(case: dict) -> None:
    """Both paths centre a cadence solve half the policy window before the frame end."""
    assert (
        continuous_source_cadence_solve_center_time_ns(case["frame_end_time_ns"], case["solve_window_seconds"])
        == case["expected_solve_center_time_ns"]
    )


def test_the_python_cadence_family_places_its_solve_by_the_shared_rule() -> None:
    settings = Settings(localization_continuous_source_cadence_enabled=True)
    policy_set = settings.detector_family_policy_set()
    family = ContinuousSourceIngestFamily(
        IngestContinuousSourceCadence.from_policy_set(policy_set),
        solve_window_seconds=policy_set.policy(DetectorFamily.CONTINUOUS_SOURCE).effective_solve_window_seconds(
            settings.localization_window_seconds
        ),
    )
    frame_seconds = 0.032
    due: list[tuple[int, int]] = []
    for frame_index in range(64):  # ~2 s of open evidence
        frame_end_time_ns = SOLVE_CENTER_NS + round(frame_index * frame_seconds * NANOSECONDS_PER_SECOND)
        candidate = family.observe_frame(
            IngestDetectorFamilyFrame(
                node_id="tetra-a",
                channels=np.zeros((4, 512), dtype=np.float32),
                sample_rate_hz=SAMPLE_RATE_HZ,
                frame_end_time_ns=frame_end_time_ns,
                node_position_m=None,
                time_quality="gps_locked",
                broadband_level_open=True,
            )
        )
        if candidate is not None:
            due.append((frame_end_time_ns, candidate.event_time_ns))
    assert due
    # The shipped policy window (0.25 s): the window ends at the frame end.
    assert all(event_time_ns == frame_end_ns - NANOSECONDS_PER_SECOND // 8 for frame_end_ns, event_time_ns in due)


@pytest.mark.parametrize("case", _fixture()["rate_limit_cases"], ids=lambda case: case["name"])
def test_rate_limit_matches_the_shared_fixture(case: dict) -> None:
    min_interval_ns = seconds_to_nanoseconds_half_away_from_zero(case["min_interval_seconds"])
    last_clip_end_ns = None
    admitted = []
    for clip_end_ns in case["clip_end_ns_sequence"]:
        ok = continuous_classifier_clip_admitted(last_clip_end_ns, clip_end_ns, min_interval_ns)
        admitted.append(ok)
        if ok:
            last_clip_end_ns = clip_end_ns
    assert admitted == case["expected_admitted"]


def _config(*, enabled: bool = True, cadence_enabled: bool = True, min_interval_seconds: float = 2.0):
    policy_set = resolve_detector_family_policies({}, DetectorFamilyEnables(continuous_source=cadence_enabled))
    return ContinuousClassifierClipConfig.from_policy_set(
        policy_set,
        enabled=enabled,
        min_interval_seconds=min_interval_seconds,
        global_window_seconds=0.08,
        global_clip_seconds=3.0,
        global_score_pooling=ClassifierScorePooling.MEAN,
    )


def test_config_takes_the_continuous_policy_and_needs_the_cadence() -> None:
    config = _config()
    assert config.enabled
    assert config.placement_window_seconds == 0.25
    assert config.clip_seconds == 2.0
    assert config.score_pooling is ClassifierScorePooling.PER_SEGMENT
    assert config.score_pooling_request.include_segment_rows
    assert not _config(cadence_enabled=False).enabled
    assert not _config(enabled=False).enabled


def test_rate_limiter_clips_one_cadence_solve_per_interval_per_gate() -> None:
    limiter = ContinuousClassifierClipRateLimiter(_config())
    cadence_ns = NANOSECONDS_PER_SECOND // 2
    admitted = [limiter.admit("site", SOLVE_CENTER_NS + index * cadence_ns) is not None for index in range(9)]
    assert admitted == [True, False, False, False, True, False, False, False, True]
    assert limiter.admit("other-gate", SOLVE_CENTER_NS) is not None
    limiter.forget_gate("site")
    assert limiter.admit("site", SOLVE_CENTER_NS) is not None
    assert ContinuousClassifierClipRateLimiter(_config(enabled=False)).admit("site", SOLVE_CENTER_NS) is None


def _candidate(*, cadence: bool) -> EventCandidate:
    opening = None
    if cadence:
        policy = resolve_detector_family_policies({}, DetectorFamilyEnables(continuous_source=True)).policy(
            DetectorFamily.CONTINUOUS_SOURCE
        )
        opening = DetectorFamilyTriggerOpening(
            candidate=DetectorFamilyCandidate(DetectorFamily.CONTINUOUS_SOURCE, event_time_ns=SOLVE_CENTER_NS),
            trigger=None,
            policy=policy,
        )
    return EventCandidate(
        id="evt",
        source_node_id="tetra-a",
        event_time_ns=SOLVE_CENTER_NS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        source_type="audio",
        time_quality=TimeQuality.GPS_LOCKED,
        source_observation_ids=[],
        detector_family_opening=opening,
    )


def _product(*, cadence: bool = True, localized: bool = True) -> LocalizedCandidate:
    cadence_windows = {"mic-0": np.zeros(4000, dtype=np.float32), "mic-1": np.zeros(4000, dtype=np.float32)}
    return LocalizedCandidate(
        candidate=_candidate(cadence=cadence),
        # Only its presence matters here: a fix the label can attach to.
        localization_branch=object() if localized else None,
        selected_sensor_ids=["mic-0", "mic-1"],
        selected_windows=dict(cadence_windows),
        selected_positions={},
        classification_selected_windows=dict(cadence_windows),
        omni_reference_sensor="mic-0",
        omni_reference_signal=np.zeros(1, dtype=np.float32),
        omni_position_m=(0.0, 0.0, 0.0),
        omni_classification_reference_signal=np.zeros(1, dtype=np.float32),
        localization_audio_quality={},
        classification_audio_quality={},
        classification_audio_quality_source="test",
        environment={},
        extra_classification_features={"excluded_sensor_count": 0},
    )


def test_admit_needs_a_localized_cadence_product() -> None:
    clips = PythonIngestContinuousClassifierClips(_config())
    assert clips.admit(_product(cadence=False)) is None
    assert clips.admit(_product(localized=False)) is None
    span = clips.admit(_product())
    assert span is not None
    # Python ingest centres the cadence solve half the policy window before the frame end.
    assert span.end_ns == SOLVE_CENTER_NS + NANOSECONDS_PER_SECOND // 8
    assert span.seconds == pytest.approx(2.0)


class _RecordingBuffer:
    def __init__(self) -> None:
        self.reads: list[dict] = []

    async def get_synchronized_window_ending_at(self, *, sensor_ids, end_time_ns, window_seconds, sample_rate_hz):
        self.reads.append({"end_time_ns": end_time_ns, "window_seconds": window_seconds})
        samples = int(round(window_seconds * sample_rate_hz))
        return {sensor_id: np.ones(samples, dtype=np.float32) for sensor_id in sensor_ids}


def test_clip_product_classifies_the_clip_with_the_continuous_pooling() -> None:
    clips = PythonIngestContinuousClassifierClips(_config())
    product = _product()
    span = clips.admit(product)
    buffer = _RecordingBuffer()
    coverage_waits: list[dict] = []

    async def await_window_coverage(**kwargs):
        coverage_waits.append(kwargs)
        return True, []

    clipped = asyncio.run(
        clips.clip_product(
            product, span, buffer=buffer, await_window_coverage=await_window_coverage, coverage_wait_seconds=0.4
        )
    )
    assert buffer.reads == [{"end_time_ns": span.end_ns, "window_seconds": pytest.approx(2.0)}]
    assert coverage_waits[0]["center_time_ns"] == span.center_time_ns
    assert all(window.size == 2 * SAMPLE_RATE_HZ for window in clipped.classification_selected_windows.values())
    # Same solve: the label attaches to the fix the cadence solve made.
    assert clipped.candidate is product.candidate
    assert clipped.localization_branch is product.localization_branch
    assert clipped.extra_classification_features == {
        "excluded_sensor_count": 0,
        CLASSIFIER_CLIP_KIND_FEATURE_KEY: "continuous",
        CLASSIFIER_CLIP_START_FEATURE_KEY: span.start_ns,
        CLASSIFIER_CLIP_END_FEATURE_KEY: span.end_ns,
    }
    assert clipped.classification_score_pooling_request.pooling is ClassifierScorePooling.PER_SEGMENT
    assert python_direct_classifier_clip_kind(clipped) is ClassifierClipKind.CONTINUOUS
    assert python_direct_classifier_clip_kind(_product(cadence=False)) is ClassifierClipKind.SURVEY


def test_sidecar_environment_forwards_the_clip_keys_with_defaults_for_a_partial_settings() -> None:
    environment = sidecar_continuous_classifier_clip_environment(object())
    assert environment == {
        "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_ENABLED": "false",
        "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS": "2.0",
    }
    assert CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS["drone_head_min_winning_frame_count"] == 2


def test_sidecar_clap_defaults_equal_the_python_defaults() -> None:
    rust_source = (
        Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src" / "detector_family_config.rs"
    ).read_text(encoding="utf-8")
    assert 'env = "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_ENABLED",\n        default_value_t = false' in rust_source
    assert (
        'env = "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS",\n'
        f"        default_value_t = {CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS['classifier_continuous_clip_min_interval_seconds']}"
    ) in rust_source


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"classifier_continuous_clip_min_interval_seconds": -1.0}, "min_interval_seconds"),
        ({"classifier_continuous_clip_min_interval_seconds": float("nan")}, "min_interval_seconds"),
        ({"drone_head_min_winning_frame_count": 0}, "min_winning_frame_count"),
        ({"drone_head_min_winning_frame_count": True}, "min_winning_frame_count"),
    ],
)
def test_setting_errors(overrides: dict, fragment: str) -> None:
    from types import SimpleNamespace

    settings = SimpleNamespace(**{**CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS, **overrides})
    errors = continuous_classifier_clip_setting_errors(settings)
    assert len(errors) == 1 and fragment in errors[0]
    assert continuous_classifier_clip_setting_errors(SimpleNamespace(**CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS)) == []


def test_from_settings_reads_the_settings_keys_once_registered() -> None:
    """Integrator wiring: Settings declares the 3E keys (see the 3E report)."""
    settings = Settings()
    if not hasattr(settings, "classifier_continuous_clip_enabled"):
        pytest.skip("plan 3E Settings keys not registered yet (integrator)")
    config = ContinuousClassifierClipConfig.from_settings(settings)
    assert config.enabled is False
