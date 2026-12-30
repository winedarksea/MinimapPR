"""Python ingest detector-family dispatcher, per-family same-event state and
the sustained narrowband ingest family (use-case plan 2C)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyEnables, resolve_detector_family_policies
from minimappr.core.ingest_detector_families import (
    DetectorFamilyRegistrationError,
    IngestDetectorFamilyDispatcher,
    build_ingest_detector_family_dispatcher,
)
from minimappr.core.ingest_detector_family_types import (
    DetectorFamilyCandidate,
    IngestDetectorFamily,
    IngestDetectorFamilyFrame,
)
from minimappr.core.ingest_same_event_gate import same_event_gate_from_settings
from minimappr.core.sustained_narrowband_detector import SustainedNarrowbandDetectorConfiguration
from minimappr.core.sustained_narrowband_ingest_family import (
    SustainedNarrowbandIngestFamily,
    sustained_narrowband_solve_window,
)

pytestmark = pytest.mark.parity

SOLVE_WINDOW_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "sustained_narrowband_solve_window_cases.json").read_text()
)["cases"]
NS = 1_000_000_000
SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320


def _frame(node_id: str, frame_end_time_ns: int, channels: np.ndarray | None = None) -> IngestDetectorFamilyFrame:
    return IngestDetectorFamilyFrame(
        node_id=node_id,
        channels=np.zeros((4, FRAME_SAMPLES), dtype=np.float32) if channels is None else channels,
        sample_rate_hz=SAMPLE_RATE_HZ,
        frame_end_time_ns=frame_end_time_ns,
        node_position_m=(0.0, 0.0, 0.0) if node_id == "node-a" else (80.0, 0.0, 0.0),
        time_quality="gps_locked",
    )


@dataclass
class _ScriptedFamily:
    """A family that proposes a scripted candidate per frame end time."""

    detector_family: DetectorFamily
    candidates_by_frame_end: dict[int, DetectorFamilyCandidate] = field(default_factory=dict)
    seen_frames: list[IngestDetectorFamilyFrame] = field(default_factory=list)
    forgotten: list[str] = field(default_factory=list)
    committed: list[DetectorFamilyCandidate] = field(default_factory=list)

    def observe_frame(self, frame):
        self.seen_frames.append(frame)
        return self.candidates_by_frame_end.get(frame.frame_end_time_ns)

    def commit(self, candidate):
        self.committed.append(candidate)

    def forget_node(self, node_id):
        self.forgotten.append(node_id)


def _settings(**overrides) -> Settings:
    return Settings(trigger_cooldown_seconds=0.8, **overrides)


def _dispatcher(families, **settings_overrides) -> IngestDetectorFamilyDispatcher:
    settings = _settings(**settings_overrides)
    enables = DetectorFamilyEnables(impulse=True, sustained_narrowband=True, continuous_source=True)
    return IngestDetectorFamilyDispatcher(
        policy_set=resolve_detector_family_policies({}, enables),
        same_event_gate=same_event_gate_from_settings(settings),
        families=families,
    )


def test_scripted_families_satisfy_the_protocol() -> None:
    assert isinstance(_ScriptedFamily(DetectorFamily.IMPULSE), IngestDetectorFamily)
    assert isinstance(SustainedNarrowbandIngestFamily(SustainedNarrowbandDetectorConfiguration()), IngestDetectorFamily)


def test_every_family_sees_every_frame_and_precedence_follows_the_sidecar() -> None:
    impulse = _ScriptedFamily(DetectorFamily.IMPULSE, {NS: DetectorFamilyCandidate(DetectorFamily.IMPULSE, NS)})
    cadence = _ScriptedFamily(
        DetectorFamily.CONTINUOUS_SOURCE, {NS: DetectorFamilyCandidate(DetectorFamily.CONTINUOUS_SOURCE, NS)}
    )
    # Registered out of order: the dispatcher orders impulse before cadence.
    dispatcher = _dispatcher([cadence, impulse])
    opening = dispatcher.observe_frame(_frame("node-a", NS), broadband_triggered=False)
    assert opening is not None and opening.detector_family is DetectorFamily.IMPULSE
    assert opening.trigger.detector_family is DetectorFamily.IMPULSE
    assert len(impulse.seen_frames) == len(cadence.seen_frames) == 1
    # Broadband wins the frame, but the families still observe it.
    assert dispatcher.observe_frame(_frame("node-a", NS), broadband_triggered=True) is None
    assert len(impulse.seen_frames) == len(cadence.seen_frames) == 2
    dispatcher.forget_node("node-a")
    assert impulse.forgotten == cadence.forgotten == ["node-a"]


def test_later_families_see_that_an_earlier_family_won_the_frame() -> None:
    impulse = _ScriptedFamily(DetectorFamily.IMPULSE, {NS: DetectorFamilyCandidate(DetectorFamily.IMPULSE, NS)})
    cadence = _ScriptedFamily(DetectorFamily.CONTINUOUS_SOURCE)
    dispatcher = _dispatcher([impulse, cadence])
    dispatcher.observe_frame(_frame("node-a", NS), broadband_triggered=False)
    dispatcher.observe_frame(_frame("node-a", 2 * NS), broadband_triggered=False)
    dispatcher.observe_frame(_frame("node-a", 3 * NS), broadband_triggered=True)
    # The impulse opening on the first frame re-phases the cadence like a broadband trigger.
    assert [frame.earlier_solve_opened for frame in cadence.seen_frames] == [True, False, True]
    assert [frame.earlier_solve_opened for frame in impulse.seen_frames] == [False, False, True]


def test_cadence_re_phases_on_a_solve_an_earlier_family_opened() -> None:
    from minimappr.core.continuous_source_cadence import IngestContinuousSourceCadence
    from minimappr.core.ingest_detector_family_adapters import ContinuousSourceIngestFamily

    enables = DetectorFamilyEnables(impulse=True, sustained_narrowband=False, continuous_source=True)
    policy_set = resolve_detector_family_policies({}, enables)
    cadence_seconds = policy_set.policy(DetectorFamily.CONTINUOUS_SOURCE).cadence_seconds
    cadence = ContinuousSourceIngestFamily(
        IngestContinuousSourceCadence.from_policy_set(policy_set), solve_window_seconds=0.25
    )
    frame_ns = int(0.02 * NS)
    # Off the cadence grid (opened at 1 s: slots every cadence from there).
    impulse_frame_ns = 10_260_000_000
    impulse = _ScriptedFamily(
        DetectorFamily.IMPULSE, {impulse_frame_ns: DetectorFamilyCandidate(DetectorFamily.IMPULSE, impulse_frame_ns)}
    )
    dispatcher = IngestDetectorFamilyDispatcher(
        policy_set=policy_set, same_event_gate=same_event_gate_from_settings(_settings()), families=[impulse, cadence]
    )
    openings = []
    for frame_end_ns in range(NS, 14 * NS, frame_ns):
        frame = IngestDetectorFamilyFrame(
            node_id="node-a",
            channels=np.zeros((4, FRAME_SAMPLES), dtype=np.float32),
            sample_rate_hz=SAMPLE_RATE_HZ,
            frame_end_time_ns=frame_end_ns,
            node_position_m=(0.0, 0.0, 0.0),
            time_quality="gps_locked",
            broadband_level_open=True,
        )
        opening = dispatcher.observe_frame(frame, broadband_triggered=False)
        if opening is not None:
            openings.append((frame_end_ns, opening.detector_family))
    cadence_times = [ns for ns, family in openings if family is DetectorFamily.CONTINUOUS_SOURCE]
    assert (impulse_frame_ns, DetectorFamily.IMPULSE) in openings
    # The impulse solve is a fix: the grid re-phases on it (as on a broadband
    # trigger), so the next cadence fix is one cadence after it, not the old slot.
    next_cadence_ns = min(ns for ns in cadence_times if ns > impulse_frame_ns)
    assert (next_cadence_ns - impulse_frame_ns) / NS == pytest.approx(cadence_seconds, abs=0.021)


def test_continuous_source_policy_may_not_start_a_track() -> None:
    cadence = _ScriptedFamily(
        DetectorFamily.CONTINUOUS_SOURCE, {NS: DetectorFamilyCandidate(DetectorFamily.CONTINUOUS_SOURCE, NS)}
    )
    opening = _dispatcher([cadence]).observe_frame(_frame("node-a", NS), broadband_triggered=False)
    assert opening is not None and not opening.may_start_track


def test_same_event_state_is_per_family() -> None:
    settings = _settings()
    gate = same_event_gate_from_settings(settings)
    broadband = gate.trigger_for(event_time_ns=5 * NS, node_id="node-a", node_position_m=(0, 0, 0), time_quality=None)
    gate.commit(broadband)
    # A sustained call over the broadband trigger is not suppressed by it...
    sustained = gate.trigger_for(
        event_time_ns=5 * NS,
        node_id="node-a",
        node_position_m=(0, 0, 0),
        time_quality=None,
        detector_family=DetectorFamily.SUSTAINED_NARROWBAND,
        span_start_ns=4 * NS,
        span_end_ns=6 * NS,
    )
    assert not gate.is_same_event_as_last(sustained)
    gate.commit(sustained)
    # ...and does not move the broadband cooldown.
    assert gate.last_trigger_ns == 5 * NS
    # The same call closing on node-b 0.3 s later overlaps the committed span: one event.
    echo = gate.trigger_for(
        event_time_ns=5_300_000_000,
        node_id="node-b",
        node_position_m=(80, 0, 0),
        time_quality=None,
        detector_family=DetectorFamily.SUSTAINED_NARROWBAND,
        span_start_ns=4_300_000_000,
        span_end_ns=6_300_000_000,
    )
    assert gate.is_same_event_as_last(echo)
    # A new howl 3 s after the span is a new event.
    later = gate.trigger_for(
        event_time_ns=10 * NS,
        node_id="node-b",
        node_position_m=(80, 0, 0),
        time_quality=None,
        detector_family=DetectorFamily.SUSTAINED_NARROWBAND,
        span_start_ns=9 * NS,
        span_end_ns=11 * NS,
    )
    assert not gate.is_same_event_as_last(later)


def test_a_capped_call_continuation_on_the_same_node_is_a_new_solve() -> None:
    gate = same_event_gate_from_settings(_settings())
    common = dict(node_position_m=(0, 0, 0), time_quality=None, detector_family=DetectorFamily.SUSTAINED_NARROWBAND)
    gate.commit(
        gate.trigger_for(
            event_time_ns=3 * NS, node_id="node-a", span_start_ns=1 * NS, span_end_ns=5 * NS,
            span_reached_max_solve_seconds=True, **common,
        )
    )
    continuation = gate.trigger_for(
        event_time_ns=6 * NS, node_id="node-a", span_start_ns=4_950_000_000, span_end_ns=7 * NS, **common
    )
    assert not gate.is_same_event_as_last(continuation)
    copy_on_other_node = gate.trigger_for(
        event_time_ns=6 * NS, node_id="node-b", span_start_ns=5_200_000_000, span_end_ns=7 * NS,
        **{**common, "node_position_m": (80, 0, 0)},
    )
    assert gate.is_same_event_as_last(copy_on_other_node)


def test_family_cooldowns_come_from_the_policy() -> None:
    gate = same_event_gate_from_settings(_settings())
    assert gate.cooldown_seconds(DetectorFamily.BROADBAND) == 0.8
    # The impulse built-in policy shortens the cooldown so a volley's shots stay separate.
    assert gate.cooldown_seconds(DetectorFamily.IMPULSE) == pytest.approx(0.2)
    assert gate.cooldown_seconds(DetectorFamily.SUSTAINED_NARROWBAND) == 0.8


def test_builder_registers_sustained_and_requires_the_other_implementations() -> None:
    gate = same_event_gate_from_settings(_settings())
    assert not build_ingest_detector_family_dispatcher(_settings(), gate).has_families
    sustained_only = build_ingest_detector_family_dispatcher(
        _settings(localization_sustained_narrowband_family_enabled=True), gate
    )
    family = sustained_only.family(DetectorFamily.SUSTAINED_NARROWBAND)
    assert isinstance(family, SustainedNarrowbandIngestFamily)
    with pytest.raises(DetectorFamilyRegistrationError):
        build_ingest_detector_family_dispatcher(_settings(localization_impulse_family_enabled=True), gate)
    impulse = _ScriptedFamily(DetectorFamily.IMPULSE)
    with_impulse = build_ingest_detector_family_dispatcher(
        _settings(localization_impulse_family_enabled=True), gate, impulse_family=impulse
    )
    assert with_impulse.family(DetectorFamily.IMPULSE) is impulse
    with pytest.raises(DetectorFamilyRegistrationError):
        _dispatcher([impulse, impulse])


def _tone_frames(seconds: float, tone: tuple[float, float], gap: tuple[float, float] | None = None):
    rng = np.random.default_rng(4)
    frame_count = int(seconds * SAMPLE_RATE_HZ) // FRAME_SAMPLES
    for frame_number in range(1, frame_count + 1):
        end_sample = frame_number * FRAME_SAMPLES
        times = np.arange(end_sample - FRAME_SAMPLES, end_sample) / SAMPLE_RATE_HZ
        if gap is not None and gap[0] < times[-1] <= gap[1]:
            continue
        active = (times >= tone[0]) & (times < tone[1])
        channels = 1e-3 * rng.standard_normal((4, FRAME_SAMPLES)) + np.where(
            active, 4e-3 * np.sin(2 * np.pi * 850.0 * times), 0.0
        )
        yield end_sample * NS // SAMPLE_RATE_HZ, channels.astype(np.float32)


@pytest.mark.parametrize("gap", [None, (1.5, 3.5)])
def test_sustained_family_opens_one_solve_spanning_the_call(gap) -> None:
    settings = _settings(localization_sustained_narrowband_family_enabled=True)
    dispatcher = build_ingest_detector_family_dispatcher(settings, same_event_gate_from_settings(settings))
    openings = []
    for frame_end_ns, channels in _tone_frames(9.0, (4.0, 6.5), gap):
        opening = dispatcher.observe_frame(_frame("node-a", frame_end_ns, channels), broadband_triggered=False)
        if opening is not None:
            openings.append(opening)
    assert len(openings) == 1
    candidate = openings[0].candidate
    assert 3.8 <= candidate.span_start_ns / NS <= 4.1
    assert 6.4 <= candidate.span_end_ns / NS <= 6.7
    window = openings[0].solve_window(event_span_seconds=0.68, node_local_window_seconds=0.08, max_buffer_seconds=30.0)
    expected_seconds = (candidate.span_end_ns - candidate.span_start_ns) / NS + 0.6
    assert window.window_seconds == pytest.approx(expected_seconds, abs=1e-6)


@pytest.mark.parametrize("case", SOLVE_WINDOW_CASES, ids=[case["name"] for case in SOLVE_WINDOW_CASES])
def test_solve_windows_match_the_shared_fixture(case: dict) -> None:
    policy = resolve_detector_family_policies(
        {"sustained_narrowband": case["policy_overrides"]}, DetectorFamilyEnables(sustained_narrowband=True)
    ).policy(DetectorFamily.SUSTAINED_NARROWBAND)
    window = sustained_narrowband_solve_window(
        span_start_ns=case["span_start_ns"],
        span_end_ns=case["span_end_ns"],
        policy=policy,
        event_span_seconds=case["event_span_seconds"],
        node_local_window_seconds=case["node_local_window_seconds"],
        max_buffer_seconds=case["max_buffer_seconds"],
    )
    assert window.center_time_ns == case["expect"]["center_time_ns"]
    assert window.window_seconds == pytest.approx(case["expect"]["window_seconds"], abs=1e-9)
