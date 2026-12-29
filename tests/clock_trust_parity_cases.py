"""Cross-language parity cases for a node's clock-trust state machine (C3).

Python's ``BufferTimelineDiscipline`` + ``ClockTrustState``
(``core/timeline_discipline.py``, ``core/node_clock_trust.py``) and the
sidecar's ``NodeClockQualityTracker`` (``dsp_node_clock_quality.rs``) must
agree, frame by frame, on the step penalty held and reported, the residual
gate, the windowed residual and the node's timing 1-sigma. Each case is a
frame sequence; this module drives the Python side and writes the result to
``tests/fixtures/clock_trust_parity_cases.json``; the Rust test
``clock_trust_state_matches_the_python_parity_fixture`` replays the frames.

Frame kinds:

- ``packet``: a frame on packet time against the buffer's current timeline.
- ``restart``: a fresh buffer anchor at this frame (Python ``restart()``,
  Rust ``buffer_reanchored`` with the timeline anchored here).
- ``receipt``: a frame placed on receipt time (no node timestamp).

The sigma is the Python ingest's ``node_timing_uncertainty_seconds`` with the
windowed residual always passed (the sidecar always uses it); it is compared on
packet-time frames only (a receipt-time node takes the free-running floor).

Regenerate after an intended change: ``python -m tests.clock_trust_parity_cases``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from minimappr.core.pair_timing_uncertainty import (
    ClockUncertaintyPolicy,
    NodeClockEvidence,
    node_timing_uncertainty_seconds,
)
from minimappr.core.sample_timeline_mapping import SampleTimelineMapping
from minimappr.core.timeline_discipline import BufferTimelineDiscipline, TimelineDisciplinePolicy

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "clock_trust_parity_cases.json"
NANOSECONDS_PER_SECOND = 1_000_000_000
SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 512
START_NS = 1_764_000_000_000_000_000
TIME_QUALITY = "ntp_disciplined"
MS_NS = 1_000_000

# A short holdoff (16 frames of 32 ms) keeps each case brief; the rest are the
# shipped defaults except where a case overrides them.
BASE_SETTINGS: dict[str, object] = {
    "localization_timestamp_step_threshold_seconds": 0.002,
    "localization_timestamp_step_recovery_holdoff_seconds": 0.5,
    "localization_cross_node_max_timeline_residual_seconds": 0.010,
    "localization_timeline_residual_over_limit_clear_ratio": 0.8,
    "localization_timeline_residual_window_frames": 4,
    "localization_timeline_residual_percentile": 50.0,
    "localization_timestamp_step_confirm_frames": 3,
    "localization_timeline_drift_slew_fraction": 0.5,
    "localization_timeline_step_reanchor_enabled": True,
    "localization_timeline_rate_fit_enabled": False,
    "localization_clock_class_uncertainty_seconds": {
        "gps_locked": 1.0e-6,
        "gps_holdover": 1.0e-4,
        "ntp_disciplined": 2.0e-3,
        "free_running": 5.0e-2,
    },
    "localization_clock_unknown_uncertainty_seconds": 5.0e-3,
}

# Without re-anchor or slew the timeline never follows the clock, so the
# windowed residual walks freely and the gate's hysteresis shows.
FREE_RESIDUAL_SETTINGS = {
    "localization_timeline_step_reanchor_enabled": False,
    "localization_timeline_drift_slew_fraction": 0.0,
}


def _frames(kind_and_extra_ms: list[tuple[str, float]]) -> list[dict]:
    """Consecutive frames; ``extra`` is the packet clock's offset from true time."""
    return [
        {"kind": kind, "sample_index": index * FRAME_SAMPLES, "extra_ns": int(round(extra_ms * MS_NS))}
        for index, (kind, extra_ms) in enumerate(kind_and_extra_ms)
    ]


def _run(kind: str, extra_ms: float, count: int) -> list[tuple[str, float]]:
    return [(kind, extra_ms)] * count


def _ramp(from_ms: float, to_ms: float, step_ms: float) -> list[tuple[str, float]]:
    """Packet frames moving by ``step_ms`` per frame: each below the step threshold."""
    count = int(round(abs(to_ms - from_ms) / step_ms))
    direction = 1.0 if to_ms >= from_ms else -1.0
    return [("packet", from_ms + direction * step_ms * (index + 1)) for index in range(count)]


def _cases() -> list[dict]:
    persistent_step = [("restart", 0.0)] + _run("packet", 0.0, 9) + _run("packet", 21.0, 30)
    overlapping_steps = (
        [("restart", 0.0)]
        + _run("packet", 0.0, 9)
        + _run("packet", 5.0, 4)
        + _run("packet", 26.0, 6)
        + _run("packet", 23.0, 30)
    )
    residual_gate = (
        [("restart", 0.0)]
        + _run("packet", 0.0, 3)
        + _ramp(0.0, 15.0, 1.5)
        + _run("packet", 15.0, 4)
        + _ramp(15.0, 9.0, 1.5)
        + _run("packet", 9.0, 5)
        + _ramp(9.0, 6.0, 1.5)
        + _run("packet", 6.0, 5)
    )
    restart_forgets_residual = (
        [("restart", 0.0)]
        + _run("packet", 0.0, 2)
        + _ramp(0.0, 15.0, 1.5)
        + _run("packet", 15.0, 4)
        + [("restart", 15.0)]
        + _run("packet", 15.0, 4)
        + [("restart", 45.0)]
        + _run("packet", 45.0, 24)
    )
    receipt_time_gap = (
        [("restart", 0.0)]
        + _run("packet", 0.0, 9)
        + _run("packet", 21.0, 10)
        + _run("receipt", 21.0, 3)
        + [("restart", 21.0)]
        + _run("packet", 21.0, 22)
        + _run("receipt", 21.0, 3)
        + [("restart", 30.0)]
        + _run("packet", 30.0, 22)
    )
    receipt_placed_timeline = (
        [("restart", 0.0)] + _run("receipt", 0.0, 3) + _run("packet", -4.0, 6) + _run("receipt", 0.0, 3) + _run("packet", -50.0, 6)
    )
    return [
        {"name": "persistent_step_reanchors_then_recovers", "settings": {}, "frames": _frames(persistent_step)},
        {"name": "overlapping_steps_keep_the_larger_penalty", "settings": {}, "frames": _frames(overlapping_steps)},
        {"name": "residual_gate_hysteresis", "settings": FREE_RESIDUAL_SETTINGS, "frames": _frames(residual_gate)},
        {
            "name": "restart_forgets_the_residual_and_keeps_a_step_penalty",
            "settings": FREE_RESIDUAL_SETTINGS,
            "frames": _frames(restart_forgets_residual),
        },
        {"name": "receipt_time_gap_holds_but_does_not_report_the_penalty", "settings": {}, "frames": _frames(receipt_time_gap)},
        {
            "name": "first_packet_time_after_receipt_time_moves_the_timeline_onto_it",
            "settings": {},
            "frames": _frames(receipt_placed_timeline),
        },
    ]


def _packet_timestamp_ns(frame: dict) -> int:
    nominal_ns = (frame["sample_index"] * NANOSECONDS_PER_SECOND) // SAMPLE_RATE_HZ
    return START_NS + nominal_ns + frame["extra_ns"]


def _expected_frames(settings: SimpleNamespace, frames: list[dict]) -> list[dict]:
    discipline = BufferTimelineDiscipline(TimelineDisciplinePolicy.from_settings(settings), SAMPLE_RATE_HZ)
    uncertainty_policy = ClockUncertaintyPolicy.from_settings(settings)
    timeline: SampleTimelineMapping | None = None
    expected = []
    for frame in frames:
        packet_timestamp_ns = _packet_timestamp_ns(frame)
        on_packet_time = frame["kind"] != "receipt"
        if frame["kind"] == "restart":
            discipline.restart(anchor_sample_index=frame["sample_index"], anchor_time_ns=packet_timestamp_ns)
            timeline = SampleTimelineMapping(packet_timestamp_ns, frame["sample_index"], SAMPLE_RATE_HZ)
        elif frame["kind"] == "receipt":
            discipline.reset(on_packet_time=False)
        else:
            assert timeline is not None, "a case starts with a restart"
            timeline = discipline.corrected_timeline(
                timeline=timeline, start_sample_index=frame["sample_index"], packet_timestamp_ns=packet_timestamp_ns
            )
        trust = discipline.clock_trust
        held = discipline._clock_trust
        sigma = None
        if on_packet_time:
            sigma = node_timing_uncertainty_seconds(
                NodeClockEvidence(
                    time_quality=TIME_QUALITY,
                    measured_timeline_residual_seconds=trust.windowed_timeline_residual_seconds,
                    step_penalty_seconds=trust.step_penalty_seconds,
                ),
                uncertainty_policy,
            )
        expected.append(
            {
                "step_penalty_held_seconds": None if held is None else held.step_penalty_seconds,
                "step_penalty_reported_seconds": trust.step_penalty_seconds,
                "residual_over_hard_limit": trust.timeline_residual_over_hard_limit,
                "windowed_residual_seconds": trust.windowed_timeline_residual_seconds,
                "timing_uncertainty_seconds": sigma,
            }
        )
    return expected


def build_fixture() -> dict:
    cases = []
    for case in _cases():
        settings = {**BASE_SETTINGS, **case["settings"]}
        cases.append(
            {
                "name": case["name"],
                "settings": settings,
                "frames": [
                    {**frame, "packet_timestamp_ns": _packet_timestamp_ns(frame)} for frame in case["frames"]
                ],
                "expected": _expected_frames(SimpleNamespace(**settings), case["frames"]),
            }
        )
    return {
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "frame_samples": FRAME_SAMPLES,
        "time_quality": TIME_QUALITY,
        "cases": cases,
    }


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps(build_fixture(), indent=1) + "\n")
