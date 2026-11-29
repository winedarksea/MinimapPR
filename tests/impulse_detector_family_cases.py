"""Shared Rust<->Python fixture for the impulse detector family (use-case plan 2A):
``tests/fixtures/impulse_detector_family_cases.json``.

The Python reference (``core/ingest_relative_trigger.py``,
``core/short_block_excess_decision.py``, ``core/impulse_detector_family.py``)
produces the expected outputs; ``tests/test_impulse_detector_family.py`` checks
the reference still matches, and the Rust twins read the same file:
``minimappr-core/src/stage1/short_block_excess_decision_tests.rs`` (decision
sequence with warm-up seeding, onset offsets) and
``minimappr-ingest-sidecar/src/dsp_impulse_detector_family_tests.rs`` (family
openings: cooldown, onset-centred solve centre, event clip bounds).

Regenerate: ``python -m tests.impulse_detector_family_cases``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.config import RelativeTriggerConfig
from minimappr.core.detector_family_config import SolveSpanPolicy
from minimappr.core.impulse_detector_family import (
    ImpulseDetectorFamily,
    ImpulseFamilyParameters,
    seconds_to_nanoseconds,
)
from minimappr.core.ingest_relative_trigger import NoiseFloorRelativeTrigger, RelativeTriggerObservation
from minimappr.core.short_block_excess_decision import ShortBlockExcessDecision, short_block_onset_offset_seconds

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "impulse_detector_family_cases.json"
NODES = ("node-a", "node-b")
FRAME_SECONDS = 0.02
# The sidecar's RelativeTriggerConfig::default() (Python Settings defaults match it).
TRIGGER_CONFIG = {
    "snr_db": 8.0,
    "rise_seconds": 20.0,
    "fall_seconds": 0.5,
    "warmup_seconds": 1.0,
    "minimum_rms": 1e-5,
    "fluctuation_multiplier": 1.5,
}


def significant(value: float) -> float:
    """Inputs rounded to 6 significant digits (keeps the fixture small; both languages read the same value)."""
    return float(f"{value:.6g}")


def relative_trigger_config() -> RelativeTriggerConfig:
    return RelativeTriggerConfig(enabled=True, **TRIGGER_CONFIG)


def decision_sequence_case(seed: int) -> dict:
    """Two nodes from their first frame: rain clicks during warm-up (the
    seeding fix's target), steady noise, chips the frame mean dilutes, loud
    frames, and ignored frames (non-finite)."""
    rng = np.random.default_rng(seed)
    floors = {node: float(10 ** rng.uniform(-4.5, -3.5)) for node in NODES}
    frames = []
    for index in range(600):
        node = NODES[index % 2]
        frame_rms = floors[node] * float(np.exp(rng.normal(scale=0.1)))
        block_rms = frame_rms * float(10 ** rng.uniform(0.02, 0.08))
        if index < 300:
            block_rms *= float(np.exp(abs(rng.normal(scale=0.8))))  # rain clicks from start-up
        if index > 300 and rng.uniform() < 0.04:
            block_rms = floors[node] * float(10 ** rng.uniform(0.3, 1.2))  # a chip
            frame_rms *= float(10 ** rng.uniform(0.0, 0.15))
        if index > 300 and rng.uniform() < 0.01:
            frame_rms = floors[node] * float(10 ** rng.uniform(0.6, 1.2))  # a loud frame
            block_rms = frame_rms * 1.2
        if rng.uniform() < 0.005:
            block_rms = None
        frames.append([node, significant(frame_rms), None if block_rms is None else significant(block_rms), FRAME_SECONDS])
    trigger = NoiseFloorRelativeTrigger(relative_trigger_config())
    steps = []
    for node, frame_rms, block_rms, seconds in frames:
        observation = trigger.observe_with_decision(
            node, frame_rms, seconds, float("nan") if block_rms is None else block_rms
        )
        if observation is None:
            steps.append(None)
            continue
        block = observation.short_block
        # [frame_triggered, short_block_fired | null, required_excess_db | null, floor_rms]
        steps.append(
            [
                observation.frame_triggered,
                None if block is None else block.fired,
                None if block is None else block.required_excess_db,
                trigger.floor_rms(node),
            ]
        )
    return {"kind": "decision_sequence", "config": TRIGGER_CONFIG, "frames": frames, "expected_steps": steps}


def onset_offset_case(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    sample_rate_hz = 16_000.0
    frame_samples = 210  # not a multiple of the block: exercises the tail block
    block_samples = 80
    channels = rng.normal(scale=1e-4, size=(2, frame_samples)).astype(np.float32)
    onset_sample = int(rng.integers(0, frame_samples - 40))
    channels[int(rng.integers(0, 2)), onset_sample : onset_sample + 40] += rng.normal(scale=2e-3, size=40).astype(
        np.float32
    )
    level_rms = 6e-4
    return {
        "kind": "onset_offset",
        "sample_rate_hz": sample_rate_hz,
        "block_samples": block_samples,
        "level_rms": level_rms,
        "channels": channels.astype(float).tolist(),  # exact float32 values
        "expected_onset_offset_seconds": short_block_onset_offset_seconds(
            channels, sample_rate_hz, block_samples, level_rms
        ),
    }


def family_sequence_case(solve_span_policy: SolveSpanPolicy) -> dict:
    """Openings from per-frame evidence: block fired/frame fired/onset, the
    family cooldown on trigger-frame ends, the solve centre and clip bounds."""
    parameters = ImpulseFamilyParameters(
        solve_span_policy=solve_span_policy,
        solve_window_seconds=0.04,
        cooldown_seconds=0.2,
        classifier_clip_seconds=1.0,
        classifier_clip_pre_onset_seconds=0.1,
        classifier_score_pooling=ClassifierScorePooling.MAX_OVER_FRAMES,
        short_block_seconds=0.005,
    )
    family = ImpulseDetectorFamily(parameters)
    rng = np.random.default_rng(42)
    frame_ns = seconds_to_nanoseconds(FRAME_SECONDS)
    start_ns = 1_700_000_000_123_456_789
    steps = []
    for index in range(120):
        node = NODES[0] if index % 5 else NODES[1]
        block_fired = bool(rng.uniform() < 0.3)
        frame_triggered = bool(rng.uniform() < 0.15)
        onset = round(float(rng.integers(0, 4)) * 0.005, 6) if block_fired else None
        frame_start_ns = start_ns + index * frame_ns
        observation = RelativeTriggerObservation(frame_triggered=frame_triggered, short_block=evidence_decision(block_fired))
        opening = family.evaluate_evidence(node, observation, onset, frame_start_ns, FRAME_SECONDS)
        expected = None
        if opening is not None:
            family.commit(opening)
            expected = {
                "onset_time_ns": opening.onset_time_ns,
                "solve_center_time_ns": opening.solve_center_time_ns,
                "classifier_clip_start_ns": opening.classifier_clip_start_ns,
                "classifier_clip_end_ns": opening.classifier_clip_end_ns,
            }
        steps.append(
            {
                "node_id": node,
                "frame_triggered": frame_triggered,
                "short_block_fired": block_fired,
                "onset_offset_seconds": onset,
                "frame_start_ns": frame_start_ns,
                "frame_seconds": FRAME_SECONDS,
                "expected_opening": expected,
            }
        )
    return {
        "kind": "family_sequence",
        "parameters": {
            "solve_span_policy": parameters.solve_span_policy.value,
            "solve_window_seconds": parameters.solve_window_seconds,
            "cooldown_seconds": parameters.cooldown_seconds,
            "classifier_clip_seconds": parameters.classifier_clip_seconds,
            "classifier_clip_pre_onset_seconds": parameters.classifier_clip_pre_onset_seconds,
        },
        "steps": steps,
    }


def all_cases() -> list[dict]:
    cases = [decision_sequence_case(2_000 + seed) for seed in range(2)]
    cases += [onset_offset_case(3_000 + seed) for seed in range(4)]
    cases += [family_sequence_case(policy) for policy in (SolveSpanPolicy.ONSET_CENTRED, SolveSpanPolicy.FIXED_WINDOW)]
    return cases


def fixture_document() -> dict:
    return {"version": 1, "cases": all_cases()}


def evidence_decision(fired: bool) -> ShortBlockExcessDecision:
    """A decision with only ``fired`` meaningful (family-sequence replays)."""
    return ShortBlockExcessDecision(
        fired=fired, block_level_db=0.0, floor_db=0.0, required_excess_db=0.0, warmed_up=True
    )


def main() -> None:
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(fixture_document()) + "\n")
    print(f"wrote {FIXTURE_PATH}")


if __name__ == "__main__":
    main()
