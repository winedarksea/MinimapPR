"""``SameSoundTriggerGate`` on its own: which loud frame a trigger opens for, and
when a held one is given up (the sidecar twin: ``dsp_same_sound_gate_tests.rs``)."""

from __future__ import annotations

import numpy as np

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind
from minimappr.core.ingest_same_sound_gate import SameSoundTriggerGate, SameSoundVerdict
from minimappr.core.ingest_trigger_funnel_counters import TriggerRejectionReason

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320
FRAME_NS = 20_000_000
CHIP_SAMPLES = 192
LOUD_FRAME = 5
SMALL_TETRA_OFFSETS_M = 0.03 * np.vstack([np.eye(3), [[-1.0, 0.0, 0.0]]])
WIDE_TETRA_OFFSETS_M = 100.0 * SMALL_TETRA_OFFSETS_M


def _never_same_event(_trigger: object) -> bool:
    return False


def _frames(delay_samples: list[int]) -> list[np.ndarray]:
    """Quiet noise and a 12 ms chip that the first microphone hears at the very
    end of ``LOUD_FRAME``."""
    audio = 1.0e-3 * np.random.default_rng(8).standard_normal((4, 10 * FRAME_SAMPLES))
    chip = 1.0e-2 * np.sin(2.0 * np.pi * 2600.0 * np.arange(CHIP_SAMPLES) / SAMPLE_RATE_HZ)
    first_arrival = (LOUD_FRAME + 1) * FRAME_SAMPLES - CHIP_SAMPLES - 4
    for channel, delay in enumerate(delay_samples):
        audio[channel, first_arrival + delay : first_arrival + delay + CHIP_SAMPLES] += chip
    return [audio[:, start : start + FRAME_SAMPLES] for start in range(0, audio.shape[1], FRAME_SAMPLES)]


async def _judge(
    gate: SameSoundTriggerGate, frames: list[np.ndarray], frame_index: int, *, loud: bool, offsets_m, is_same_event, clock_step_ns: int = 0
) -> SameSoundVerdict:
    """The trigger of each loud frame is its index."""
    return await gate.judge_frame(
        node_id="node",
        channels=frames[frame_index],
        sample_rate_hz=SAMPLE_RATE_HZ,
        sensor_offsets_m=offsets_m,
        level_kind=SolveAttemptKind.EVENT_TRIGGER_NOISE_FLOOR_RELATIVE if loud else None,
        trigger=frame_index,
        frame_end_ns=(frame_index + 1) * FRAME_NS + clock_step_ns,
        is_same_event=is_same_event,
    )


async def _wide_array_holding_a_loud_frame() -> tuple[SameSoundTriggerGate, list[np.ndarray]]:
    gate, frames = SameSoundTriggerGate(), _frames([0, 230, 250, 270])
    for frame_index in range(LOUD_FRAME + 1):
        verdict = await _judge(
            gate,
            frames,
            frame_index,
            loud=frame_index == LOUD_FRAME,
            offsets_m=WIDE_TETRA_OFFSETS_M,
            is_same_event=_never_same_event,
        )
    assert verdict == SameSoundVerdict(None, TriggerRejectionReason.DIFFERENT_SOUNDS), "the last microphones have not heard it yet"
    return gate, frames


async def test_a_wide_array_opens_the_loud_frames_own_trigger_once_the_chip_has_crossed_it() -> None:
    for next_frame_is_loud in (False, True):
        gate, frames = await _wide_array_holding_a_loud_frame()
        verdict = await _judge(
            gate,
            frames,
            LOUD_FRAME + 1,
            loud=next_frame_is_loud,
            offsets_m=WIDE_TETRA_OFFSETS_M,
            is_same_event=_never_same_event,
        )
        assert verdict.opened is not None and verdict.opened.trigger == LOUD_FRAME
        used_up = await _judge(
            gate, frames, LOUD_FRAME + 2, loud=False, offsets_m=WIDE_TETRA_OFFSETS_M, is_same_event=_never_same_event
        )
        assert used_up.opened is None


async def test_a_held_frame_is_dropped_when_its_event_was_already_solved_or_its_node_restarted() -> None:
    gate, frames = await _wide_array_holding_a_loud_frame()
    solved = await _judge(
        gate,
        frames,
        LOUD_FRAME + 1,
        loud=False,
        offsets_m=WIDE_TETRA_OFFSETS_M,
        is_same_event=lambda trigger: trigger == LOUD_FRAME,
    )
    assert solved.opened is None
    gate, frames = await _wide_array_holding_a_loud_frame()
    gate.forget_node("node")
    restarted = await _judge(
        gate, frames, LOUD_FRAME + 1, loud=False, offsets_m=WIDE_TETRA_OFFSETS_M, is_same_event=_never_same_event
    )
    assert restarted.opened is None


async def test_a_held_frame_is_dropped_at_a_packet_gap_or_a_clock_step() -> None:
    for step_ns, opens in [(0, True), (1_000_000, True), (FRAME_NS, False), (-5_000_000, False)]:
        gate, frames = await _wide_array_holding_a_loud_frame()
        verdict = await _judge(
            gate,
            frames,
            LOUD_FRAME + 1,
            loud=False,
            offsets_m=WIDE_TETRA_OFFSETS_M,
            is_same_event=_never_same_event,
            clock_step_ns=step_ns,
        )
        assert (verdict.opened is not None) is opens, step_ns


async def test_an_event_another_node_opened_during_the_comparison_is_not_opened_again() -> None:
    frames = _frames([0, 0, 0, 0])
    for opened_meanwhile in (False, True):
        compared: list[str] = []
        gate = SameSoundTriggerGate(on_decision=lambda node_id, _decision: compared.append(node_id))
        for frame_index in range(LOUD_FRAME + 1):
            verdict = await _judge(
                gate,
                frames,
                frame_index,
                loud=frame_index == LOUD_FRAME,
                offsets_m=SMALL_TETRA_OFFSETS_M,
                is_same_event=lambda _trigger: opened_meanwhile and bool(compared),
            )
        assert compared == ["node"]
        assert (verdict.opened is None) is opened_meanwhile
