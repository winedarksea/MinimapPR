"""Offline false-trigger replay of the Python ingest trigger decision over long
noise-only backgrounds (moved from ``tests/faint_admission_offline_replays.py``,
which still re-exports every name).

It gives false triggers per hour at a resolution minutes-long full-app runs
cannot reach, plus the per-frame compute cost. It is the measurement behind
``docs/faint_call_admission_results.md``'s "77/h in rain" and "6 startup false
triggers in the first 30 s"; the Rust relative trigger makes the same
decisions for the same levels (``relative_trigger_short_block`` parity
goldens), so it stands in for the sidecar's relative trigger too. It does not
model the sidecar's absolute gate on 80 ms windows.

With ``impulse_family`` (use-case plan 2A) the replay also models the impulse
detector family: a frame whose short block fires while its frame decision does
not opens an impulse trigger under the family's own cooldown; the broadband
trigger wins a frame where both open (the sidecar's precedence). Startup and
steady counts include both sources; ``startup_impulse_false_triggers`` /
``steady_impulse_false_triggers`` break out the family's share.

With ``same_sound_check`` the live ``SameSoundTriggerGate`` judges every
broadband trigger, as ingest does.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import numpy as np

from minimappr.config import Settings
from minimappr.core.impulse_detector_family import ImpulseFamilyParameters, impulse_family_opens
from minimappr.core.ingest_relative_trigger import (
    NoiseFloorRelativeTrigger,
    RelativeTriggerConfig,
    broadband_relatively_loud,
    peak_short_block_rms,
)
from minimappr.core.ingest_same_sound_gate import SameSoundTriggerGate
from minimappr.core.ingest_trigger_funnel_counters import broadband_opened_kind
from minimappr.sim.synthetic_noise_backgrounds import DEFAULT_SAMPLE_RATE_HZ, Background, render_background
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from minimappr.utils.audio import trigger_rms

PCM16_FULL_SCALE = 32768.0
SECONDS_PER_HOUR = 3600.0
# The firmware's 20 ms frame at 48 kHz: the unit the ingest trigger decides on.
INGEST_FRAME_SAMPLES = 960
NOISE_REPLAY_CHUNK_SECONDS = 30.0
# Steady-state false triggers exclude the floor's first convergence.
NOISE_REPLAY_STARTUP_SECONDS = 30.0
NOISE_REPLAY_CHANNEL_COUNT = 4
# Offsets the noise stream from the background's own capture seed, as the sweep always did.
NOISE_REPLAY_SEED_OFFSET = 1000


def pcm16_received(capture: np.ndarray) -> np.ndarray:
    """What the server decodes from the firmware's PCM16 upload."""
    return (np.clip(np.round(capture.astype(np.float64) * PCM16_FULL_SCALE), -32768, 32767) / PCM16_FULL_SCALE).astype(
        np.float32
    )


@dataclass(frozen=True)
class TriggerNoiseReplayResult:
    candidate: str
    background: str
    replay_seconds: float
    startup_false_triggers: int
    steady_false_triggers: int
    microseconds_per_frame: float
    startup_impulse_false_triggers: int = 0
    steady_impulse_false_triggers: int = 0

    @property
    def steady_false_triggers_per_hour(self) -> float:
        return self.steady_false_triggers * SECONDS_PER_HOUR / (self.replay_seconds - NOISE_REPLAY_STARTUP_SECONDS)

    @property
    def steady_broadband_false_triggers_per_hour(self) -> float:
        """The broadband trigger's own steady rate (absolute OR relative), impulse openings excluded."""
        broadband = self.steady_false_triggers - self.steady_impulse_false_triggers
        return broadband * SECONDS_PER_HOUR / (self.replay_seconds - NOISE_REPLAY_STARTUP_SECONDS)


def replay_python_trigger_on_noise(
    candidate: str,
    background: Background,
    settings: Settings,
    *,
    relative_enabled: bool,
    short_block_enabled: bool,
    replay_seconds: float,
    channel_count: int = NOISE_REPLAY_CHANNEL_COUNT,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    frame_samples: int = INGEST_FRAME_SAMPLES,
    relative_trigger_config: RelativeTriggerConfig | None = None,
    short_block_seconds: float | None = None,
    impulse_family: ImpulseFamilyParameters | None = None,
    same_sound_check: bool = False,
    sensor_offsets_m: np.ndarray = SIRITH_MIC_POSITIONS_M,
) -> TriggerNoiseReplayResult:
    """The ``IngestProcessor`` decision per frame: absolute gate OR the
    relative trigger, then a plain cooldown (one node, so the geometry-aware
    same-event window is the cooldown). ``relative_trigger_config`` /
    ``short_block_seconds`` default to the Python ingest Settings; the sidecar
    model passes its own ``localization_trigger_*`` values."""
    if replay_seconds <= NOISE_REPLAY_STARTUP_SECONDS:
        raise ValueError(f"replay_seconds must exceed the {NOISE_REPLAY_STARTUP_SECONDS} s startup window")
    rng = np.random.default_rng(background.seed + NOISE_REPLAY_SEED_OFFSET)
    if relative_trigger_config is None:
        relative_trigger_config = settings.relative_trigger_config()
    if short_block_seconds is None:
        short_block_seconds = settings.trigger_short_block_seconds
    # The floors are tracked for the impulse family even with the relative trigger off (as the sidecar does).
    trigger = (
        NoiseFloorRelativeTrigger(relative_trigger_config) if relative_enabled or impulse_family is not None else None
    )
    block_seconds = impulse_family.short_block_seconds if impulse_family is not None else short_block_seconds
    measure_blocks = short_block_enabled or impulse_family is not None
    frame_seconds = frame_samples / sample_rate_hz
    chunk_samples = int(NOISE_REPLAY_CHUNK_SECONDS * sample_rate_hz)
    frames_per_chunk = chunk_samples // frame_samples
    last_trigger_seconds = -np.inf
    last_impulse_frame_end_seconds = -np.inf
    startup = steady = startup_impulse = steady_impulse = 0
    frame_index = 0
    decision_seconds = 0.0
    same_sound_gate = SameSoundTriggerGate() if same_sound_check else None
    if same_sound_gate is not None and len(sensor_offsets_m) != channel_count:
        raise ValueError(f"{len(sensor_offsets_m)} sensor offsets for {channel_count} channels")
    event_loop = asyncio.new_event_loop()
    for _ in range(int(np.ceil(replay_seconds / NOISE_REPLAY_CHUNK_SECONDS))):
        chunk = pcm16_received(render_background(background, channel_count, chunk_samples, rng, sample_rate_hz=sample_rate_hz))
        for local_frame in range(frames_per_chunk):
            frame = chunk[:, local_frame * frame_samples : (local_frame + 1) * frame_samples]
            decision_started = time.perf_counter()
            frame_energy = trigger_rms(frame)
            relative_level = frame_energy if trigger is None else trigger.frame_level_rms(frame, frame_energy)
            block_rms = peak_short_block_rms(frame, sample_rate_hz, block_seconds) if measure_blocks else None
            observation = (
                None if trigger is None else trigger.observe_with_decision("noise", relative_level, frame_seconds, block_rms)
            )
            relatively_loud = broadband_relatively_loud(
                observation, relative_enabled=relative_enabled, short_block_or_enabled=short_block_enabled
            )
            decision_seconds += time.perf_counter() - decision_started
            frame_start_seconds = frame_index * frame_seconds
            frame_end_seconds = frame_start_seconds + frame_seconds
            in_startup = frame_start_seconds < NOISE_REPLAY_STARTUP_SECONDS
            trigger_seconds = frame_start_seconds
            in_cooldown = trigger_seconds - last_trigger_seconds < settings.trigger_cooldown_seconds
            broadband_opens = frame_energy >= settings.trigger_rms or relatively_loud
            if same_sound_gate is not None:
                verdict = event_loop.run_until_complete(
                    same_sound_gate.judge_frame(
                        node_id="noise",
                        channels=frame,
                        sample_rate_hz=sample_rate_hz,
                        sensor_offsets_m=sensor_offsets_m,
                        level_kind=(
                            broadband_opened_kind(frame_energy=frame_energy, trigger_rms=settings.trigger_rms)
                            if broadband_opens
                            else None
                        ),
                        trigger=frame_start_seconds,
                        frame_end_ns=round(frame_end_seconds * 1e9),
                        is_same_event=lambda seconds: seconds - last_trigger_seconds < settings.trigger_cooldown_seconds,
                    )
                )
                broadband_opens = verdict.opened is not None
                if verdict.opened is not None:
                    trigger_seconds, in_cooldown = verdict.opened.trigger, False
            if broadband_opens and not in_cooldown:
                last_trigger_seconds = trigger_seconds
                if in_startup:
                    startup += 1
                else:
                    steady += 1
            elif (
                impulse_family is not None
                and impulse_family_opens(observation)
                and frame_end_seconds - last_impulse_frame_end_seconds >= impulse_family.cooldown_seconds
            ):
                last_impulse_frame_end_seconds = frame_end_seconds
                if in_startup:
                    startup += 1
                    startup_impulse += 1
                else:
                    steady += 1
                    steady_impulse += 1
            frame_index += 1
    event_loop.run_until_complete(event_loop.shutdown_default_executor())
    event_loop.close()
    return TriggerNoiseReplayResult(
        candidate=candidate,
        background=background.name,
        replay_seconds=frame_index * frame_seconds,
        startup_false_triggers=startup,
        steady_false_triggers=steady,
        microseconds_per_frame=decision_seconds * 1e6 / max(frame_index, 1),
        startup_impulse_false_triggers=startup_impulse,
        steady_impulse_false_triggers=steady_impulse,
    )
