"""A short call takes up to ~20 ms to cross an array with metres between its
microphones. The solve window must hold it on every one of them, whatever the
frame length and wherever in a frame it begins (the sidecar twin:
``dsp_worker_wide_array_trigger_tests.rs``)."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.fusion_node import FusionNode
from minimappr.models import IngestFrameRequest, NodeSpec, NodeType
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from minimappr.utils.audio import encode_pcm16le_b64
from tests.test_wave2_integration_wiring import SAMPLE_RATE_HZ, START_TIME_NS, _drain_queued_candidates, _fusion

AMBIENCE_RMS = 1.0e-3
CHIP_SAMPLES = 192  # 12 ms
CHIP_PEAK = 40.0 * AMBIENCE_RMS
# Past the relative trigger's 1 s warm-up.
AMBIENCE_SAMPLES = 2 * SAMPLE_RATE_HZ
COOLDOWN_SAMPLES = int(0.8 * SAMPLE_RATE_HZ)
SIRITH_TETRA_EDGE_M = 0.05
LOCALIZATION_WINDOW_SAMPLES = 1280  # 80 ms


@dataclass(frozen=True)
class WideArrayCase:
    edge_m: float
    frame_samples: int
    place: str
    # Along an edge the arrivals are spread over the longest possible time;
    # over an apex the other three come together, late.
    direction: str
    first_microphone_gain: float = 1.0

    @property
    def offsets_m(self) -> np.ndarray:
        return np.asarray(SIRITH_MIC_POSITIONS_M, dtype=np.float64) * self.edge_m / SIRITH_TETRA_EDGE_M

    @property
    def delay_samples(self) -> np.ndarray:
        """Samples after the first arrival; microphone 0 is first."""
        offsets = self.offsets_m - self.offsets_m[0]
        travel = offsets[1] if self.direction == "edge" else offsets[1:].mean(axis=0)
        return np.round(offsets @ travel / np.linalg.norm(travel) / 343.0 * SAMPLE_RATE_HZ).astype(int)

    @property
    def chip_offset_in_frame(self) -> int:
        return {
            "start": 8,
            "middle": (self.frame_samples - CHIP_SAMPLES) // 2,
            "end": self.frame_samples - CHIP_SAMPLES - 8,
        }[self.place]


def _cases(edge_m: float, frame_ms: int, **changes: object) -> list[WideArrayCase]:
    return [
        WideArrayCase(edge_m, frame_ms * SAMPLE_RATE_HZ // 1000, place, direction, **changes)
        for place in ("start", "middle", "end")
        for direction in ("edge", "apex")
    ]


def _node(offsets_m: np.ndarray) -> NodeSpec:
    return NodeSpec(
        id="wide",
        node_type=NodeType.ARRAY,
        position_m=(0.0, 0.0, 1.5),
        sensor_offsets_m=[tuple(offset) for offset in np.asarray(offsets_m).tolist()],
        capabilities=["audio"],
        metadata={"boot_count": 1},
    )


def _ambience(channel_count: int, sample_count: int) -> np.ndarray:
    return AMBIENCE_RMS * np.random.default_rng(3).standard_normal((channel_count, sample_count))


def _add_chip(audio: np.ndarray, first_arrival: int, case: WideArrayCase) -> None:
    chip = CHIP_PEAK * np.sin(2.0 * np.pi * 2600.0 * np.arange(CHIP_SAMPLES) / SAMPLE_RATE_HZ)
    for channel, delay in enumerate(case.delay_samples[: audio.shape[0]]):
        start = first_arrival + delay
        audio[channel, start : start + CHIP_SAMPLES] += chip * (case.first_microphone_gain if channel == 0 else 1.0)


async def _solve_windows(
    fusion: FusionNode,
    node: NodeSpec,
    audio: np.ndarray,
    frame_samples: int,
    monkeypatch: pytest.MonkeyPatch,
    lost_frames: Collection[int] = (),
) -> list[tuple[int, int]]:
    """Start and end of the audio each solve reads, in samples of the stream."""
    windows: list[tuple[int, int]] = []

    async def record_window(*, center_time_ns: int, window_seconds: float, **_: object) -> tuple[dict, dict]:
        centre = (center_time_ns - START_TIME_NS) * SAMPLE_RATE_HZ / 1e9
        half_window = window_seconds * SAMPLE_RATE_HZ / 2.0
        windows.append((round(centre - half_window), round(centre + half_window)))
        return {}, {}

    monkeypatch.setattr(fusion.buffer, "get_synchronized_window_with_coverage", record_window)
    for frame_index in range(audio.shape[1] // frame_samples):
        if frame_index in lost_frames:
            continue
        first_sample = frame_index * frame_samples
        await fusion.ingest(
            IngestFrameRequest(
                node=node,
                frame={
                    "start_time_ns": START_TIME_NS + first_sample * 1_000_000_000 // SAMPLE_RATE_HZ,
                    "sample_rate_hz": SAMPLE_RATE_HZ,
                    "channels": audio.shape[0],
                    "encoding": "pcm16le",
                    "samples_b64": encode_pcm16le_b64(
                        audio[:, first_sample : first_sample + frame_samples].astype(np.float32)
                    ),
                    "sequence": frame_index,
                    "time_quality": "gps_locked",
                },
            )
        )
    for candidate in _drain_queued_candidates(fusion):
        await fusion._localize_candidate(candidate)
    return windows


async def _fault_of(
    case: WideArrayCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    channel_count: int = 4,
    **settings: object,
) -> str | None:
    """Two chips one cooldown apart, so a cooldown that starts late swallows the
    second. What is wrong with the case, if anything."""
    directory = tmp_path / f"{case.place}-{case.direction}-{case.first_microphone_gain}"
    directory.mkdir()
    fusion, storage = await _fusion(directory, **{"trigger_rms": 1.0, **settings})
    try:
        first_chip_frame = math.ceil(AMBIENCE_SAMPLES / case.frame_samples)
        cooldown_frames = math.ceil(COOLDOWN_SAMPLES / case.frame_samples)
        frame_count = first_chip_frame + cooldown_frames + 6
        audio = _ambience(channel_count, frame_count * case.frame_samples)
        first_arrivals = [
            frame * case.frame_samples + case.chip_offset_in_frame
            for frame in (first_chip_frame, first_chip_frame + cooldown_frames)
        ]
        for first_arrival in first_arrivals:
            _add_chip(audio, first_arrival, case)
        node = _node(case.offsets_m[:channel_count])
        windows = await _solve_windows(fusion, node, audio, case.frame_samples, monkeypatch)
    finally:
        await storage.close()
    relative = [(start - arrival, end - arrival) for (start, end), arrival in zip(windows, first_arrivals)]
    delays = case.delay_samples[:channel_count]
    if len(windows) == 2 and all(start <= 0 and end >= delays.max() + CHIP_SAMPLES for start, end in relative):
        return None
    return f"{case}: windows {relative} against arrivals {delays.tolist()} + {CHIP_SAMPLES}"


@pytest.mark.parametrize("frame_ms", [20, 64, 80, 112, 320])
@pytest.mark.parametrize("edge_m", [1.2, 3.0, 6.0])
async def test_a_chip_is_solved_on_every_microphone_of_a_wide_array(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edge_m: float, frame_ms: int
) -> None:
    faults = [await _fault_of(case, tmp_path, monkeypatch) for case in _cases(edge_m, frame_ms)]
    assert not any(faults), "\n".join(filter(None, faults))


@pytest.mark.parametrize("frame_ms", [20, 64, 112, 320])
@pytest.mark.parametrize("gain", [0.4, 3.0])
async def test_the_first_microphone_need_not_be_the_loudest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gain: float, frame_ms: int
) -> None:
    faults = [
        await _fault_of(case, tmp_path, monkeypatch) for case in _cases(6.0, frame_ms, first_microphone_gain=gain)
    ]
    assert not any(faults), "\n".join(filter(None, faults))


@pytest.mark.parametrize("frame_ms", [20, 64, 112, 320])
@pytest.mark.parametrize("edge_m", [1.2, 3.0, 6.0])
async def test_a_chip_only_the_first_microphone_hears_loudly_waits_for_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edge_m: float, frame_ms: int
) -> None:
    """Only the frame with the first arrival clears the gate. If the chip ends
    that frame, the others hear it in the next one, so the frame must wait."""
    cases = _cases(edge_m, frame_ms, first_microphone_gain=3.0)
    others_frame_rms = CHIP_PEAK * math.sqrt(0.5 * CHIP_SAMPLES / cases[0].frame_samples)
    settings = {"trigger_rms": 1.8 * others_frame_rms, "trigger_noise_floor_relative_enabled": False}
    faults = [await _fault_of(case, tmp_path, monkeypatch, **settings) for case in cases]
    assert not any(faults), "\n".join(filter(None, faults))


@pytest.mark.parametrize("frame_ms", [20, 64])
async def test_two_microphones_far_apart_are_not_checked_but_solved_over_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frame_ms: int
) -> None:
    faults = [
        await _fault_of(case, tmp_path, monkeypatch, channel_count=2, trigger_rms=10.0 * AMBIENCE_RMS)
        for case in _cases(6.0, frame_ms)
    ]
    assert not any(faults), "\n".join(filter(None, faults))


@pytest.mark.parametrize("frame_ms", [20, 64, 112, 320])
async def test_a_small_array_keeps_the_window_that_ends_with_its_loud_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frame_ms: int
) -> None:
    fusion, storage = await _fusion(tmp_path, trigger_rms=1.0)
    try:
        case = replace(_cases(SIRITH_TETRA_EDGE_M, frame_ms)[0], place="end")
        loud_frame = math.ceil(AMBIENCE_SAMPLES / case.frame_samples)
        audio = _ambience(4, (loud_frame + 4) * case.frame_samples)
        _add_chip(audio, loud_frame * case.frame_samples + case.chip_offset_in_frame, case)
        frame_end = (loud_frame + 1) * case.frame_samples
        windows = await _solve_windows(fusion, _node(case.offsets_m), audio, case.frame_samples, monkeypatch)
        assert windows == [(frame_end - LOCALIZATION_WINDOW_SAMPLES, frame_end)]
    finally:
        await storage.close()


async def test_the_solve_waits_one_frame_longer_for_audio_that_has_not_arrived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window reaches past the loud frame, and the next 320 ms frame comes
    later than the usual wait allows."""
    fusion, storage = await _fusion(tmp_path, trigger_rms=1.0)
    waits_seconds = []

    async def record_wait(*, timeout_s: float, **_: object) -> tuple[bool, list]:
        waits_seconds.append(timeout_s)
        return False, []

    monkeypatch.setattr(fusion, "_await_window_coverage", record_wait)
    try:
        case = WideArrayCase(6.0, 320 * SAMPLE_RATE_HZ // 1000, "middle", "edge")
        audio = _ambience(4, 9 * case.frame_samples)
        _add_chip(audio, 7 * case.frame_samples + case.chip_offset_in_frame, case)
        await _solve_windows(fusion, _node(case.offsets_m), audio, case.frame_samples, monkeypatch)
        assert waits_seconds == [pytest.approx(fusion.localization_config.localization_buffer_wait_max_seconds + 0.32)]
    finally:
        await storage.close()


NOISE_FRAME = 100
NOISE_FRAME_SAMPLES = 320


@pytest.mark.parametrize(
    ("edge_m", "call_delay_samples", "lost_frames"),
    [(1.2, 360, 0), (6.0, 680, 0), (6.0, 3000, 9)],
    ids=["next_frame", "after_the_crossing_time", "begun_in_a_packet_gap"],
)
async def test_a_call_after_rejected_noise_is_solved_as_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edge_m: float, call_delay_samples: int, lost_frames: int
) -> None:
    """Noise on one microphone makes ``NOISE_FRAME`` loud. The call after it must
    not make that frame's trigger open."""
    case = WideArrayCase(edge_m, NOISE_FRAME_SAMPLES, "start", "edge")
    audio = _ambience(4, (NOISE_FRAME + 30) * NOISE_FRAME_SAMPLES)
    noise_start = NOISE_FRAME * NOISE_FRAME_SAMPLES
    noise = 60.0 * AMBIENCE_RMS * np.random.default_rng(99).standard_normal(NOISE_FRAME_SAMPLES)
    audio[0, noise_start : noise_start + NOISE_FRAME_SAMPLES] += noise
    first_arrival = noise_start + call_delay_samples
    _add_chip(audio, first_arrival, case)
    # The noise clears the absolute gate, the call only the relative one.
    fusion, storage = await _fusion(tmp_path, trigger_rms=35.0 * AMBIENCE_RMS)
    event_times = []
    try:
        confirm_trigger = fusion._ingest_processor.confirm_trigger
        monkeypatch.setattr(
            fusion._ingest_processor,
            "confirm_trigger",
            lambda trigger: (event_times.append(trigger.event_time_ns), confirm_trigger(trigger)),
        )
        lost = range(NOISE_FRAME + 1, NOISE_FRAME + 1 + lost_frames)
        windows = await _solve_windows(fusion, _node(case.offsets_m), audio, NOISE_FRAME_SAMPLES, monkeypatch, lost)
    finally:
        await storage.close()
    assert len(windows) == 1
    assert windows[0][0] <= first_arrival and windows[0][1] >= first_arrival + case.delay_samples.max() + CHIP_SAMPLES
    # The cooldown starts with the call: with the frame it was loud in.
    committed_frame_end = (event_times[0] - START_TIME_NS) * SAMPLE_RATE_HZ / 1e9 + LOCALIZATION_WINDOW_SAMPLES / 2
    assert committed_frame_end > first_arrival
