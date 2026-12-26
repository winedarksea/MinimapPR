"""The omni scanner's rule, under random losses, bursts, outages and restarts.

1. Every received sample that lies in the scan window at a tick (what the scanner
   read before it checked for new audio) has been read by the end of that tick.
2. Time alone never causes a read: a tick without new audio reads nothing.
3. A read never consists mostly of old audio around a little new audio.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.omni_scanner import MAX_MINIMUM_NEW_AUDIO_SHARE, OmniScanResult
from tests.test_omni_scan_new_audio import FRAME_SECONDS, NS, T0_NS, _buffer, _scanner, _Stream

SEED = 20261225
RATE_HZ = 400
FRAME_SAMPLES = round(FRAME_SECONDS * RATE_HZ)
RUN_SECONDS = 600
BUFFER_SECONDS = 32.0  # as test_omni_scan_new_audio._buffer
# Sample k of the run holds (k + 1) / 2**20: exact in float32, so a read tells
# which samples it holds, and 0.0 is always a gap.
SAMPLE_VALUE_STEP = 1.0 / 2**20
INTERVAL_WINDOW_PAIRS = [(30.0, 21.0), (10.0, 21.0), (5.0, 3.0), (2.0, 21.0), (20.0, 20.0)]


def _samples_in(audio: np.ndarray) -> set[int]:
    return set((np.round(audio[audio != 0.0] / SAMPLE_VALUE_STEP).astype(int) - 1).tolist())


def _received_frames(rng: np.random.Generator) -> np.ndarray:
    """Which frames of the run arrive: phases of steady loss, bursts and outages."""
    received: list[bool] = []
    while len(received) < round(RUN_SECONDS / FRAME_SECONDS):
        phase = rng.choice(["clean", "lossy", "heavy_loss", "outage", "burst"])
        loss = {"clean": 0.0, "lossy": 0.3, "heavy_loss": rng.uniform(0.8, 0.98), "outage": 1.0, "burst": 0.0}[phase]
        length_s = rng.uniform(0.25, 3.0) if phase == "burst" else rng.uniform(1.0, 70.0)
        received += (rng.random(max(1, round(length_s / FRAME_SECONDS))) >= loss).tolist()
        if phase == "burst":
            received += [False] * round(rng.uniform(3.0, 60.0) / FRAME_SECONDS)
    return np.array(received[: round(RUN_SECONDS / FRAME_SECONDS)])


class _Run:
    def __init__(self, interval_s: float, window_s: float) -> None:
        self.interval_s, self.window_s = interval_s, window_s
        self.results: list[OmniScanResult] = []
        self.first_index_frame = 0
        self.restart_server()

    def restart_server(self) -> None:
        self.stream = _Stream(_buffer(), rate_hz=RATE_HZ)
        self.already_read: set[int] = set()
        self.indices_reused = False
        self.received_since_tick = False
        self.restart_scanner(tracker=None)

    def restart_scanner(self, tracker) -> None:
        self.scanner = _scanner(
            [self.stream], self.results, omni_scan_interval_seconds=self.interval_s,
            omni_scan_window_seconds=self.window_s, omni_scan_min_rms=0.0,
        )
        if tracker is not None:
            self.scanner._new_audio_tracker = tracker

    def reboot_node(self, next_frame: int) -> None:
        """The node counts samples from 0 again. Soon after its last boot that
        puts new audio on buffered indices, and the read bound does not apply."""
        self.indices_reused |= next_frame - self.first_index_frame <= BUFFER_SECONDS / FRAME_SECONDS
        self.first_index_frame = next_frame

    @property
    def buffer(self) -> MultiSensorBuffer:
        return self.stream.buffer

    async def send_frame(self, frame: int) -> None:
        self.received_since_tick = True
        first = frame * FRAME_SAMPLES
        await self.buffer.append(
            sensor_id=self.stream.sensor_id,
            sample_rate_hz=RATE_HZ,
            start_time_ns=T0_NS + round(frame * FRAME_SECONDS * NS),
            samples=((np.arange(first, first + FRAME_SAMPLES) + 1) * SAMPLE_VALUE_STEP).astype(np.float32),
            start_sample_index=first - self.first_index_frame * FRAME_SAMPLES,
        )

    async def tick_and_check(self) -> int:
        """Returns how many reads the tick made."""
        recent = await self.buffer.get_recent_window_for_sensors([self.stream.sensor_id], self.window_s)
        in_window = set() if recent is None else _samples_in(recent[0][self.stream.sensor_id])
        reads_before = len(self.results)
        await self.scanner.scan_once()
        reads = [_samples_in(result.audio) for result in self.results[reads_before:]]
        new_in_window = in_window - self.already_read
        read_now = set().union(*reads)
        assert new_in_window <= read_now, "audio in the scan window was not read"
        assert len(reads) <= 1
        # On reused indices the new audio can land before the window, whose old
        # audio is then read again; without new audio even that must not happen.
        if not new_in_window and not (self.indices_reused and self.received_since_tick):
            assert not reads, "a read without new audio"
        self.received_since_tick = False
        minimum_s = min(3.0, MAX_MINIMUM_NEW_AUDIO_SHARE * min(self.interval_s, self.window_s))
        if new_in_window and not self.indices_reused:
            minimum = round(minimum_s * RATE_HZ)
            overlap = round(max(0.0, self.window_s - self.interval_s) * RATE_HZ)
            old_between_new = max(new_in_window) - min(new_in_window) + 1 - len(new_in_window)
            assert len(read_now - new_in_window) <= max(overlap, minimum) + minimum + old_between_new, "old audio read again"
        self.already_read |= read_now
        return len(reads)


@pytest.mark.asyncio
@pytest.mark.parametrize(("interval_s", "window_s"), INTERVAL_WINDOW_PAIRS)
@pytest.mark.parametrize("case", range(6))
async def test_audio_in_a_scan_window_is_read_and_only_new_audio_causes_a_read(interval_s, window_s, case) -> None:
    rng = np.random.default_rng([SEED, case, round(interval_s), round(window_s)])
    received = _received_frames(rng)
    run = _Run(interval_s, window_s)
    late_frames: list[int] = []
    next_tick_s, read_count, idle_ticks = interval_s, 0, 0
    for frame, arrives in enumerate(received):
        if arrives and rng.random() < 0.02:
            late_frames.append(frame)  # delivered out of order
        elif arrives:
            await run.send_frame(frame)
        if late_frames and rng.random() < 0.1:
            await run.send_frame(late_frames.pop(0))
        now_s = (frame + 1) * FRAME_SECONDS
        if now_s < next_tick_s:
            continue
        reads = await run.tick_and_check()
        read_count, idle_ticks = read_count + reads, idle_ticks + (not reads)
        # Now and then a slow classifier makes the next tick late.
        next_tick_s = now_s + interval_s * (rng.uniform(1.0, 2.0) if rng.random() < 0.1 else 1.0)
        event = rng.random()
        if event < 0.05:
            late_frames.clear()
            run.restart_server()
        elif event < 0.10:
            run.restart_scanner(run.scanner._new_audio_tracker)
        elif event < 0.15:
            late_frames.clear()
            run.reboot_node(frame + 1)
    assert read_count > 0
    # The run ends in silence: whatever is left is read once, then nothing.
    await run.tick_and_check()
    assert await run.tick_and_check() == 0
