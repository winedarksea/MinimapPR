"""When the omni scanner reads a node: only for audio it has not read before.

Runs the real scanner on the real buffer. The old scanner re-read a buffer that
had received nothing since its last scan, so one sound was reported again (and
late) at every scan of an outage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import omni_scan_classifier_binding
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.omni_scanner import ContinuousOmniScanner, OmniScanResult
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from tests.test_fusion_node_omni_scan_and_method_stamping import _fusion
from tests.test_omni_scanner import _node, _Runtime, _StubClassifier, _StubRegistry

T0_NS = 1_739_950_000_000_000_000
NS = 1_000_000_000
FRAME_SECONDS = 0.25
RATE_HZ = 8_000


@dataclass
class _ScanSettings:
    omni_scan_enabled: bool = True
    omni_scan_interval_seconds: float = 30.0
    omni_scan_window_seconds: float = 21.0
    omni_scan_min_rms: float = 0.001
    omni_scan_clearest_channel_gate_enabled: bool = False
    omni_scan_shortest_clip_seconds: float = 3.0


@dataclass
class _Stream:
    """One node's microphone; its sample at index i is a fixed noise value."""

    buffer: MultiSensorBuffer
    node_id: str = "node-a"
    rate_hz: int = RATE_HZ
    level: float = 0.1
    noise: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        seed = sum(self.node_id.encode())
        self.noise = np.random.default_rng(seed).normal(0.0, self.level, 200 * self.rate_hz).astype(np.float32)

    @property
    def sensor_id(self) -> str:
        return f"{self.node_id}:ch0"

    async def send(self, start_s: float, end_s: float, *, clock_offset_s: float = 0.0, first_index_at_s: float = 0.0,
                   lost_frames: frozenset[int] = frozenset()) -> None:
        for frame_number in range(round(start_s / FRAME_SECONDS), round(end_s / FRAME_SECONDS)):
            if frame_number in lost_frames:
                continue
            frame_start_s = frame_number * FRAME_SECONDS
            first = round(frame_start_s * self.rate_hz)
            count = round(FRAME_SECONDS * self.rate_hz)
            await self.buffer.append(
                sensor_id=self.sensor_id,
                sample_rate_hz=self.rate_hz,
                start_time_ns=T0_NS + round((frame_start_s + clock_offset_s) * NS),
                samples=self.noise[first : first + count],
                start_sample_index=first - round(first_index_at_s * self.rate_hz),
            )

    def heard(self, start_s: float, end_s: float) -> np.ndarray:
        return self.noise[round(start_s * self.rate_hz) : round(end_s * self.rate_hz)]


def _buffer(**kwargs) -> MultiSensorBuffer:
    return MultiSensorBuffer(max_duration_seconds=32.0, **kwargs)


def _scanner(streams: list[_Stream], results: list[OmniScanResult], *, classifier=None, **settings) -> ContinuousOmniScanner:
    async def sink(result: OmniScanResult) -> None:
        results.append(result)

    return ContinuousOmniScanner(
        settings=_ScanSettings(**settings),
        classifier=classifier or _StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(stream.node_id), [stream.sensor_id]) for stream in streams]),
        buffer=streams[0].buffer,
        sink=sink,
    )


def _end_s(result: OmniScanResult) -> float:
    return (result.end_time_ns - T0_NS) / NS


@pytest.mark.asyncio
async def test_a_stopped_stream_is_scanned_once_and_not_again() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 30)

    for _ in range(3):
        await scanner.scan_once()

    assert [_end_s(result) for result in results] == [30.0]
    assert scanner.stats()["scans_skipped_no_new_audio"] == 2


@pytest.mark.asyncio
async def test_a_stopped_stream_below_the_rms_gate_is_judged_once() -> None:
    stream, results = _Stream(_buffer(), level=1e-5), []
    scanner = _scanner([stream], results)
    await stream.send(0, 30)

    await scanner.scan_once()
    await scanner.scan_once()

    assert results == []
    assert scanner.stats()["scans_skipped_rms"] == 1


@pytest.mark.asyncio
async def test_a_resumed_stream_is_read_without_the_sound_from_before_the_outage() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 30)
    await scanner.scan_once()

    await stream.send(40, 40.25)  # one packet after the outage
    await scanner.scan_once()
    await scanner.scan_once()
    assert [_end_s(result) for result in results] == [30.0, 40.25]
    heard = results[1].audio[results[1].audio != 0.0]
    assert np.array_equal(heard, stream.heard(40, 40.25))
    assert scanner.stats()["scans_new_part_only"] == 1

    await stream.send(40.25, 70.25)  # a whole interval of sound: whole windows again
    await scanner.scan_once()
    assert _end_s(results[-1]) == 70.25
    assert results[-1].audio.size == 21 * RATE_HZ


@pytest.mark.asyncio
async def test_a_short_burst_between_two_outages_is_scanned_once() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 30)
    await scanner.scan_once()
    await stream.send(70, 72.5)
    for _ in range(4):
        await scanner.scan_once()
    assert [_end_s(result) for result in results] == [30.0, 72.5]


@pytest.mark.asyncio
async def test_a_nodes_first_short_sound_is_scanned_once() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 2.5)
    for _ in range(3):
        await scanner.scan_once()
    assert [_end_s(result) for result in results] == [2.5]


@pytest.mark.asyncio
async def test_a_stream_with_heavy_steady_loss_is_scanned_at_every_tick() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    lost = frozenset(frame for frame in range(800) if frame % 8 != 0)
    for tick in range(6):
        await stream.send(tick * 30, (tick + 1) * 30, lost_frames=lost)
        await scanner.scan_once()
    assert len(results) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stops_at_s", "read_from_s"),
    # Lead-in only up to the shortest clip: re-reading 21 s would report the old calls again.
    [(31.5, 28.5), (33.0, 30.0), (45.0, 30.0)],
)
async def test_the_last_sound_before_an_outage_is_scanned_once_without_rereading_old_sound(
    stops_at_s, read_from_s
) -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 30)
    await scanner.scan_once()
    await stream.send(30, stops_at_s)

    await scanner.scan_once()
    await scanner.scan_once()

    assert [_end_s(result) for result in results] == [30.0, stops_at_s]
    assert np.array_equal(results[1].audio, stream.heard(read_from_s, stops_at_s))


@pytest.mark.asyncio
async def test_sound_on_both_sides_of_a_short_outage_is_scanned() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results, omni_scan_interval_seconds=10.0)
    await stream.send(0, 20)
    await scanner.scan_once()
    await stream.send(20, 21)
    await stream.send(29, 30)

    await scanner.scan_once()
    assert _end_s(results[-1]) == 30.0
    assert np.array_equal(results[-1].audio[-10 * RATE_HZ : -9 * RATE_HZ], stream.heard(20, 21))
    assert np.array_equal(results[-1].audio[-RATE_HZ:], stream.heard(29, 30))


@pytest.mark.asyncio
@pytest.mark.parametrize("loss_fraction", [0.0, 0.2])
@pytest.mark.parametrize(("interval_s", "window_s"), [(30.0, 21.0), (10.0, 21.0), (5.0, 3.0), (2.0, 21.0), (1.0, 0.5)])
async def test_continuous_audio_is_read_in_the_same_windows_as_before(interval_s, window_s, loss_fraction) -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results, omni_scan_interval_seconds=interval_s, omni_scan_window_seconds=window_s)
    frame_count = round(120 / FRAME_SECONDS)
    lost = np.flatnonzero(np.random.default_rng(3).random(frame_count) < loss_fraction)
    expected = []
    for tick in range(1, int(120 / interval_s) + 1):
        await stream.send((tick - 1) * interval_s, tick * interval_s, lost_frames=frozenset(lost.tolist()))
        # What the scanner read before this change: always the buffer's tail.
        windows, _rate, end_ns = await stream.buffer.get_recent_window_for_sensors([stream.sensor_id], window_s)
        expected.append((end_ns, windows[stream.sensor_id]))
        await scanner.scan_once()

    assert len(results) == len(expected)
    for result, (end_ns, audio) in zip(results, expected, strict=True):
        assert result.end_time_ns == end_ns
        assert np.array_equal(result.audio, audio)


@pytest.mark.asyncio
async def test_a_scan_right_after_an_overrun_still_covers_every_second() -> None:
    """A slow scan can put two scans of a node under the minimum apart; the
    second must not be skipped, or those seconds would leave the next window."""
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    previous_s = 0.0
    old_seconds, new_seconds = set(), set()
    for scan_s in (29.0, 30.0, 60.0):
        await stream.send(previous_s, scan_s)
        await scanner.scan_once()
        old_seconds |= set(range(int(max(0.0, scan_s - 21.0)), int(scan_s)))
        previous_s = scan_s
    for result in results:
        end = round(_end_s(result))
        new_seconds |= set(range(end - result.audio.size // RATE_HZ, end))
    assert len(results) == 3
    assert new_seconds == old_seconds


@pytest.mark.asyncio
@pytest.mark.parametrize("step_s", [-5.0, 5.0, 3600.0])
async def test_a_clock_step_is_not_new_audio(step_s) -> None:
    """The step moves the buffer's end time, not the amount of audio received."""
    policy = TimelineDisciplinePolicy.from_settings(Settings())
    stream, results = _Stream(_buffer(timeline_discipline_policy=policy)), []
    scanner = _scanner([stream], results)
    await stream.send(0, 30)
    await scanner.scan_once()

    await stream.send(40, 40.5, clock_offset_s=step_s)
    await scanner.scan_once()
    # Counted by the clock, 5 s or an hour would have been new.
    assert np.array_equal(results[-1].audio[results[-1].audio != 0.0], stream.heard(40, 40.5))

    await stream.send(40.5, 44, clock_offset_s=step_s)
    await scanner.scan_once()
    assert len(results) == 3
    assert np.array_equal(results[-1].audio[-round(3.5 * RATE_HZ) :], stream.heard(40.5, 44))


@pytest.mark.asyncio
async def test_a_reboot_starts_new_audio_from_sample_zero() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 100)
    await scanner.scan_once()

    await stream.send(105, 106, first_index_at_s=105)
    await scanner.scan_once()
    assert np.array_equal(results[-1].audio, stream.heard(105, 106))
    await stream.send(106, 110, first_index_at_s=105)
    await scanner.scan_once()
    await scanner.scan_once()

    assert [_end_s(result) for result in results] == [100.0, 106.0, 110.0]
    assert np.array_equal(results[-1].audio, stream.heard(105, 110))


@pytest.mark.asyncio
async def test_a_node_that_keeps_rebooting_is_scanned_after_every_reboot() -> None:
    """Up for 15 s each time: every boot puts its audio on the same sample indices."""
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    for boot in range(5):
        await stream.send(15 * boot, 15 * (boot + 1), first_index_at_s=15 * boot)
        await scanner.scan_once()
        assert len(results) == boot + 1
        assert np.isin(stream.heard(15 * boot, 15 * (boot + 1)), results[-1].audio).all()


@pytest.mark.asyncio
async def test_an_overlapping_frame_placed_by_time_does_not_bring_back_old_sound() -> None:
    """Without sample indices a jittery timestamp can overlap received audio."""
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    for start_s, end_s in ((0.0, 30.0), (29.8, 30.3)):
        await stream.buffer.append(
            sensor_id=stream.sensor_id, sample_rate_hz=RATE_HZ, start_time_ns=T0_NS + round(start_s * NS),
            samples=stream.heard(start_s + 50.0, end_s + 50.0),
        )
        await stream.buffer.append(
            sensor_id=stream.sensor_id, sample_rate_hz=RATE_HZ, start_time_ns=T0_NS + round((end_s - 0.2) * NS),
            samples=stream.heard(end_s, end_s + 0.25),
        )
        await scanner.scan_once()
    assert results[1].audio.size == 3 * RATE_HZ


@pytest.mark.asyncio
async def test_a_backfilled_gap_is_scanned_and_a_repeated_frame_is_not() -> None:
    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results)
    await stream.send(0, 20)
    await stream.send(25, 30)
    await scanner.scan_once()

    await stream.send(26, 30)  # the same audio again
    await scanner.scan_once()
    assert len(results) == 1

    await stream.send(20, 25)  # the lost audio, delivered late
    await scanner.scan_once()
    await scanner.scan_once()
    assert len(results) == 2
    assert np.array_equal(results[-1].audio, stream.heard(20, 25))
    assert _end_s(results[-1]) == 25.0


@pytest.mark.asyncio
async def test_each_node_is_judged_in_its_own_sample_rate() -> None:
    buffer, results = _buffer(), []
    slow, fast = _Stream(buffer, "node-slow", 8_000), _Stream(buffer, "node-fast", 48_000)
    scanner = _scanner([slow, fast], results)
    for stream in (slow, fast):
        await stream.send(0, 30)
    await scanner.scan_once()
    # The same sample count is 3 s for one node and 0.5 s for the other.
    await slow.send(40, 43)
    await fast.send(40, 40.5)
    await scanner.scan_once()

    # Both read from the end of their old audio at 30 s, whatever their rate.
    assert [(result.node.id, _end_s(result), result.audio.size / result.sample_rate_hz) for result in results] == [
        ("node-slow", 30.0, 21.0), ("node-fast", 30.0, 21.0), ("node-slow", 43.0, 13.0), ("node-fast", 40.5, 10.5),
    ]


@pytest.mark.asyncio
async def test_a_failed_classification_is_tried_again() -> None:
    class _FailsOnce(_StubClassifier):
        def classify(self, samples, sample_rate_hz):
            result = super().classify(samples, sample_rate_hz)
            if self.calls == 1:
                raise RuntimeError("model busy")
            return result

    stream, results = _Stream(_buffer()), []
    scanner = _scanner([stream], results, classifier=_FailsOnce())
    await stream.send(0, 30)
    with pytest.raises(RuntimeError):
        await scanner.scan_once()
    await scanner.scan_once()
    assert len(results) == 1


@pytest.mark.asyncio
async def test_a_scanner_restart_does_not_reread_a_stopped_stream(tmp_path, monkeypatch) -> None:
    """A site-origin change restarts the scanner; FusionNode hands on what was read."""
    monkeypatch.setattr(omni_scan_classifier_binding, "build_omni_scan_classifier", lambda *a, **k: _StubClassifier())
    fusion, storage, registry = await _fusion(tmp_path, omni_scan_enabled=True)
    await registry.upsert(_node(), T0_NS)
    await storage.upsert_node(spec=_node(), last_seen_ns=T0_NS, position_geo=None)
    await _Stream(fusion.buffer).send(0, 30)
    await fusion._start_omni_scanner()
    await fusion._omni_scanner.scan_once()
    assert fusion._omni_scanner.stats()["scans_completed"] == 1

    await fusion._restart_omni_scanner(None)
    await fusion._omni_scanner.scan_once()
    assert fusion._omni_scanner.stats()["scans_completed"] == 0
    assert fusion._omni_scanner.stats()["scans_skipped_no_new_audio"] == 1
    await fusion._omni_scanner.stop()
    await storage.close()


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_the_minimum_of_new_audio_must_be_a_usable_number(value: float) -> None:
    with pytest.raises(ValueError, match="OMNI_SCAN_MIN_NEW_AUDIO"):
        Settings(omni_scan_shortest_clip_seconds=value)
