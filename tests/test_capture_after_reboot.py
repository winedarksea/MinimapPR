"""A node that reboots during a capture never costs the audio from before the reboot.

Both live nodes report ``boot_count`` 1 after every power cut and stamp packets
with the firmware build date until GPS or NTP is back.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
from minimappr.core.capture_write_through import CaptureRenderAudioSource, choose_render_audio_source
from minimappr.core.captured_packet_timing import CapturedFrameTiming

SENSOR_ID = "node:ch0"
RATE_HZ = 1_000
PACKET_SAMPLES = 100
SECOND_NS = 1_000_000_000
PACKET_NS = SECOND_NS // 10
START_NS = 1_798_000_000 * SECOND_NS
BUILD_DATE_NS = START_NS - 40 * 24 * 3_600 * SECOND_NS
BOUND_SECONDS = 10.0
UPTIME_SAMPLES = 5_000_000


class _Node:
    """Sends 100 ms packets of a constant level into a capture; the clock is the test's."""

    def __init__(self, session_started_ns: int | None = None) -> None:
        self.capture = ChunkedCaptureSessionBuffer(
            [SENSOR_ID], max_duration_seconds=BOUND_SECONDS, session_started_ns=session_started_ns
        )

    def send(
        self,
        level: float,
        packet_times_ns: list[int],
        *,
        boot_id: int | None,
        first_sample_index: int | None,
        on_packet_time: bool = True,
        boot_session: str = "boot-1",
    ) -> None:
        self.capture.append(
            sensor_id=SENSOR_ID,
            sample_rate_hz=RATE_HZ,
            start_time_ns=packet_times_ns[0],
            samples=np.full(len(packet_times_ns) * PACKET_SAMPLES, level, dtype=np.float32),
            start_sample_index=first_sample_index,
            packet_timings=[
                CapturedFrameTiming(
                    sample_offset=index * PACKET_SAMPLES,
                    sample_count=PACKET_SAMPLES,
                    start_time_ns=time_ns,
                    time_quality="gps_locked",
                    sequence=index,
                    boot_session=boot_session,
                    boot_id=boot_id,
                    start_time_is_packet_time=on_packet_time,
                )
                for index, time_ns in enumerate(packet_times_ns)
            ],
        )

    def first_second_before_the_reboot(self) -> None:
        self.send(0.25, _times(START_NS, 10), boot_id=11, first_sample_index=UPTIME_SAMPLES)

    def levels(self, seconds: int = 5) -> list[float]:
        """Mean level of every 100 ms of the capture."""
        samples, _rate_hz, _sync = self.capture.extract_range([SENSOR_ID], START_NS, START_NS + seconds * SECOND_NS)
        return samples.reshape(-1, PACKET_SAMPLES).mean(axis=1).tolist()

    @property
    def not_placed(self) -> int:
        return self.capture.audio_losses([SENSOR_ID]).samples_not_placed


def _times(first_ns: int, count: int) -> list[int]:
    return [first_ns + index * PACKET_NS for index in range(count)]


def _levels(*runs: tuple[float, int]) -> list[float]:
    return [level for level, count in runs for _ in range(count)]


@pytest.mark.parametrize("uploads", ["one per packet", "one for all"])
def test_build_date_packets_are_left_out_until_the_clock_is_right(uploads: str) -> None:
    node = _Node()
    node.first_second_before_the_reboot()
    # Two packets on the build date, then the clock jumps to true time in the same boot.
    times = _times(BUILD_DATE_NS, 2) + _times(START_NS + 3 * SECOND_NS, 20)
    if uploads == "one for all":
        node.send(0.5, times, boot_id=22, first_sample_index=0)
    else:
        for index, time_ns in enumerate(times):
            node.send(0.5, [time_ns], boot_id=22, first_sample_index=index * PACKET_SAMPLES)
    assert node.levels() == _levels((0.25, 10), (0.0, 20), (0.5, 20))
    assert node.not_placed == 2 * PACKET_SAMPLES
    timings = node.capture.frame_timings_in_range(SENSOR_ID, START_NS, START_NS + 5 * SECOND_NS)
    assert [(timing.boot_id, timing.start_time_ns) for timing in timings] == [
        *((11, time_ns) for time_ns in _times(START_NS, 10)),
        *((22, time_ns) for time_ns in times[2:]),
    ]


def test_a_reboot_longer_than_the_bound_keeps_the_audio_before_it() -> None:
    node = _Node()
    node.first_second_before_the_reboot()
    node.send(0.5, _times(START_NS + 3_600 * SECOND_NS, 5), boot_id=22, first_sample_index=0)
    assert node.levels() == _levels((0.25, 10), (0.0, 40))
    assert node.not_placed == 5 * PACKET_SAMPLES


def test_audio_running_past_the_bound_after_a_reboot_is_cut_at_the_bound() -> None:
    node = _Node()
    node.first_second_before_the_reboot()
    node.send(0.5, _times(START_NS + 9 * SECOND_NS + PACKET_NS // 2, 12), boot_id=22, first_sample_index=0)
    assert node.levels(10)[:10] == _levels((0.25, 10))
    assert node.levels(10)[-1] == 0.5
    assert node.not_placed == 12 * PACKET_SAMPLES - 950


def test_a_wrong_time_inside_the_window_does_not_overwrite_the_earlier_boot() -> None:
    node = _Node()
    node.first_second_before_the_reboot()
    node.send(0.5, _times(START_NS + SECOND_NS // 2, 3), boot_id=22, first_sample_index=0)
    node.send(0.5, _times(START_NS + 2 * SECOND_NS, 10), boot_id=22, first_sample_index=300)
    assert node.levels() == _levels((0.25, 10), (0.0, 10), (0.5, 10), (0.0, 20))
    assert node.not_placed == 3 * PACKET_SAMPLES


def test_a_held_back_upload_from_before_the_reboot_lands_in_its_own_gap() -> None:
    node = _Node()
    node.first_second_before_the_reboot()
    node.send(0.5, _times(START_NS + 3 * SECOND_NS, 10), boot_id=22, first_sample_index=0)
    node.send(0.25, _times(START_NS + SECOND_NS, 5), boot_id=11, first_sample_index=UPTIME_SAMPLES + 1_000)
    node.send(0.5, _times(START_NS + 4 * SECOND_NS, 10), boot_id=22, first_sample_index=1_000)
    assert node.levels() == _levels((0.25, 15), (0.0, 15), (0.5, 20))
    assert node.not_placed == 0


def test_audio_from_before_the_reboot_survives_arriving_after_build_date_packets() -> None:
    # The sidecar sorts a backlog by packet time, so the build date comes out first.
    node = _Node(session_started_ns=START_NS + SECOND_NS // 5)
    node.send(0.5, _times(BUILD_DATE_NS, 3), boot_id=22, first_sample_index=0)
    node.first_second_before_the_reboot()
    node.send(0.5, _times(START_NS + 3 * SECOND_NS, 10), boot_id=22, first_sample_index=300)
    node.send(0.25, _times(START_NS + SECOND_NS, 5), boot_id=11, first_sample_index=UPTIME_SAMPLES + 1_000)
    assert node.levels() == _levels((0.25, 15), (0.0, 15), (0.5, 10), (0.0, 10))
    assert node.not_placed == 3 * PACKET_SAMPLES


def test_receipt_times_place_a_rebooted_node_until_packet_time_is_back() -> None:
    node = _Node()
    node.first_second_before_the_reboot()
    # One upload is received at one moment: its packets follow each other by count.
    received_ns = START_NS + 2 * SECOND_NS
    for index in range(3):
        node.send(0.5, [received_ns], boot_id=22, first_sample_index=index * PACKET_SAMPLES, on_packet_time=False)
    node.send(0.75, _times(START_NS + 4 * SECOND_NS, 10), boot_id=22, first_sample_index=300)
    assert node.levels() == _levels((0.25, 10), (0.0, 10), (0.5, 3), (0.0, 17), (0.75, 10))


def test_a_rebooted_node_without_sample_indices_is_placed_by_time() -> None:
    node = _Node()
    node.send(0.25, _times(START_NS, 10), boot_id=11, first_sample_index=None)
    node.send(0.5, [BUILD_DATE_NS], boot_id=22, first_sample_index=None)
    for time_ns in _times(START_NS + 3 * SECOND_NS, 20):
        node.send(0.5, [time_ns + 3_000_000], boot_id=22, first_sample_index=None)
    # 3 ms late throughout: placed once, then packet after packet.
    assert node.levels()[:30] == _levels((0.25, 10), (0.0, 20))
    assert node.levels()[31:] == _levels((0.5, 19))
    assert node.not_placed == PACKET_SAMPLES


def test_a_capture_that_starts_on_the_build_date_starts_with_the_first_possible_packet() -> None:
    node = _Node(session_started_ns=START_NS)
    node.send(0.5, _times(BUILD_DATE_NS, 3), boot_id=11, first_sample_index=0)
    node.send(0.5, _times(BUILD_DATE_NS, 2) + _times(START_NS + SECOND_NS, 3), boot_id=11, first_sample_index=300)
    # One packet back on the wrong clock costs only itself.
    node.send(
        0.5, [START_NS + 1_300_000_000, BUILD_DATE_NS, START_NS + 1_500_000_000], boot_id=11, first_sample_index=800
    )
    assert node.levels(2) == _levels((0.0, 10), (0.5, 4), (0.0, 1), (0.5, 1), (0.0, 4))
    assert node.not_placed == 6 * PACKET_SAMPLES
    assert node.capture.in_memory_completeness().timeline_resets == 0


def test_a_clock_far_in_the_future_is_left_out() -> None:
    node = _Node(session_started_ns=START_NS)
    node.send(0.5, _times(START_NS, 10), boot_id=11, first_sample_index=0)
    node.send(0.5, _times(time.time_ns() + 365 * 24 * 3_600 * SECOND_NS, 2), boot_id=11, first_sample_index=1_000)
    assert node.levels(1) == _levels((0.5, 10))
    assert node.not_placed == 2 * PACKET_SAMPLES


def test_a_clock_step_inside_the_possible_window_stays_on_the_sample_count() -> None:
    node = _Node(session_started_ns=START_NS)
    node.send(0.5, _times(START_NS, 5), boot_id=11, first_sample_index=0)
    node.send(0.5, _times(START_NS + 2 * SECOND_NS, 5), boot_id=11, first_sample_index=500)
    assert node.levels(1) == _levels((0.5, 10))
    assert node.not_placed == 0


def test_a_packet_without_a_boot_id_is_not_a_reboot() -> None:
    node = _Node()
    for index, boot_id in enumerate([None, 11, None, 11]):
        node.send(
            0.25,
            [START_NS + index * PACKET_NS],
            boot_id=boot_id,
            first_sample_index=UPTIME_SAMPLES + index * PACKET_SAMPLES,
        )
    assert node.levels(1) == _levels((0.25, 4), (0.0, 6))


def test_without_a_reboot_a_clock_jump_past_the_bound_still_resets_the_capture() -> None:
    node = _Node()
    node.send(0.25, [BUILD_DATE_NS], boot_id=11, first_sample_index=0)
    node.send(0.5, [START_NS], boot_id=11, first_sample_index=PACKET_SAMPLES)
    assert node.capture.in_memory_completeness().timeline_resets == 1
    assert node.not_placed == 0


@pytest.mark.parametrize("raw_store_usable", [True, False])
def test_a_recording_prefers_the_raw_store_but_does_not_need_it(raw_store_usable: bool, tmp_path) -> None:
    from minimappr.recording_store.raw_store_writer import RawStoreWriterState

    node = _Node()
    node.first_second_before_the_reboot()
    node.send(0.5, [BUILD_DATE_NS], boot_id=22, first_sample_index=0)
    completeness = node.capture.in_memory_completeness()
    assert (completeness.extractable, completeness.complete) == (True, False)
    record = SimpleNamespace(
        session_id="session",
        channel_sensor_ids=[SENSOR_ID],
        raw_store_path=tmp_path if raw_store_usable else None,
        raw_store_status=SimpleNamespace(state=RawStoreWriterState.CLOSED) if raw_store_usable else None,
        render_errors={},
    )
    source = choose_render_audio_source(record, node.capture)
    assert source is (CaptureRenderAudioSource.RAW_STORE if raw_store_usable else CaptureRenderAudioSource.CAPTURE_BUFFER)
