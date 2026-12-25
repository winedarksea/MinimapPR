"""A simulated node on a hand-moved clock, for the audio loss and outage tests."""

from __future__ import annotations

from dataclasses import dataclass, field

from minimappr.core.audio_loss_events import NANOSECONDS_PER_SECOND, ObservedFrame

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 1_600  # 0.1 s
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
# 2026-12-24 12:00:00 UTC
NOON_NS = 1_798_113_600 * NANOSECONDS_PER_SECOND


@dataclass
class ManualClock:
    seconds: float = 1_000.0
    wall_offset_ns: int = NOON_NS - 1_000 * NANOSECONDS_PER_SECOND

    def monotonic(self) -> float:
        return self.seconds

    def wall_ns(self) -> int:
        return round(self.seconds * NANOSECONDS_PER_SECOND) + self.wall_offset_ns


@dataclass
class SimulatedNode:
    clock: ManualClock
    node_id: str = "node-a"
    boot_session: str = "boot-1"
    boot_id: int | None = 77
    sends_sample_index: bool = True
    sends_sequence: bool = True
    sequence: int = 0
    samples: int = 0
    # Node clock minus server clock.
    clock_error_ns: int = 0
    counters: dict[str, int] = field(default_factory=lambda: {"runner_publish_timeout_failures": 4})
    wifi_rssi_dbm: int = -61

    def capture(self) -> ObservedFrame:
        """The next 0.1 s of audio; the clock moves to its end."""
        self.clock.seconds += FRAME_SECONDS
        end_ns = self.clock.wall_ns() + self.clock_error_ns
        frame = ObservedFrame(
            node_id=self.node_id,
            boot_session=self.boot_session,
            start_sample_index=self.samples if self.sends_sample_index else None,
            end_sample_index=self.samples + FRAME_SAMPLES if self.sends_sample_index else None,
            sequence=self.sequence if self.sends_sequence else None,
            sample_rate_hz=SAMPLE_RATE_HZ,
            sample_count=FRAME_SAMPLES,
            capture_start_ns=end_ns - round(FRAME_SECONDS * NANOSECONDS_PER_SECOND),
            capture_end_ns=end_ns,
            received_ns=self.clock.wall_ns(),
            timing_diagnostics={
                **self.counters,
                "transport_health": {"boot_id": self.boot_id, "wifi_rssi_dbm": self.wifi_rssi_dbm},
            },
        )
        self.sequence += 1
        self.samples += FRAME_SAMPLES
        return frame

    def capture_seconds(self, seconds: float) -> list[ObservedFrame]:
        return [self.capture() for _ in range(round(seconds / FRAME_SECONDS))]

    def stream(self, observe, seconds: float) -> None:
        for _ in range(round(seconds / FRAME_SECONDS)):
            observe(self.capture())

    def reboot(self, *, boot_session: str, boot_id: int | None) -> None:
        self.boot_session, self.boot_id = boot_session, boot_id
        self.sequence = self.samples = 0
        self.counters = {name: 0 for name in self.counters}


def sent_now(clock: ManualClock, frames: list[ObservedFrame]) -> list[ObservedFrame]:
    """The frames as they arrive when uploaded later than captured."""
    for frame in frames:
        frame.received_ns = clock.wall_ns()
    return frames
