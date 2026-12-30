"""What a capture session's in-memory audio is missing, and why."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby

from minimappr.core.captured_packet_timing import CapturedFrameTiming


class IncompleteInMemoryCaptureError(RuntimeError):
    """The in-memory mirror lost samples (bound exceeded or timeline reset); render from the raw store."""


class NoCapturedAudioError(RuntimeError):
    """The requested sensors have no audio in the capture."""


@dataclass(frozen=True, slots=True)
class CaptureAudioLosses:
    # Clock jumps that wiped what was held before them; how much is not known.
    timeline_resets: int = 0
    samples_beyond_bound: int = 0
    # Samples of frames that arrived placed before the buffer's first sample
    # (a late/reordered first frame); the mirror cannot grow backwards.
    samples_before_start: int = 0
    # Their time cannot belong to the capture: a clock without GPS or NTP yet,
    # or after a reboot also a time past the bound or before the earlier boot stopped.
    # Also audio at another sample rate than the sensor started the capture with.
    samples_not_placed: int = 0

    @property
    def extractable(self) -> bool:
        """What is held lies where it belongs; only samples with an impossible time may be missing."""
        return self.samples_beyond_bound == 0 and self.timeline_resets == 0 and self.samples_before_start == 0

    @property
    def complete(self) -> bool:
        return self.extractable and self.samples_not_placed == 0

    def describe(self) -> str:
        return (
            f"{self.samples_beyond_bound} samples past the bound, {self.samples_before_start} samples "
            f"before its start, {self.timeline_resets} timeline resets, "
            f"{self.samples_not_placed} samples whose time or sample rate cannot belong to the capture"
        )


@dataclass(frozen=True, slots=True)
class InMemoryCaptureCompleteness(CaptureAudioLosses):
    """What the bounded in-memory mirror failed to hold, summed over sensors."""

    bound_seconds: float = 0.0

    def describe(self) -> str:
        return (
            f"in-memory capture (bound {self.bound_seconds:.1f} s) is incomplete: "
            f"{CaptureAudioLosses.describe(self)}"
        )


def runs_of_possible_packets(
    packets: Sequence[CapturedFrameTiming], is_possible: Callable[[CapturedFrameTiming], bool]
) -> Iterator[list[CapturedFrameTiming]]:
    """The clock can jump to true time inside an upload: its packets in runs, without the impossible ones."""
    for possible, run in groupby(packets, key=is_possible):
        if possible:
            yield list(run)
