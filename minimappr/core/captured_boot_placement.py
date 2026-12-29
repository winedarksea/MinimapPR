"""Places a node's audio on a capture's timeline once the node has rebooted in it.

A reboot restarts the node's sample index, and until GPS or NTP is back its
packets carry the firmware build date or another wrong time. Such a packet is
not placed; one with a possible time is, without touching what an earlier boot
recorded. Until the first reboot the stream itself places the audio.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from minimappr.core.audio_loss_stream import is_same_boot
from minimappr.core.captured_packet_timing import CapturedFrameTiming


@dataclass(slots=True)
class _CapturedBoot:
    session: str | None
    boot_id: int | None
    # Capture sample index minus the node's own; None until a packet was placed.
    sample_index_shift: int | None
    # Capture sample index after the last sample written.
    written_end_index: int | None = None


class CapturedBootPlacement:
    """One sensor's boots in order of first arrival, and where their audio may go."""

    def __init__(self) -> None:
        # The first boot's own sample index is the capture's.
        self._boots = [_CapturedBoot(session=None, boot_id=None, sample_index_shift=0)]
        self._current = self._boots[0]

    @property
    def rebooted(self) -> bool:
        return len(self._boots) > 1

    def observe_upload(self, packets: Sequence[CapturedFrameTiming]) -> None:
        """Make the boot that sent ``packets`` (one upload is one boot) the current one."""
        session = next((packet.boot_session for packet in packets if packet.boot_session is not None), None)
        boot_id = next((packet.boot_id for packet in packets if packet.boot_id is not None), None)
        if session is None and boot_id is None:
            return
        # Newest first: an upload held back over a reboot belongs to an earlier boot.
        for boot in [self._current, *reversed(self._boots)]:
            if boot.session is None and boot.boot_id is None:
                boot.session, boot.boot_id = session, boot_id
            if is_same_boot(boot.session or "", boot.boot_id, session or "", boot_id):
                if boot.boot_id is None:
                    boot.boot_id = boot_id
                self._current = boot
                return
        self._current = _CapturedBoot(session=session, boot_id=boot_id, sample_index_shift=None)
        self._boots.append(self._current)

    def note_written_until(self, end_index: int) -> None:
        self._current.written_end_index = end_index

    def restart_with_current_boot(self) -> None:
        """Nothing written so far counts, and the current boot now comes first.

        For a capture that began on a rebooted node's wrong clock, when audio
        held back from before that reboot arrives after it.
        """
        self._boots = [self._current, *(boot for boot in self._boots if boot is not self._current)]
        for boot in self._boots:
            boot.sample_index_shift = boot.written_end_index = None

    def place_after_reboot(
        self,
        packet: CapturedFrameTiming,
        *,
        index_by_time: int,
        node_sample_index: int | None,
        window: range,
    ) -> int | None:
        """Capture sample index for the packet's first sample; None = its time is not possible here."""
        boot = self._current
        if node_sample_index is None:
            index_by_count = boot.written_end_index
        elif boot.sample_index_shift is None:
            index_by_count = None
        else:
            index_by_count = node_sample_index + boot.sample_index_shift
        # Receipt time jitters with the network: good for a first placement, not to correct a count.
        counts_only = packet.start_time_is_packet_time is False and node_sample_index is not None
        snap_tolerance = max(1, packet.sample_count // 2)
        if index_by_count is not None and (counts_only or abs(index_by_time - index_by_count) < snap_tolerance):
            index = index_by_count
        else:
            index = index_by_time
        if index not in window or index < self._end_of_earlier_boots():
            return None
        if node_sample_index is not None:
            boot.sample_index_shift = index - node_sample_index
        boot.written_end_index = max(boot.written_end_index or index, index + packet.sample_count)
        return index

    def _end_of_earlier_boots(self) -> int:
        """A boot cannot have recorded anything before the boot ahead of it stopped."""
        earlier = self._boots[: next(i for i, boot in enumerate(self._boots) if boot is self._current)]
        return max((boot.written_end_index for boot in earlier if boot.written_end_index is not None), default=0)
