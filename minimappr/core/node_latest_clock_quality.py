"""Each node's most recently reported clock quality."""

from __future__ import annotations

from minimappr.models import TimeQuality


class NodeLatestClockQuality:
    def __init__(self) -> None:
        # node id -> (boot session, frame sequence, quality)
        self._latest: dict[str, tuple[str, int | None, TimeQuality]] = {}

    def record(
        self, node_id: str, *, boot_session: str, frame_sequence: int | None, time_quality: TimeQuality
    ) -> None:
        previous = self._latest.get(node_id)
        if previous is not None and boot_session and frame_sequence is not None:
            previous_boot_session, previous_sequence, _ = previous
            if (
                boot_session == previous_boot_session
                and previous_sequence is not None
                and frame_sequence < previous_sequence
            ):
                # A late frame describes the clock as it was. Without a boot
                # session a lower sequence may be a reboot, so that one counts.
                return
        self._latest[node_id] = (boot_session, frame_sequence, time_quality)

    def get(self, node_id: str) -> TimeQuality | None:
        latest = self._latest.get(node_id)
        return None if latest is None else latest[2]

    def forget(self, node_id: str) -> None:
        self._latest.pop(node_id, None)


__all__ = ["NodeLatestClockQuality"]
