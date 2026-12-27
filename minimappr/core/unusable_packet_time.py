"""Frames whose packet time cannot be stored are timed by their receipt instead.

A node sends its times as unsigned 64-bit nanoseconds; one that took a date before
1970 from a bad NTP reply sends values over 63 bits, while calling its clock
disciplined. SQLite cannot hold them, so everything timed by such a frame
(labels, environment, detections, audio loss records) failed to save.

The audio is good, so the frame is kept. It is marked FREE_RUNNING, and the
caller must keep its node out of cross-node timing: receipt time is no TDOA time.
"""

from __future__ import annotations

import logging

from minimappr.models import AudioFrameIn, IngestFrameRequest, TimeQuality

_logger = logging.getLogger(__name__)

LARGEST_STORABLE_TIME_NS = 2**63 - 1
_NANOSECONDS_PER_SECOND = 1_000_000_000


class UnusablePacketTimes:
    def __init__(self) -> None:
        # Warned about once, until the node sends a usable time again.
        self._affected_node_ids: set[str] = set()

    def timed_by_receipt(self, request: IngestFrameRequest, received_ns: int) -> IngestFrameRequest | None:
        """The request with usable times, or None if its own are."""
        node_id = request.node.id
        if not _has_unusable_time(request):
            if node_id in self._affected_node_ids:
                self._affected_node_ids.discard(node_id)
                _logger.info("Node %s sends usable packet times again", node_id)
            return None
        frame = request.frame
        if node_id not in self._affected_node_ids:
            self._affected_node_ids.add(node_id)
            _logger.warning(
                "Node %s sent an unusable packet time (%d ns, clock reported as %s); "
                "timing its audio by receipt, without cross-node localization, until its clock is right",
                node_id,
                frame.start_time_ns,
                frame.time_quality.value,
            )
        environment = request.environment
        if environment is not None:
            environment = environment.model_copy(update={"timestamp_ns": received_ns})
        return request.model_copy(update={"frame": _received_at(frame, received_ns), "environment": environment})


def _has_unusable_time(request: IngestFrameRequest) -> bool:
    frame = request.frame
    environment_ns = None if request.environment is None else request.environment.timestamp_ns
    times_ns = (frame.start_time_ns, frame.utc_end_ns, frame.toa_ns, frame.tor_ns, environment_ns)
    return any(time_ns is not None and time_ns > LARGEST_STORABLE_TIME_NS for time_ns in times_ns)


def _received_at(frame: AudioFrameIn, received_ns: int) -> AudioFrameIn:
    duration_ns = (frame.samples_per_channel or 0) * _NANOSECONDS_PER_SECOND // frame.sample_rate_hz
    start_ns = received_ns - duration_ns
    return frame.model_copy(
        update={
            "start_time_ns": start_ns,
            "utc_start_ns": start_ns,
            "utc_end_ns": received_ns if duration_ns else None,
            "toa_ns": start_ns,
            "tor_ns": None,
            "time_quality": TimeQuality.FREE_RUNNING,
        }
    )
