"""What each captured firmware packet said about time, from either ingest path.

``core/ingest.py`` builds one record per frame it decoded itself; the sidecar
merges an upload's frames into one ``raw_audio_frame`` and lists them in
``packet_frames`` (``raw_audio_frame_packet_timing.rs``). Both reach the
capture session as ``CapturedFrameTiming`` and the calibration bundle through
``calibration/frame_timing.py``. A field the packet did not state is None.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from minimappr.core.pair_timing_uncertainty import (
    CLOCK_HOLDOVER_DIAGNOSTICS_KEY,
    HOLDOVER_PREDICTED_ERROR_NS_KEY,
)


class CapturedFrameTiming(NamedTuple):
    """Packet timing of one captured firmware frame.

    Kept per frame because the stream itself is placed on one sample-index
    timeline: a timestamp step or clock-class change inside an upload is only
    visible here, and calibration replay needs it to reproduce the packets.
    """

    # First sample of the frame relative to the appended chunk, and once
    # extracted relative to the extracted range (bundle WAV sample 0).
    sample_offset: int
    sample_count: int
    start_time_ns: int
    # TimeQuality value as reported with the frame; None when the source did not say.
    time_quality: str | None
    sequence: int | None
    # ``core/node_boot_session.py`` name; a change means the node rebooted.
    boot_session: str | None = None
    # Firmware GPS holdover report. Age and predicted error are None outside
    # holdover: the firmware's zeros there are placeholders, not measurements.
    holdover_active: bool | None = None
    holdover_age_ms: int | None = None
    predicted_clock_error_ns: int | None = None
    # False: ``start_time_ns`` came from server receipt, not the node's clock.
    start_time_is_packet_time: bool | None = None


class ReportedClockHoldover(NamedTuple):
    active: bool | None = None
    age_ms: int | None = None
    predicted_error_ns: int | None = None


def _reported_count(value: Any) -> int | None:
    is_count = isinstance(value, int) and not isinstance(value, bool) and value >= 0
    return value if is_count else None


def reported_clock_holdover(timing_diagnostics: Mapping[str, Any] | None) -> ReportedClockHoldover:
    holdover = (timing_diagnostics or {}).get(CLOCK_HOLDOVER_DIAGNOSTICS_KEY)
    active = holdover.get("holdover_active") if isinstance(holdover, Mapping) else None
    if active is not True:
        return ReportedClockHoldover(active=False if active is False else None)
    return ReportedClockHoldover(
        active=True,
        age_ms=_reported_count(holdover.get("holdover_age_ms")),
        predicted_error_ns=_reported_count(holdover.get(HOLDOVER_PREDICTED_ERROR_NS_KEY)),
    )


def captured_frame_timings_from_sidecar(
    packet_frames: Sequence[Mapping[str, Any]], *, boot_session: str | None
) -> tuple[CapturedFrameTiming, ...]:
    """``raw_audio_frame.packet_frames`` of one upload; one upload is one boot session.

    Raises KeyError / TypeError on a malformed list.
    """
    return tuple(
        CapturedFrameTiming(
            sample_offset=frame["sample_offset"],
            sample_count=frame["sample_count"],
            start_time_ns=frame["start_time_ns"],
            time_quality=frame["time_quality"],
            sequence=frame["sequence"],
            boot_session=boot_session,
            holdover_active=frame["holdover_active"],
            holdover_age_ms=frame["holdover_age_ms"],
            predicted_clock_error_ns=frame["predicted_clock_error_ns"],
            start_time_is_packet_time=frame["start_time_is_packet_time"],
        )
        for frame in packet_frames
    )
