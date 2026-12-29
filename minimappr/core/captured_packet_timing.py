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

from minimappr.core.audio_loss_stream import boot_id_of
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
    # ``core/node_boot_session.py`` name. A change means the node rebooted, but a
    # power cut restarts the count: ``boot_id`` tells those boots apart.
    boot_session: str | None = None
    # Firmware GPS holdover report. Age and predicted error are None outside
    # holdover: the firmware's zeros there are placeholders, not measurements.
    holdover_active: bool | None = None
    holdover_age_ms: int | None = None
    predicted_clock_error_ns: int | None = None
    # False: ``start_time_ns`` came from server receipt, not the node's clock.
    start_time_is_packet_time: bool | None = None
    # Random per start of the firmware (``transport_health.boot_id``).
    boot_id: int | None = None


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


def reported_boot_id(timing_diagnostics: Mapping[str, Any] | None) -> int | None:
    return _reported_count(boot_id_of(timing_diagnostics))


def captured_frame_timing_from_packet(
    *,
    sample_count: int,
    start_time_ns: int,
    start_time_is_packet_time: bool,
    time_quality: str,
    sequence: int | None,
    boot_session: str | None,
    timing_diagnostics: Mapping[str, Any] | None,
) -> CapturedFrameTiming:
    """One frame the Python ingest path decoded itself."""
    holdover = reported_clock_holdover(timing_diagnostics)
    return CapturedFrameTiming(
        sample_offset=0,
        sample_count=sample_count,
        start_time_ns=start_time_ns,
        time_quality=time_quality,
        sequence=sequence,
        boot_session=boot_session,
        holdover_active=holdover.active,
        holdover_age_ms=holdover.age_ms,
        predicted_clock_error_ns=holdover.predicted_error_ns,
        start_time_is_packet_time=start_time_is_packet_time,
        boot_id=reported_boot_id(timing_diagnostics),
    )


def _packet_field(frame: Mapping[str, Any], name: str, field_type: type, *, nullable: bool = True) -> Any:
    value = frame[name]
    if value is None and nullable:
        return None
    if type(value) is not field_type or (field_type is int and value < 0):
        raise ValueError(f"packet_frames {name}={value!r}")
    return value


def captured_frame_timings_from_sidecar(
    packet_frames: Sequence[Mapping[str, Any]], *, sample_count: int, boot_session: str | None
) -> tuple[CapturedFrameTiming, ...]:
    """``raw_audio_frame.packet_frames`` of one upload; one upload is one boot session.

    Raises KeyError / TypeError / ValueError on a malformed list, also when the
    packets do not follow each other over exactly ``sample_count`` samples.
    """
    timings = tuple(
        CapturedFrameTiming(
            sample_offset=_packet_field(frame, "sample_offset", int, nullable=False),
            sample_count=_packet_field(frame, "sample_count", int, nullable=False),
            start_time_ns=_packet_field(frame, "start_time_ns", int, nullable=False),
            time_quality=_packet_field(frame, "time_quality", str),
            sequence=_packet_field(frame, "sequence", int),
            boot_session=boot_session,
            holdover_active=_packet_field(frame, "holdover_active", bool),
            holdover_age_ms=_packet_field(frame, "holdover_age_ms", int),
            predicted_clock_error_ns=_packet_field(frame, "predicted_clock_error_ns", int),
            start_time_is_packet_time=_packet_field(frame, "start_time_is_packet_time", bool, nullable=False),
            boot_id=_packet_field(frame, "boot_id", int),
        )
        for frame in packet_frames
    )
    next_offset = 0
    for timing in timings:
        if timing.sample_offset != next_offset or timing.sample_count == 0:
            raise ValueError(f"packet_frames have a gap, overlap or empty packet at sample {timing.sample_offset}")
        next_offset += timing.sample_count
    if next_offset != sample_count:
        raise ValueError(f"packet_frames cover {next_offset} of {sample_count} samples")
    return timings
