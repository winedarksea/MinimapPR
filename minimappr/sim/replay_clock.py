"""Packet time, clock state and receipt time of each re-cut replay frame.

A replay must reach the clock-trust decision the live capture reached
(``core/cross_node_timing_trust.py``): a FREE_RUNNING node is untrusted across
nodes when its packet time is more than the trust limit from server receipt.
Replay runs hours or months after the capture, so the server wall clock cannot
be the receipt time. The bundle's WAV timeline can: a capture extracts audio
by the buffer timeline over the server-side capture window, so the WAV time of
a sample is what the server saw it as. Each replay frame therefore carries the
node's recorded packet time (from the bundle's frame timing table) and is
judged against its WAV time as receipt.

Frame timing schema 2 also records the boot and the GPS holdover report. They
go back into the node metadata and timing diagnostics live ingest reads them
from; a null stays absent. A frame the server had timed by receipt
(``start_time_is_packet_time`` false) is sent with an unusable packet time and
its recorded receipt, so live ingest times it by receipt again.

A bundle with no recorded clock class: a simulator bundle's world clocks are
disciplined (``minimappr-sim`` ``DISCIPLINED_TIME_QUALITY``), so it replays as
GPS_LOCKED. A real capture written before the frame timing table existed
(``calibration/bundle.py`` ``node_frame_timing``) says nothing about its
clocks; the operator has to state the class, as ``unreported_time_quality`` in
the call or in the bundle's ``expectations.json`` under ``runtime``.
"""

from __future__ import annotations

import bisect
from typing import Any, NamedTuple

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable
from minimappr.core.captured_packet_timing import CapturedFrameTiming
from minimappr.core.pair_timing_uncertainty import CLOCK_HOLDOVER_DIAGNOSTICS_KEY, HOLDOVER_PREDICTED_ERROR_NS_KEY
from minimappr.core.unusable_packet_time import LARGEST_STORABLE_TIME_NS
from minimappr.models import TimeQuality

NANOSECONDS_PER_SECOND = 1_000_000_000
# Clock class the simulator stamps on every frame (minimappr-sim bundle/packet_timing.rs).
SIMULATOR_TIME_QUALITY = TimeQuality.GPS_LOCKED
# Stands for a packet time the live server could not use: the bundle keeps only
# that it was unusable. Live ingest times such a frame by receipt.
UNUSABLE_PACKET_TIME_NS = LARGEST_STORABLE_TIME_NS + 1
UNREPORTED_TIME_QUALITY_RUNTIME_KEY = "unreported_time_quality"


class UnreportedBundleClockError(ValueError):
    """A real capture records no clock class and nobody named one."""


class ReplayFrameClock(NamedTuple):
    packet_start_time_ns: int
    time_quality: str
    receipt_time_ns: int
    # The recorded packet this frame's first sample came in; None without a table.
    recorded_packet: CapturedFrameTiming | None = None

    @property
    def timed_by_receipt(self) -> bool:
        return self.packet_start_time_ns == UNUSABLE_PACKET_TIME_NS

    @property
    def node_metadata(self) -> dict[str, Any]:
        """Boot session where ``core/node_boot_session.py`` reads it."""
        boot_session = None if self.recorded_packet is None else self.recorded_packet.boot_session
        return {} if boot_session is None else {"boot_count": boot_session}

    @property
    def timing_diagnostics(self) -> dict[str, Any]:
        """Holdover report and boot id as the binary decoder delivers them."""
        packet = self.recorded_packet
        diagnostics: dict[str, Any] = {}
        if packet is None:
            return diagnostics
        if packet.holdover_active is not None:
            holdover = {
                "holdover_active": packet.holdover_active,
                "holdover_age_ms": packet.holdover_age_ms,
                HOLDOVER_PREDICTED_ERROR_NS_KEY: packet.predicted_clock_error_ns,
            }
            diagnostics[CLOCK_HOLDOVER_DIAGNOSTICS_KEY] = {
                name: value for name, value in holdover.items() if value is not None
            }
        if packet.boot_id is not None:
            diagnostics["transport_health"] = {"boot_id": packet.boot_id}
        return diagnostics


def is_simulator_bundle(bundle: CalibrationBundle) -> bool:
    return "simulator" in bundle.manifest


def unreported_clock_class(bundle: CalibrationBundle, explicit: TimeQuality | None) -> TimeQuality | None:
    """Class for frames that record none: the caller's, else the one the operator
    wrote in the bundle's expectations, else a simulator's, else unknown (None)."""
    if explicit is not None:
        return explicit
    runtime = (bundle.expectations or {}).get("runtime") or {}
    stated = runtime.get(UNREPORTED_TIME_QUALITY_RUNTIME_KEY)
    if stated is not None:
        return TimeQuality(stated)
    return SIMULATOR_TIME_QUALITY if is_simulator_bundle(bundle) else None


def replay_frame_clock(
    *,
    table: NodeFrameTimingTable | None,
    sample_offset: int,
    sample_count: int,
    sample_rate_hz: int,
    wav_time_ns: int,
    unreported_time_quality: TimeQuality | None,
    node_id: str,
) -> ReplayFrameClock:
    """Clock of the replay frame whose first sample is WAV sample ``sample_offset``."""
    packet_start_time_ns = wav_time_ns
    receipt_time_ns = wav_time_ns
    recorded: CapturedFrameTiming | None = None
    if table is not None and table.frames:
        offsets = [frame.sample_offset for frame in table.frames]
        recorded = table.frames[max(0, bisect.bisect_right(offsets, sample_offset) - 1)]
        elapsed_ns = round((sample_offset - recorded.sample_offset) * NANOSECONDS_PER_SECOND / sample_rate_hz)
        packet_start_time_ns = recorded.start_time_ns + elapsed_ns
        if recorded.start_time_is_packet_time is False:
            # Live ingest places such a frame so that it ends at its receipt.
            receipt_time_ns = packet_start_time_ns + sample_count * NANOSECONDS_PER_SECOND // sample_rate_hz
            packet_start_time_ns = UNUSABLE_PACKET_TIME_NS
    recorded_time_quality = None if recorded is None else recorded.time_quality
    if recorded_time_quality is None:
        if unreported_time_quality is None:
            raise UnreportedBundleClockError(
                f"node {node_id}: the bundle records no clock class; state it as unreported_time_quality, "
                "in the call or under runtime in the bundle's expectations.json "
                f"(one of {[quality.value for quality in TimeQuality]})"
            )
        recorded_time_quality = unreported_time_quality.value
    return ReplayFrameClock(packet_start_time_ns, recorded_time_quality, receipt_time_ns, recorded)
