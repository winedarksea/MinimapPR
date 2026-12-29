"""Calibration bundle -> the firmware binary uploads each node sent.

Each entry of a node's frame timing table (``calibration/frame_timing.py``)
becomes one firmware frame carrying that frame's own packet timestamp,
``time_quality`` and sequence number; frames are grouped into uploads of
``frames_per_upload``. A timestamp step recorded inside one upload is therefore
replayed inside one upload, which a flat one-timestamp-per-upload replay would
erase. The boot and GPS holdover report recorded with a frame go back into its
binary sections; an upload never spans a reboot, since its header names one
boot. Encoding is ``minimappr/sim/binary_ingest_encoder.py``.

Bundles that predate frame timing tables replay as evenly cut frames on the
WAV's flat timeline (``uniform_frame_timing_table``); the caller states the
frame size and the clock class to send, since such a bundle records neither.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable, uniform_frame_timing_table
from minimappr.core.audio_loss_stream import is_same_boot
from minimappr.core.captured_packet_timing import CapturedFrameTiming, ReportedClockHoldover
from minimappr.core.node_boot_session import boot_count_from_boot_session
from minimappr.core.reported_position_fix import UNTRUSTED_FALLBACK_POSITION_SOURCE
from minimappr.models import GeoPoint, NodeType, TimeQuality
from minimappr.api.rust_localization_solve_contract import SensorPositionSource
from minimappr.api.binary_ingest_sections import PCM24_BITS_PER_SAMPLE, AudioSampleFormat
from minimappr.sim.binary_ingest_encoder import (
    BinaryIngestFrame,
    BinaryIngestNodeHeader,
    encode_binary_ingest_payload,
)
from minimappr.sim.replay_clock import UNUSABLE_PACKET_TIME_NS
from minimappr.sim.replay_node_geometry import (
    recorded_position_fix_section,
    recorded_position_source,
    recorded_sensor_offsets_m,
)


class BundleReplayError(ValueError):
    """The bundle lacks something a faithful replay needs (node type, clock class, matching rate)."""


@dataclass(frozen=True, slots=True)
class ReplayUploadFraming:
    frames_per_upload: int
    # Added to every packet timestamp, e.g. to move a recording made in the
    # past next to the replaying server's clock. Relative timing is untouched.
    packet_time_shift_ns: int = 0
    # Only for a bundle without a frame timing table: firmware frame size to cut its WAV into.
    legacy_frame_samples: int | None = None
    # Sent for frames whose capture reported no clock class (the wire has no "unknown").
    unreported_time_quality: TimeQuality | None = None
    format_version: int = 2

    def __post_init__(self) -> None:
        if self.frames_per_upload <= 0:
            raise ValueError("frames_per_upload must be positive")


@dataclass(frozen=True, slots=True)
class ReplayUpload:
    node_id: str
    first_packet_time_ns: int
    frame_count: int
    payload: bytes


def bundle_node_frame_timing(bundle: CalibrationBundle, node_id: str, framing: ReplayUploadFraming) -> NodeFrameTimingTable:
    """The node's recorded frame timing, or the flat-timeline cut for an older bundle."""
    recorded = bundle.node_frame_timing(node_id)
    if recorded is not None:
        return recorded
    if framing.legacy_frame_samples is None:
        raise BundleReplayError(
            f"node {node_id} has no frame timing table; set ReplayUploadFraming.legacy_frame_samples to replay it"
        )
    channels_first, sample_rate_hz = bundle.node_audio(node_id)
    return uniform_frame_timing_table(
        node_id,
        sample_rate_hz=sample_rate_hz,
        total_samples=int(channels_first.shape[1]),
        audio_start_time_ns=int(bundle.node_manifest(node_id).get("audio_start_time_ns") or 0),
        frame_samples=framing.legacy_frame_samples,
    )


def bundle_node_header(bundle: CalibrationBundle, node_id: str, *, node_type: NodeType | None = None) -> BinaryIngestNodeHeader:
    """Node header from the bundle manifest.

    Only a node the live server placed by its own GPS claims a GPS fix. One
    placed by an override or a settled estimate is placed the same way again
    (``replay_app_recorded_nodes.py``), and one without a trusted position stays
    without. A bundle that does not record the source is sent as a GPS fix, the
    only way an upload alone can place a node.
    """
    node = bundle.node_manifest(node_id)
    resolved_node_type = node_type
    if resolved_node_type is None and node.get("node_type"):
        resolved_node_type = NodeType(node["node_type"])
    if resolved_node_type is None:
        raise BundleReplayError(f"node {node_id} has no node_type in the bundle manifest; pass node_type")
    channel_count = len(node["channel_sensor_ids"])
    sensor_offsets_m = recorded_sensor_offsets_m(node)
    if len(sensor_offsets_m) != channel_count:
        raise BundleReplayError(
            f"node {node_id}: {len(sensor_offsets_m)} sensor offsets for {channel_count} audio channels"
        )
    position_geo = node.get("position_geo")
    header = BinaryIngestNodeHeader(
        node_id=node_id,
        node_type=resolved_node_type,
        sensor_offsets_m=sensor_offsets_m,
        position_geo=GeoPoint(**position_geo) if position_geo else None,
    )
    placed_by_own_gps = recorded_position_source(node) in (None, SensorPositionSource.REPORTED_GPS)
    # The default 3D fix keeps the recorded altitude, which already is the one the solve used.
    return header if placed_by_own_gps else replace(header, position_source=UNTRUSTED_FALLBACK_POSITION_SOURCE)


def _wire_time_quality(recorded: str | None, framing: ReplayUploadFraming, node_id: str) -> TimeQuality:
    if recorded is None:
        if framing.unreported_time_quality is None:
            raise BundleReplayError(
                f"node {node_id}: frames with no recorded clock class; state it as unreported_time_quality, "
                "in the call or under runtime in the bundle's expectations.json"
            )
        return framing.unreported_time_quality
    quality = TimeQuality(recorded)
    # Legacy spelling; the server reads it as ntp_disciplined and the wire has no code for it.
    return TimeQuality.NTP_DISCIPLINED if quality is TimeQuality.NTP_SYNC else quality


# Firmware wire mode 2 (packed pcm24le, no gain shift, no dither): what a node
# with a 24-bit receiver sends. Sections need MMB3 format version 3.
PCM24_WIRE_AUDIO_SAMPLE_FORMAT = AudioSampleFormat(bits_per_sample=PCM24_BITS_PER_SAMPLE, gain_shift_bits=0, flags=0)
# Every per-frame section (sample format, holdover, boot id, position fix) needs MMB3.
SECTIONS_MIN_WIRE_FORMAT_VERSION = 3


def bundle_node_wire_sample_format(bundle: CalibrationBundle, node_id: str) -> AudioSampleFormat | None:
    """``None`` = legacy pcm16 (no section); a 24-bit bundle node replays as wire mode 2."""
    bits_per_sample = bundle.node_manifest(node_id).get("audio_bits_per_sample")
    if bits_per_sample is None or int(bits_per_sample) == 16:
        return None
    if int(bits_per_sample) == PCM24_BITS_PER_SAMPLE:
        return PCM24_WIRE_AUDIO_SAMPLE_FORMAT
    raise BundleReplayError(f"node {node_id}: no wire format for {bits_per_sample}-bit audio")


def _reported_holdover(entry: CapturedFrameTiming) -> ReportedClockHoldover:
    return ReportedClockHoldover(entry.holdover_active, entry.holdover_age_ms, entry.predicted_clock_error_ns)


def _starts_new_boot(entry: CapturedFrameTiming, previous: CapturedFrameTiming | None) -> bool:
    return previous is not None and not is_same_boot(
        previous.boot_session or "", previous.boot_id, entry.boot_session or "", entry.boot_id
    )


def _boots(frames: Iterable[CapturedFrameTiming]) -> list[list[CapturedFrameTiming]]:
    """Consecutive frames of one run of the firmware (one boot when none is recorded)."""
    boots: list[list[CapturedFrameTiming]] = []
    previous: CapturedFrameTiming | None = None
    for entry in frames:
        if previous is None or _starts_new_boot(entry, previous):
            boots.append([])
        boots[-1].append(entry)
        previous = entry
    return boots


def bundle_node_frames(bundle: CalibrationBundle, node_id: str, framing: ReplayUploadFraming) -> list[BinaryIngestFrame]:
    """One firmware frame per timing-table entry, with that entry's own timing."""
    channels_first, sample_rate_hz = bundle.node_audio(node_id)
    wire_sample_format = bundle_node_wire_sample_format(bundle, node_id)
    table = bundle_node_frame_timing(bundle, node_id, framing)
    if table.sample_rate_hz != sample_rate_hz:
        raise BundleReplayError(
            f"node {node_id}: frame timing says {table.sample_rate_hz} Hz, audio is {sample_rate_hz} Hz"
        )
    total_samples = int(channels_first.shape[1])
    frames: list[BinaryIngestFrame] = []
    previous_sequence = 0
    for boot_index, boot in enumerate(_boots(table.frames)):
        # Firmware counts samples from its start; the WAV offset would hide the restart.
        boot_first_sample = boot[0].sample_offset if boot_index > 0 else 0
        for entry in boot:
            if entry.sample_offset < 0 or entry.sample_offset + entry.sample_count > total_samples:
                raise BundleReplayError(f"node {node_id}: frame at sample {entry.sample_offset} lies outside its audio")
            sequence = previous_sequence + 1 if entry.sequence is None else entry.sequence
            previous_sequence = sequence
            frames.append(
                BinaryIngestFrame(
                    channels_first_samples=np.asarray(
                        channels_first[:, entry.sample_offset : entry.sample_offset + entry.sample_count]
                    ),
                    start_time_ns=(
                        UNUSABLE_PACKET_TIME_NS
                        if entry.start_time_is_packet_time is False
                        else entry.start_time_ns + framing.packet_time_shift_ns
                    ),
                    sample_rate_hz=sample_rate_hz,
                    start_sample_index=entry.sample_offset - boot_first_sample,
                    sequence=sequence,
                    time_quality=_wire_time_quality(entry.time_quality, framing, node_id),
                    audio_sample_format=wire_sample_format,
                    clock_holdover=_reported_holdover(entry),
                    boot_id=entry.boot_id,
                )
            )
    return frames


def _needs_sections(frame: BinaryIngestFrame) -> bool:
    return (
        frame.audio_sample_format is not None
        or frame.reported_position_fix is not None
        or frame.clock_holdover.active is not None
        or frame.boot_id is not None
    )


def bundle_node_uploads(
    bundle: CalibrationBundle,
    node_id: str,
    framing: ReplayUploadFraming,
    *,
    node_type: NodeType | None = None,
) -> list[ReplayUpload]:
    header = bundle_node_header(bundle, node_id, node_type=node_type)
    position_fix = recorded_position_fix_section(bundle.node_manifest(node_id))
    remaining_frames = iter(bundle_node_frames(bundle, node_id, framing))
    uploads: list[ReplayUpload] = []
    for boot in _boots(bundle_node_frame_timing(bundle, node_id, framing).frames):
        boot_count = boot_count_from_boot_session(boot[0].boot_session)
        boot_header = header if boot_count is None else replace(header, boot_count=boot_count)
        for first_frame_index in range(0, len(boot), framing.frames_per_upload):
            entries = boot[first_frame_index : first_frame_index + framing.frames_per_upload]
            upload_frames = [next(remaining_frames) for _ in entries]
            # As the firmware: once per upload, on its first frame.
            upload_frames[0] = replace(upload_frames[0], reported_position_fix=position_fix)
            format_version = framing.format_version
            if any(_needs_sections(frame) for frame in upload_frames):
                format_version = max(format_version, SECTIONS_MIN_WIRE_FORMAT_VERSION)
            uploads.append(
                ReplayUpload(
                    node_id=node_id,
                    # The recorded time also where the frame itself carries an unusable one.
                    first_packet_time_ns=entries[0].start_time_ns + framing.packet_time_shift_ns,
                    frame_count=len(upload_frames),
                    payload=encode_binary_ingest_payload(boot_header, upload_frames, format_version=format_version),
                )
            )
    return uploads


def bundle_uploads_by_node(
    bundle: CalibrationBundle,
    framing: ReplayUploadFraming,
    *,
    node_ids: Iterable[str] | None = None,
    node_type_by_node_id: Mapping[str, NodeType] | None = None,
) -> dict[str, list[ReplayUpload]]:
    """Uploads for every bundle node (or ``node_ids``), keyed by node id."""
    selected_node_ids = list(node_ids) if node_ids is not None else [node["node_id"] for node in bundle.manifest["nodes"]]
    node_types = node_type_by_node_id or {}
    return {
        node_id: bundle_node_uploads(bundle, node_id, framing, node_type=node_types.get(node_id))
        for node_id in selected_node_ids
    }


def earliest_packet_time_ns(bundle: CalibrationBundle, framing: ReplayUploadFraming) -> int:
    """First recorded packet timestamp over all nodes (before ``packet_time_shift_ns``)."""
    first_frame_times_ns = [
        table.frames[0].start_time_ns
        for table in (bundle_node_frame_timing(bundle, node["node_id"], framing) for node in bundle.manifest["nodes"])
        if table.frames
    ]
    if not first_frame_times_ns:
        raise BundleReplayError("bundle has no frames to replay")
    return min(first_frame_times_ns)
