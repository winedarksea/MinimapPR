"""Writes the tetra bundle plus one point node per aligned phone.

The only module that knows the bundle's file format
(``docs/field_mode_progress/bundle_format_v2.md``): ``_phone_frame_timing_table``
and ``_phone_manifest_entry`` give each key the meaning the live writer gives it.
The original members are copied byte for byte.
"""

from __future__ import annotations

import io
import json
import os
import wave
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.api.rust_localization_solve_contract import SensorPositionSource
from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable, frame_timing_bundle_path
from minimappr.calibration.ground_truth_events import (
    GROUND_TRUTH_SCHEMA_VERSION,
    UNKNOWN_LABEL_CATEGORY,
    site_frame_from_manifest,
    validate_ground_truth_payload,
)
from minimappr.calibration.node_audio_loss_record import audio_losses_manifest_fields
from minimappr.calibration.phone_alignment.alignment_config import PhoneAlignmentConfig
from minimappr.calibration.phone_alignment.clock_position_solve import PhoneSolution
from minimappr.calibration.phone_alignment.phone_audio_on_gps_time import PhoneAudioOnGpsTime, phone_audio_on_gps_time
from minimappr.calibration.phone_alignment.session_alignment import SessionAlignment
from minimappr.calibration.phone_alignment.tetra_receivers import TetraBundleError
from minimappr.config import Settings
from minimappr.core.capture_completeness import CaptureAudioLosses
from minimappr.core.captured_packet_timing import CapturedFrameTiming
from minimappr.models import NodeType, TimeQuality
from minimappr.recording_store.raw_store_layout import node_audio_relative_path

NANOSECONDS_PER_SECOND = 1_000_000_000
_PCM16_FULL_SCALE = 32_767.0
SWEEP_LABEL = "calibration_sweep"
SWEEP_LABEL_CATEGORY = UNKNOWN_LABEL_CATEGORY  # the server has no category of its own for it


@dataclass(frozen=True, slots=True)
class MergedBundleSummary:
    path: Path
    merged_phone_ids: tuple[str, ...]
    omitted_phones: dict[str, str]
    ground_truth_event_count: int


def time_quality_for_clock_std(clock_std_s: float) -> TimeQuality:
    """The best clock class that does not promise more than the fit does.

    Readers that ignore ``predicted_clock_error_ns`` weight a phone by its class:
    rounding up to a better one would overstate its timing.
    """
    by_class = Settings().localization_clock_class_uncertainty_seconds
    adequate = [(std_s, name) for name, std_s in by_class.items() if std_s >= clock_std_s]
    return TimeQuality(min(adequate)[1]) if adequate else TimeQuality.FREE_RUNNING


def _phone_frame_timing_table(
    node_id: str, audio: PhoneAudioOnGpsTime, grid_start_ns: int
) -> NodeFrameTimingTable:
    # One class for the whole recording, its worst: a change of class means a change of clock.
    time_quality = time_quality_for_clock_std(max(audio.frame_clock_std_s, default=0.0))
    frames = tuple(
        CapturedFrameTiming(
            sample_offset=first,
            sample_count=audio.frame_samples,
            start_time_ns=grid_start_ns + round(first * NANOSECONDS_PER_SECOND / audio.sample_rate_hz),
            time_quality=time_quality.value,
            # Numbered by grid position, so a hole in the audio is a hole in the sequence.
            sequence=first // audio.frame_samples,
            # Boot and holdover stay null: a phone has neither. This is the fit's error.
            predicted_clock_error_ns=round(clock_std_s * NANOSECONDS_PER_SECOND),
            start_time_is_packet_time=True,
        )
        for first, clock_std_s in zip(audio.frame_first_samples, audio.frame_clock_std_s)
    )
    return NodeFrameTimingTable(node_id=node_id, sample_rate_hz=audio.sample_rate_hz, frames=frames)


def _position_source(alignment: SessionAlignment, solution: PhoneSolution) -> SensorPositionSource:
    if alignment.phones[solution.node_id].placement.source == "taped":
        return SensorPositionSource.OPERATOR_OVERRIDE
    if {"x", "y"} & set(solution.prior_only_axes):
        return SensorPositionSource.REPORTED_GPS
    return SensorPositionSource.STATIONARY_ESTIMATE


def _phone_manifest_entry(
    alignment: SessionAlignment, solution: PhoneSolution, audio: PhoneAudioOnGpsTime, grid_start_ns: int, frame: Any
) -> dict[str, Any]:
    node_id = solution.node_id
    position_m = [float(axis) for axis in solution.position_m]
    geo = frame.local_to_geo(tuple(position_m))
    clock = solution.clock
    return {
        "node_id": node_id,
        "node_type": NodeType.POINT.value,
        "audio_file": node_audio_relative_path(node_id),
        "frame_timing_file": frame_timing_bundle_path(node_id),
        "sample_rate_hz": audio.sample_rate_hz,
        "audio_start_time_ns": grid_start_ns,
        "channel_sensor_ids": [f"{node_id}:ch0"],
        "position_geo": {"lat": geo.lat, "lon": geo.lon, "alt_m": geo.alt_m},
        "position_m": position_m,
        "position_source": _position_source(alignment, solution).value,
        "position_std_m": solution.position_std_m,
        "body_to_world_quaternion_wxyz": None,
        "mount_height": None,
        "sensor_offsets_m": [[0.0, 0.0, 0.0]],
        "effective_sensor_offsets_m": [[0.0, 0.0, 0.0]],
        "orientation": {},
        "orientation_source": None,  # no orientation is stored
        "audio_losses": audio_losses_manifest_fields(
            CaptureAudioLosses(samples_not_placed=audio.untimed_capture_samples)
        ),
        "sync_diag": {},
        "phone_alignment": {
            "clock_std_s": solution.clock_std_s,
            "fitted_clock_std_s": solution.fitted_clock_std_s,
            "clock_is_checked": solution.clock_is_checked,
            "rate_offset_ppm": solution.rate_offset_ppm,
            "rate_offset_std_ppm": solution.rate_offset_std_ppm,
            "clock_offset_s_by_segment": {str(key): value for key, value in clock.offset_s_by_segment.items()},
            "position_covariance_m2": solution.position_covariance_m2.tolist(),
            "position_prior": alignment.phones[node_id].placement.source,
            "resampled_from_hz": clock.sample_rate_hz,
        },
    }


def _sweep_events(
    alignment: SessionAlignment, merged: set[str], window_ns: tuple[int, int], phones_as_reference: bool
) -> list[dict[str, Any]]:
    """Every timed sweep as ground truth, at the emitting phone.

    A taped position is used as taped: the solved one leans on the very arrivals
    a replay will be scored on. Where the sweeps disagree with the tape, its
    stated accuracy grows by the difference. Phones outside the bundle leave no
    truth either: their clock is not known.
    """
    events = []
    for (phone_id, emission_index), play_s in sorted(alignment.solution.play_time_s.items()):
        if phone_id not in merged:
            continue
        phone = alignment.phones[phone_id]
        solution = alignment.solution.phones[phone_id]
        taped = phone.placement.source == "taped"
        position = phone.placement.position_m if taped else solution.position_m
        position_std = (
            max(float(phone.placement.std_m[0]), float(np.max(np.abs(solution.position_m - position))))
            if taped
            else solution.position_std_any_axis_m
        )
        speaker = alignment.priors.phones[phone_id]
        start_ns = alignment.reference_time_ns + round(play_s * NANOSECONDS_PER_SECOND)
        end_ns = start_ns + round(phone.run.sweep.duration_s * NANOSECONDS_PER_SECOND)
        if start_ns < window_ns[0] or end_ns > window_ns[1]:
            continue
        event: dict[str, Any] = {
            "event_id": f"sweep-{phone_id}-{emission_index}",
            "label": SWEEP_LABEL,
            "label_category": SWEEP_LABEL_CATEGORY,
            "source": "phone_sweep",
            "geometry": {
                "type": "static",
                "position_m": [float(axis) for axis in position + speaker.speaker_offset_m],
                "position_std_m": float(np.hypot(position_std, float(np.max(speaker.speaker_offset_std_m)))),
            },
            "start_ns": start_ns,
            "end_ns": end_ns,
            "emitted_by_node_id": phone_id,
            "emission_time_std_s": alignment.solution.play_time_std_s[(phone_id, emission_index)],
            "notes": "phone sweep timed through the phone's own recording; position "
            + ("taped" if taped else "solved from the sweeps, not measured"),
        }
        if phones_as_reference:
            event["source_node_id"] = phone_id
        events.append(event)
    return events


def _mono_wav(audio: PhoneAudioOnGpsTime) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(audio.sample_rate_hz)
        out.writeframes((np.clip(audio.samples, -1.0, 1.0) * _PCM16_FULL_SCALE).round().astype("<i2").tobytes())
    return buffer.getvalue()


def _member_content(source: zipfile.ZipFile, name: str) -> bytes:
    try:
        return source.read(name)
    except (zipfile.BadZipFile, zlib.error) as exc:
        raise TetraBundleError(f"{source.filename}: {name} is damaged, so no merged bundle can be written ({exc})") from exc


def write_merged_bundle(
    bundle: CalibrationBundle,
    alignment: SessionAlignment,
    output_path: Path,
    config: PhoneAlignmentConfig,
    *,
    phones_as_reference: bool = False,
) -> MergedBundleSummary:
    """``phones_as_reference`` makes replay leave the phones out (tetras alone, same truth)."""
    output_path = Path(output_path)
    if output_path.resolve() == Path(bundle.zip_path).resolve():
        raise ValueError("the merged bundle must not replace the tetra bundle")
    frame = site_frame_from_manifest(bundle.manifest)
    window = bundle.manifest["time_window"]
    window_ns = (int(window["start_ns"]), int(window["end_ns"]))
    rate = Counter(node.sample_rate_hz for node in alignment.nodes if node.carries_gps_time).most_common(1)[0][0]
    grid_samples = int((window_ns[1] - window_ns[0]) * rate // NANOSECONDS_PER_SECOND)
    entries: list[dict[str, Any]] = []
    members: dict[str, bytes] = {}
    omitted = dict(alignment.unaligned_reason_by_phone)
    for node_id, solution in alignment.solution.phones.items():
        if not solution.clock_is_determined:
            omitted[node_id] = solution.undetermined[0]
            continue
        audio = phone_audio_on_gps_time(
            alignment.phones[node_id],
            solution.clock,
            grid_start_s=(window_ns[0] - alignment.reference_time_ns) / NANOSECONDS_PER_SECOND,
            grid_samples=grid_samples,
            sample_rate_hz=rate,
            config=config.merged_bundle,
            recording_config=config.recording,
        )
        if not audio.frame_first_samples:
            omitted[node_id] = "none of its recording lies inside the bundle's time window"
            continue
        table = _phone_frame_timing_table(node_id, audio, window_ns[0])
        entry = _phone_manifest_entry(alignment, solution, audio, window_ns[0], frame)
        entries.append(entry)
        members[entry["audio_file"]] = _mono_wav(audio)
        members[entry["frame_timing_file"]] = json.dumps(table.to_json_payload()).encode()
    merged_ids = {entry["node_id"] for entry in entries}
    manifest = dict(bundle.manifest)
    manifest["nodes"] = [*bundle.manifest["nodes"], *entries]
    events = [*bundle.events, *_sweep_events(alignment, merged_ids, window_ns, phones_as_reference)]
    ground_truth = {"schema_version": GROUND_TRUTH_SCHEMA_VERSION, "events": events}
    validate_ground_truth_payload(ground_truth)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(f".{output_path.name}.partial")
    try:
        with zipfile.ZipFile(bundle.zip_path) as source, zipfile.ZipFile(partial_path, "w", zipfile.ZIP_DEFLATED) as out:
            for name in source.namelist():
                if name not in ("manifest.json", "ground_truth.json"):
                    out.writestr(name, _member_content(source, name))
            out.writestr("manifest.json", json.dumps(manifest, indent=2))
            out.writestr("ground_truth.json", json.dumps(ground_truth, indent=2))
            for name, content in members.items():
                out.writestr(name, content)
        os.replace(partial_path, output_path)
    finally:
        partial_path.unlink(missing_ok=True)
    return MergedBundleSummary(output_path, tuple(sorted(merged_ids)), omitted, len(events))
