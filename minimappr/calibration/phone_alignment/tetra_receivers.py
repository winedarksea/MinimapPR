"""The bundle's own nodes as timed receivers: audio, GPS time per sample, position, clock error."""

from __future__ import annotations

import wave
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.bundle import CalibrationBundle, load_bundle
from minimappr.calibration.frame_timing import CapturedFrameTiming, NodeFrameTimingTable
from minimappr.calibration.ground_truth_events import site_frame_from_manifest
from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.silent_channels import silent_channel_indices
from minimappr.config import Settings
from minimappr.models import TimeQuality

NANOSECONDS_PER_SECOND = 1_000_000_000


class TetraBundleError(ValueError):
    """The tetra bundle, or one node in it, cannot be read; the message says why."""


@dataclass(frozen=True, slots=True)
class BundleReceiver:
    """One bundle node. Times are seconds after the session reference time.

    Only frames whose packet time is good enough to carry GPS time are listed;
    the rest of the audio counts as unheard.
    """

    node_id: str
    audio: NDArray[np.float32]  # (channels, samples), silent ones left out
    silent_channels: tuple[int, ...]  # of the recording: dead microphones
    sample_rate_hz: int
    frame_first_samples: NDArray[np.int64]
    frame_sample_counts: NDArray[np.int64]
    frame_start_seconds: NDArray[np.float64]
    # Which boot of the node sent the frame: a restarted clock has a new error.
    frame_segments: NDArray[np.int64]
    clock_std_seconds_by_segment: Mapping[int, float]
    stated_clock: str  # what the node said about its clock, for the operator
    receipt_timed_seconds: float  # left out: timed by the server's receipt
    poorly_timed_seconds: float  # left out: the node's own clock was too uncertain
    position_m: NDArray[np.float64]
    position_std_m: float
    position_std_was_stated: bool
    sensor_offsets_m: NDArray[np.float64]  # of the channels in ``audio``
    orientation: Mapping[str, float]

    @property
    def carries_gps_time(self) -> bool:
        return self.frame_first_samples.shape[0] > 0

    @property
    def reboot_count(self) -> int:
        return max(len(self.clock_std_seconds_by_segment) - 1, 0)

    def frame_at_time(self, seconds: float) -> int | None:
        """The last frame that starts by then; the time may lie in the gap after it."""
        index = int(np.searchsorted(self.frame_start_seconds, seconds, side="right")) - 1
        return index if index >= 0 else None

    def time_at_sample(self, sample: float) -> float | None:
        """Packet time of a sample; None in a gap (no packet vouches for it).

        Uses the frame that holds the sample, so timestamp steps and drift are
        followed instead of averaged away.
        """
        index = int(np.searchsorted(self.frame_first_samples, sample, side="right")) - 1
        if index < 0:
            return None
        offset = sample - self.frame_first_samples[index]
        # Up to one sample past the last one: arrivals fall between samples.
        if offset > self.frame_sample_counts[index]:
            return None
        return float(self.frame_start_seconds[index] + offset / self.sample_rate_hz)

    def segment_at_sample(self, sample: float) -> int:
        """Boot that recorded a sample ``time_at_sample`` can time."""
        return int(self.frame_segments[int(np.searchsorted(self.frame_first_samples, sample, side="right")) - 1])


def load_tetra_bundle(path: Path) -> CalibrationBundle:
    """``load_bundle``, with every way a file can be no usable bundle as one error."""
    try:
        bundle = load_bundle(path)
        int(bundle.manifest["time_window"]["start_ns"]), int(bundle.manifest["time_window"]["end_ns"])
        site_frame_from_manifest(bundle.manifest)
        [node["node_id"] for node in bundle.manifest["nodes"]]
    except zipfile.BadZipFile as exc:
        raise TetraBundleError(f"{path}: not a readable zip file ({exc})") from exc
    except (KeyError, TypeError, ValueError, zlib.error) as exc:
        raise TetraBundleError(f"{path}: not a usable calibration bundle ({exc})") from exc
    return bundle


def _frame_clock_std_seconds(frame: CapturedFrameTiming, settings: Settings) -> float:
    """The node's own estimate where it gives one, else its clock class on the server's scale."""
    by_class = settings.localization_clock_class_uncertainty_seconds
    if frame.predicted_clock_error_ns is not None:
        # No estimate makes a clock better than a locked one.
        return max(frame.predicted_clock_error_ns / NANOSECONDS_PER_SECOND, by_class[TimeQuality.GPS_LOCKED.value])
    return float(by_class.get(frame.time_quality, settings.localization_clock_unknown_uncertainty_seconds))


def _boot_indices(frames: Sequence[CapturedFrameTiming]) -> NDArray[np.int64]:
    """0 for the first boot, one more after each change of a reported boot counter or id."""
    indices = np.zeros(len(frames), dtype=np.int64)
    boot = 0
    session: str | None = None
    boot_id: int | None = None
    for position, frame in enumerate(frames):
        session_changed = None not in (session, frame.boot_session) and frame.boot_session != session
        id_changed = None not in (boot_id, frame.boot_id) and frame.boot_id != boot_id
        if session_changed or id_changed:
            boot += 1
            session, boot_id = None, None
        session = frame.boot_session if frame.boot_session is not None else session
        boot_id = frame.boot_id if frame.boot_id is not None else boot_id
        indices[position] = boot
    return indices


def _stated_clock(frames: Sequence[CapturedFrameTiming]) -> str:
    if not frames:
        return "no packet times in the bundle"
    qualities = {frame.time_quality or "unreported" for frame in frames}
    if any(frame.start_time_is_packet_time is False for frame in frames):
        qualities.add("timed by receipt")
    return ", ".join(sorted(qualities))


def _load_receiver(
    bundle: CalibrationBundle, node: Mapping[str, Any], reference_time_ns: int, config: ClockSolveConfig, settings: Settings
) -> BundleReceiver:
    node_id = str(node["node_id"])
    audio, sample_rate_hz = bundle.node_audio(node_id)
    table: NodeFrameTimingTable | None = bundle.node_frame_timing(node_id)
    frames = () if table is None else table.frames
    boots = _boot_indices(frames)
    clock_std_s = np.asarray([_frame_clock_std_seconds(frame, settings) for frame in frames], dtype=np.float64)
    is_packet_time = np.asarray([frame.start_time_is_packet_time is not False for frame in frames], dtype=bool)
    is_used = is_packet_time & (clock_std_s <= config.maximum_reference_clock_std_seconds)
    counts = np.asarray([frame.sample_count for frame in frames], dtype=np.int64)
    # Integer nanoseconds first: seconds since 1970 do not fit a float to the microsecond.
    starts_ns = np.asarray([frame.start_time_ns - reference_time_ns for frame in frames], dtype=np.float64)
    offsets = node.get("effective_sensor_offsets_m") or node.get("sensor_offsets_m") or [[0.0, 0.0, 0.0]] * audio.shape[0]
    if len(offsets) != audio.shape[0]:
        raise TetraBundleError(f"{len(offsets)} microphone offsets for {audio.shape[0]} audio channels")
    silent = silent_channel_indices(audio)
    live = [channel for channel in range(audio.shape[0]) if channel not in silent]
    if not live:
        raise TetraBundleError("every microphone recorded only silence")
    offsets_m = np.asarray(offsets, dtype=np.float64)
    # Arrivals are timed at the centre of the live microphones. How far it lies from the
    # node's own point is known, but not which way until the heading is checked.
    centre_shift_m = float(np.linalg.norm(offsets_m[live].mean(axis=0) - offsets_m.mean(axis=0)))
    stated_std = node.get("position_std_m")
    assumed_std = (
        config.unstated_operator_position_std_m
        if node.get("position_source") == "operator_override"
        else config.unstated_node_position_std_m
    )
    return BundleReceiver(
        node_id=node_id,
        audio=audio[live] if silent else audio,
        silent_channels=tuple(silent),
        sample_rate_hz=sample_rate_hz,
        frame_first_samples=np.asarray([frame.sample_offset for frame in frames], dtype=np.int64)[is_used],
        frame_sample_counts=counts[is_used],
        frame_start_seconds=starts_ns[is_used] / NANOSECONDS_PER_SECOND,
        frame_segments=boots[is_used],
        clock_std_seconds_by_segment={
            int(boot): float(clock_std_s[is_used & (boots == boot)].max()) for boot in np.unique(boots[is_used])
        },
        stated_clock=_stated_clock(frames),
        receipt_timed_seconds=float(counts[~is_packet_time].sum() / sample_rate_hz),
        poorly_timed_seconds=float(counts[is_packet_time & ~is_used].sum() / sample_rate_hz),
        position_m=np.asarray(node["position_m"], dtype=np.float64),
        position_std_m=float(np.hypot(assumed_std if stated_std is None else stated_std, centre_shift_m)),
        position_std_was_stated=stated_std is not None,
        sensor_offsets_m=offsets_m[live],
        orientation=dict(node.get("orientation") or {}),
    )


def load_bundle_receivers(
    bundle: CalibrationBundle, *, reference_time_ns: int, config: ClockSolveConfig
) -> tuple[list[BundleReceiver], dict[str, str]]:
    """(usable nodes, reason per node left out)."""
    settings = Settings()
    receivers: list[BundleReceiver] = []
    reasons: dict[str, str] = {}
    for node in bundle.manifest["nodes"]:
        node_id = str(node["node_id"])
        if node.get("position_m") is None:
            reasons[node_id] = "no position in the bundle"
            continue
        try:
            receivers.append(_load_receiver(bundle, node, reference_time_ns, config, settings))
        except (KeyError, TypeError, ValueError, EOFError, wave.Error, zipfile.BadZipFile, zlib.error) as exc:
            reasons[node_id] = f"its audio or frame timing cannot be read ({exc})"
    return receivers, reasons
