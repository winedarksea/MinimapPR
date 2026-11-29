"""ADM BWF writer: one BW64 file (axml + chna) holding an AmbiX HOA bed plus N
positioned mono objects with time-varying audioBlockFormats.

Built on the EBU `ear` library (ADMBuilder -> generate_ids -> adm_to_xml ->
populate_chna_chunk -> openBw64). `ear` is optional and imported lazily.

Coordinate convention (verified against `ear.fileio.adm.elements.geom.
ObjectPolarPosition` and an `ear` render, Wave 0 probe A): ADM polar azimuth is
anti-clockwise-positive from the front (+30 deg renders to BS.2051 M+030, the
front-left speaker), elevation positive upwards. This is the same frame as the
AmbiX listener frame (+X front, +Y left, +Z up), so listener-frame azimuths are
written unchanged; only wrapping into [-180, 180) is applied.

Timing contract: every object's blocks are quantized to sample boundaries and
made contiguous over [0, programme end) because the EBU renderer expects each
block to end where the next begins. The first block is extended back to t=0,
gaps are covered by holding the preceding block's position, and the last block
is extended to the programme end. Object audio is expected to be silent outside
its observed blocks, so the held positions are inaudible. Overlapping blocks are
rejected rather than reconciled.

ADM AXML stores times as decimals, and k / sample_rate terminates only when k is a
multiple of `decimal_exact_frame_step` (3 frames at 48 kHz). `ear` truncates any
other time, so a block's end lands 1e-28 s past the next block's rtime and the EBU
renderer rejects the file ("overlapping blocks"). Interior block boundaries are
therefore snapped to the nearest decimal-exact frame (< 0.04 ms at 48 kHz, far
below the position crossfade); a block that snaps to zero length is dropped.

Distance: a polar distance below 1.0 widens the source in the BS.2127 renderer
(probe A: 0.5 leaked 11% into a neighbouring speaker), so every block is
written at 1.0 ("far / point source") unless the caller opts in with
`observed_distance_reference_metres`, in which case only blocks whose distance
was actually observed get distance_m / reference (capped at 1.0).
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Sequence

import numpy as np

EAR_INSTALL_HINT = "pip install --no-deps ear==2.1.0 ruamel.yaml multipledispatch"

DISTANCE_POLICY_UNIT = "unit_distance"
DISTANCE_POLICY_OBSERVED_NORMALIZED = "observed_distance_normalized"


class AdmExportDependencyMissingError(RuntimeError):
    """Raised when the optional EBU `ear` package is not importable."""


def import_ear_module(module_name: str) -> ModuleType:
    """Import an `ear` submodule, converting ImportError into an actionable error."""
    try:
        return importlib.import_module(module_name)
    except ImportError as import_error:
        raise AdmExportDependencyMissingError(
            f"ADM export needs the optional EBU 'ear' package ({module_name} not importable). "
            f"Install it without dependencies (a normal install downgrades numpy): {EAR_INSTALL_HINT}"
        ) from import_error


@dataclass(frozen=True)
class AdmBwfWriterConfig:
    """Operational constants for ADM BWF export.

    bits_per_sample: PCM depth of the written file (16, 24 or 32).
    minimum_block_duration_samples: a trajectory block shorter than this after
        sample quantization is rejected (it would vanish or alias in the render).
    jump_position_enabled / interpolation_length_s: each block jumps to its
        position (jumpPosition flag) and crossfades over this length, clamped to
        the block duration. Without the flag the renderer interpolates across the
        whole block, smearing positions.
    observed_distance_reference_metres: None writes distance 1.0 everywhere;
        a value enables distance_m / reference for observed-distance blocks.
    peak_limit: absolute sample ceiling; `ear` clips silently above 1.0, so any
        sample beyond this raises instead.
    write_chunk_frames: frames assembled and encoded per write call; the
        interleaved programme is never materialised in full.
    """

    bits_per_sample: int = 24
    minimum_block_duration_samples: int = 1
    jump_position_enabled: bool = True
    interpolation_length_s: float = 0.010
    observed_distance_reference_metres: float | None = None
    unit_polar_distance: float = 1.0
    peak_limit: float = 1.0
    write_chunk_frames: int = 65536
    hoa_normalization: str = "SN3D"
    programme_name: str = "MinimapPR recording"
    content_name: str = "scene"
    bed_object_name: str = "ambisonic_bed"
    supported_bits_per_sample: tuple[int, ...] = (16, 24, 32)


@dataclass(frozen=True)
class AdmObjectTrajectoryBlock:
    """One constant-position span of an object, in seconds from programme start."""

    start_s: float
    duration_s: float
    azimuth_deg: float
    elevation_deg: float
    distance_m: float
    distance_observed: bool


@dataclass(frozen=True)
class AdmObjectInput:
    """A mono object track and its trajectory.

    trajectory_blocks may be AdmObjectTrajectoryBlock instances or plain tuples
    (start_s, duration_s, az_deg, el_deg, distance_m, distance_observed).
    """

    name: str
    mono_samples: np.ndarray
    trajectory_blocks: Sequence[AdmObjectTrajectoryBlock | tuple]


@dataclass(frozen=True)
class AdmBwfWriteResult:
    """What was written, including which distance policy was applied."""

    output_path: Path
    sample_rate_hz: int
    bits_per_sample: int
    total_frames: int
    channel_count: int
    bed_ambisonic_order: int | None
    bed_track_indices: tuple[int, ...]
    object_track_indices: dict[str, int] = field(default_factory=dict)
    object_block_counts: dict[str, int] = field(default_factory=dict)
    distance_policy: str = DISTANCE_POLICY_UNIT


@dataclass(frozen=True)
class QuantizedTrajectoryBlock:
    """A trajectory block on sample boundaries after contiguity is enforced."""

    start_frame: int
    end_frame: int
    azimuth_deg: float
    elevation_deg: float
    polar_distance: float


def ambisonic_order_from_channel_count(channel_count: int) -> int:
    """Return N for a full-sphere (N+1)^2-channel AmbiX bed (N >= 1)."""
    order = math.isqrt(channel_count) - 1
    if order < 1 or (order + 1) ** 2 != channel_count:
        raise ValueError(
            f"ambisonic bed must have (N+1)^2 channels with N >= 1 (4, 9, 16, ...); got {channel_count}"
        )
    return order


def acn_orders_and_degrees(ambisonic_order: int) -> tuple[list[int], list[int]]:
    """ACN index k -> (order n, degree m) with k = n^2 + n + m (AmbiX channel order)."""
    orders: list[int] = []
    degrees: list[int] = []
    for order in range(ambisonic_order + 1):
        for degree in range(-order, order + 1):
            orders.append(order)
            degrees.append(degree)
    return orders, degrees


def wrap_azimuth_to_adm_range(azimuth_deg: float) -> float:
    """Wrap any azimuth into [-180, 180), the range ADM polar positions accept."""
    return ((float(azimuth_deg) + 180.0) % 360.0) - 180.0


def resolve_polar_distance(block: AdmObjectTrajectoryBlock, config: AdmBwfWriterConfig) -> float:
    """Polar distance to write for one block (see module docstring)."""
    reference = config.observed_distance_reference_metres
    if reference is None or not block.distance_observed:
        return config.unit_polar_distance
    if block.distance_m < 0.0:
        raise ValueError(f"observed distance must be >= 0 m; got {block.distance_m}")
    return min(config.unit_polar_distance, block.distance_m / reference)


def _coerce_trajectory_block(raw_block: AdmObjectTrajectoryBlock | tuple) -> AdmObjectTrajectoryBlock:
    if isinstance(raw_block, AdmObjectTrajectoryBlock):
        return raw_block
    return AdmObjectTrajectoryBlock(*raw_block)


def decimal_exact_frame_step(sample_rate_hz: int) -> int:
    """Smallest frame step k for which every multiple of k / sample_rate is a terminating decimal.

    k / sr terminates iff sr / gcd(k, sr) has no prime factors other than 2 and 5, so the
    step is the sample rate with its factors of 2 and 5 removed (48 kHz -> 3, 44.1 kHz -> 441).
    """
    if sample_rate_hz <= 0:
        raise ValueError(f"sample rate must be positive; got {sample_rate_hz}")
    step = int(sample_rate_hz)
    for decimal_base_factor in (2, 5):
        while step % decimal_base_factor == 0:
            step //= decimal_base_factor
    return step


def snap_frame_to_decimal_exact(frame: int, sample_rate_hz: int, total_frames: int) -> int:
    """Nearest decimal-exact frame to `frame`, clamped to [0, total_frames]."""
    step = decimal_exact_frame_step(sample_rate_hz)
    snapped = int(round(frame / step)) * step
    return max(0, min(snapped, total_frames))


def quantize_trajectory_to_contiguous_blocks(
    object_name: str,
    raw_blocks: Sequence[AdmObjectTrajectoryBlock | tuple],
    sample_rate_hz: int,
    total_frames: int,
    config: AdmBwfWriterConfig,
) -> list[QuantizedTrajectoryBlock]:
    """Quantize blocks to samples and make them contiguous over [0, total_frames)."""
    if not raw_blocks:
        raise ValueError(f"object {object_name!r} has no trajectory blocks")
    blocks = sorted((_coerce_trajectory_block(b) for b in raw_blocks), key=lambda b: b.start_s)

    observed_spans: list[tuple[int, int, AdmObjectTrajectoryBlock]] = []
    for block in blocks:
        if not -90.0 <= block.elevation_deg <= 90.0:
            raise ValueError(f"object {object_name!r}: elevation {block.elevation_deg} outside [-90, 90]")
        start_frame = int(round(block.start_s * sample_rate_hz))
        end_frame = int(round((block.start_s + block.duration_s) * sample_rate_hz))
        if start_frame < 0:
            raise ValueError(f"object {object_name!r}: block starts before 0 s ({block.start_s})")
        if end_frame - start_frame < config.minimum_block_duration_samples:
            raise ValueError(
                f"object {object_name!r}: block at {block.start_s:.6f} s lasts {end_frame - start_frame} "
                f"samples (< {config.minimum_block_duration_samples})"
            )
        if end_frame > total_frames:
            raise ValueError(
                f"object {object_name!r}: block ends at frame {end_frame}, beyond programme end {total_frames}"
            )
        if observed_spans and start_frame < observed_spans[-1][1]:
            raise ValueError(
                f"object {object_name!r}: block at {block.start_s:.6f} s overlaps the previous block"
            )
        observed_spans.append((start_frame, end_frame, block))

    # Interior boundaries on decimal-exact frames (module docstring). The last block still ends
    # at total_frames: if that time truncates, the block only ends early, it cannot overlap.
    covered_starts = [0] + [
        snap_frame_to_decimal_exact(start_frame, sample_rate_hz, total_frames)
        for start_frame, _end_frame, _block in observed_spans[1:]
    ]
    covered_ends = covered_starts[1:] + [total_frames]
    contiguous_blocks: list[QuantizedTrajectoryBlock] = []
    for (_start_frame, _end_frame, block), covered_start, covered_end in zip(
        observed_spans, covered_starts, covered_ends
    ):
        if covered_end <= covered_start:
            # Snapped onto the next block's start: the later block owns that boundary.
            continue
        contiguous_blocks.append(
            QuantizedTrajectoryBlock(
                start_frame=covered_start,
                end_frame=covered_end,
                azimuth_deg=wrap_azimuth_to_adm_range(block.azimuth_deg),
                elevation_deg=float(block.elevation_deg),
                polar_distance=resolve_polar_distance(block, config),
            )
        )
    return contiguous_blocks


def _build_object_block_formats(
    quantized_blocks: Sequence[QuantizedTrajectoryBlock], sample_rate_hz: int, config: AdmBwfWriterConfig
) -> list:
    elements = import_ear_module("ear.fileio.adm.elements")
    # Rounded down to a decimal-exact length so the written interpolationLength is not truncated.
    frame_step = decimal_exact_frame_step(sample_rate_hz)
    interpolation_frames = (int(round(config.interpolation_length_s * sample_rate_hz)) // frame_step) * frame_step
    block_formats = []
    for block in quantized_blocks:
        duration_frames = block.end_frame - block.start_frame
        if config.jump_position_enabled:
            jump_position = elements.JumpPosition(
                flag=True,
                interpolationLength=Fraction(min(interpolation_frames, duration_frames), sample_rate_hz),
            )
        else:
            jump_position = elements.JumpPosition(flag=False)
        block_formats.append(
            elements.AudioBlockFormatObjects(
                rtime=Fraction(block.start_frame, sample_rate_hz),
                duration=Fraction(duration_frames, sample_rate_hz),
                position=elements.ObjectPolarPosition(
                    azimuth=block.azimuth_deg,
                    elevation=block.elevation_deg,
                    distance=block.polar_distance,
                ),
                jumpPosition=jump_position,
            )
        )
    return block_formats


def _validate_and_measure_inputs(
    bed_channels_by_samples: np.ndarray | None, objects: Sequence[AdmObjectInput], config: AdmBwfWriterConfig
) -> tuple[int, int | None]:
    if bed_channels_by_samples is None and not objects:
        raise ValueError("ADM export needs an ambisonic bed, at least one object, or both")
    if config.bits_per_sample not in config.supported_bits_per_sample:
        raise ValueError(f"bits_per_sample must be one of {config.supported_bits_per_sample}")
    names = [obj.name for obj in objects]
    if len(set(names)) != len(names):
        raise ValueError(f"object names must be unique; got {names}")

    lengths: list[int] = []
    bed_order: int | None = None
    if bed_channels_by_samples is not None:
        if bed_channels_by_samples.ndim != 2:
            raise ValueError("bed must be a 2-D (channels, samples) array")
        bed_order = ambisonic_order_from_channel_count(bed_channels_by_samples.shape[0])
        lengths.append(bed_channels_by_samples.shape[1])
    for obj in objects:
        if np.asarray(obj.mono_samples).ndim != 1:
            raise ValueError(f"object {obj.name!r} samples must be 1-D (mono)")
        lengths.append(len(obj.mono_samples))
    total_frames = max(lengths)
    if total_frames <= 0:
        raise ValueError("ADM export needs at least one sample")
    return total_frames, bed_order


def _require_peak_within_limit(
    bed_channels_by_samples: np.ndarray | None, objects: Sequence[AdmObjectInput], config: AdmBwfWriterConfig
) -> None:
    """Reject non-finite or over-limit samples before anything is written."""
    sources = [] if bed_channels_by_samples is None else [bed_channels_by_samples]
    sources += [obj.mono_samples for obj in objects]
    peak = max((float(np.max(np.abs(source))) for source in sources if np.size(source)), default=0.0)
    if not math.isfinite(peak) or peak > config.peak_limit:
        raise ValueError(
            f"sample peak {peak:.4f} exceeds {config.peak_limit}; the BW64 encoder would clip silently. "
            "Apply gain before export."
        )


def _interleaved_pcm_chunk(
    bed_channels_by_samples: np.ndarray | None,
    objects: Sequence[AdmObjectInput],
    chunk_start: int,
    chunk_end: int,
) -> np.ndarray:
    """Frames x channels float32 for [chunk_start, chunk_end): bed (ACN) first, then objects.

    Built per write chunk so a 30-minute 16-channel programme (or a memmapped
    bed) is never duplicated in full in memory; short inputs are zero-padded.
    """
    bed_channel_count = 0 if bed_channels_by_samples is None else bed_channels_by_samples.shape[0]
    chunk = np.zeros((chunk_end - chunk_start, bed_channel_count + len(objects)), dtype=np.float32)
    if bed_channels_by_samples is not None:
        bed_slice = bed_channels_by_samples[:, chunk_start:chunk_end]
        chunk[: bed_slice.shape[1], :bed_channel_count] = bed_slice.T
    for object_index, obj in enumerate(objects):
        samples = np.asarray(obj.mono_samples[chunk_start:chunk_end], dtype=np.float32)
        chunk[: samples.shape[0], bed_channel_count + object_index] = samples
    return chunk


def write_adm_bwf_file(
    output_path: str | Path,
    bed_channels_by_samples: np.ndarray | None,
    objects: Sequence[AdmObjectInput],
    sample_rate_hz: int,
    config: AdmBwfWriterConfig = AdmBwfWriterConfig(),
) -> AdmBwfWriteResult:
    """Write one ADM BWF with an optional AmbiX bed and N trajectory objects."""
    lxml_etree = import_ear_module("lxml.etree")
    builder_module = import_ear_module("ear.fileio.adm.builder")
    chna_module = import_ear_module("ear.fileio.adm.chna")
    generate_ids_module = import_ear_module("ear.fileio.adm.generate_ids")
    xml_module = import_ear_module("ear.fileio.adm.xml")
    fileio_module = import_ear_module("ear.fileio")
    chunks_module = import_ear_module("ear.fileio.bw64.chunks")

    objects = list(objects)
    total_frames, bed_order = _validate_and_measure_inputs(bed_channels_by_samples, objects, config)
    quantized_by_object = {
        obj.name: quantize_trajectory_to_contiguous_blocks(
            obj.name, obj.trajectory_blocks, sample_rate_hz, total_frames, config
        )
        for obj in objects
    }
    _require_peak_within_limit(bed_channels_by_samples, objects, config)
    bed_channel_count = 0 if bed_channels_by_samples is None else bed_channels_by_samples.shape[0]
    channel_count = bed_channel_count + len(objects)

    builder = builder_module.ADMBuilder()
    builder.create_programme(
        audioProgrammeName=config.programme_name,
        start=Fraction(0),
        end=Fraction(total_frames, sample_rate_hz),
    )
    builder.create_content(audioContentName=config.content_name)

    bed_track_indices: tuple[int, ...] = ()
    if bed_order is not None:
        orders, degrees = acn_orders_and_degrees(bed_order)
        bed_track_indices = tuple(range(len(orders)))
        builder.create_item_hoa(
            track_indices=list(bed_track_indices),
            orders=orders,
            degrees=degrees,
            name=config.bed_object_name,
            normalization=config.hoa_normalization,
        )

    object_track_indices: dict[str, int] = {}
    for object_index, obj in enumerate(objects):
        track_index = len(bed_track_indices) + object_index
        builder.create_item_objects(
            track_index=track_index,
            name=obj.name,
            block_formats=_build_object_block_formats(quantized_by_object[obj.name], sample_rate_hz, config),
        )
        object_track_indices[obj.name] = track_index

    adm_document = builder.adm
    generate_ids_module.generate_ids(adm_document)
    axml_bytes = lxml_etree.tostring(xml_module.adm_to_xml(adm_document), pretty_print=True)
    chna_chunk = chunks_module.ChnaChunk()
    chna_module.populate_chna_chunk(chna_chunk, adm_document)
    format_info = chunks_module.FormatInfoChunk(
        formatTag=1,
        channelCount=channel_count,
        sampleRate=sample_rate_hz,
        bitsPerSample=config.bits_per_sample,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with fileio_module.openBw64(str(output_path), "w", chna=chna_chunk, formatInfo=format_info, axml=axml_bytes) as writer:
        for chunk_start in range(0, total_frames, config.write_chunk_frames):
            chunk_end = min(chunk_start + config.write_chunk_frames, total_frames)
            writer.write(_interleaved_pcm_chunk(bed_channels_by_samples, objects, chunk_start, chunk_end))

    distance_policy = (
        DISTANCE_POLICY_UNIT
        if config.observed_distance_reference_metres is None
        else DISTANCE_POLICY_OBSERVED_NORMALIZED
    )
    return AdmBwfWriteResult(
        output_path=output_path,
        sample_rate_hz=sample_rate_hz,
        bits_per_sample=config.bits_per_sample,
        total_frames=total_frames,
        channel_count=channel_count,
        bed_ambisonic_order=bed_order,
        bed_track_indices=bed_track_indices,
        object_track_indices=object_track_indices,
        object_block_counts={name: len(blocks) for name, blocks in quantized_by_object.items()},
        distance_policy=distance_policy,
    )
