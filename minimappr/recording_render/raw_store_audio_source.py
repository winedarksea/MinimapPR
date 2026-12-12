"""Read one node's audio for a render window from the R6 raw store into a memmap.

Frames are placed on the render timeline by their packet timestamps
(``TimelineBlockReader``: GPS/NTP packet time, never server time); uncovered
samples are zeros with ``coverage == False`` and short raised-cosine fades at
gap edges. Blocks stream from disk into an ``np.memmap`` in the render's
scratch directory, so memory stays bounded by one block regardless of the
session length (a 30-minute 4-channel 48 kHz capture is ~1.4 GB of float32 on
disk, not in RAM). The extractor, localizer and A-to-B then read the memmap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.object_render.cross_node_alignment import NodeTimeQualitySummary, node_time_quality_summary
from minimappr.recording_render.node_render_audio import NodeRenderAudio
from minimappr.recording_render.sensor_identifiers import _node_id_from_sensor_id
from minimappr.recording_store.raw_store_config import GapCrossfadeConfig, ListenerTimelinePlacementConfig
from minimappr.recording_store.raw_store_reader import RawRecordingStoreReader, RawStoreReadError
from minimappr.recording_store.timeline_block_reader import TimelineBlockReader

MEMMAP_FILE_SUFFIX = "_capture.f32"
COVERAGE_FILE_SUFFIX = "_coverage.bool"


@dataclass(frozen=True, slots=True)
class RawStoreAudioReadConfig:
    """``block_sample_count``: samples placed per streamed block (1 s at 48 kHz keeps
    one block plus its fade margins ~1 MB for a tetra). Placement and gap fades
    use R6's defaults (jitter snap, 5 ms raised cosine)."""

    block_sample_count: int = 48_000
    placement: ListenerTimelinePlacementConfig = field(default_factory=ListenerTimelinePlacementConfig)
    gap_crossfade: GapCrossfadeConfig = field(default_factory=GapCrossfadeConfig)

    def __post_init__(self) -> None:
        if self.block_sample_count <= 0:
            raise ValueError("block_sample_count must be positive")


DEFAULT_RAW_STORE_AUDIO_READ_CONFIG = RawStoreAudioReadConfig()


def resolve_raw_store_node_id(raw_store_path: Path, requested_node_id: str) -> str:
    """The raw-store node matching a session stream key / listener id (exact, then node part).

    An id matching neither raises, even when the store holds one node: that
    node is not the requested listener, and rendering it would mislabel whose
    audio the session holds.
    """
    node_ids = RawRecordingStoreReader(Path(raw_store_path)).node_ids()
    if requested_node_id in node_ids:
        return requested_node_id
    node_part = _node_id_from_sensor_id(requested_node_id)
    if node_part in node_ids:
        return node_part
    raise RawStoreReadError(f"raw store {raw_store_path} has no node {requested_node_id!r} (nodes: {node_ids})")


def read_node_audio_from_raw_store(
    raw_store_path: Path,
    node_id: str,
    *,
    start_time_ns: int,
    end_time_ns: int,
    scratch_dir: Path,
    config: RawStoreAudioReadConfig = DEFAULT_RAW_STORE_AUDIO_READ_CONFIG,
) -> tuple[NodeRenderAudio, NodeTimeQualitySummary]:
    """Blocking (disk I/O); callers run it in a worker thread."""
    if end_time_ns <= start_time_ns:
        raise ValueError(f"render window [{start_time_ns}, {end_time_ns}) is empty")
    store = RawRecordingStoreReader(Path(raw_store_path))
    node_reader = store.open_node(node_id)
    reader = TimelineBlockReader(
        node_reader,
        timeline_start_time_ns=start_time_ns,
        block_sample_count=config.block_sample_count,
        end_time_ns=end_time_ns,
        placement_config=config.placement,
        crossfade_config=config.gap_crossfade,
    )
    sample_count = reader.timeline.sample_index_for_time_ns(end_time_ns)
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    safe_node = "".join(c if c.isalnum() or c in "-_." else "_" for c in node_id)
    samples = np.lib.format.open_memmap(
        scratch_dir / f"{safe_node}{MEMMAP_FILE_SUFFIX}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(node_reader.channel_count, sample_count),
    )
    coverage = np.zeros(sample_count, dtype=np.bool_)
    for block in reader.blocks():
        first = block.block_start_sample_index
        stop = first + block.samples.shape[1]
        samples[:, first:stop] = block.samples
        coverage[first:stop] = block.coverage
    samples.flush()
    time_quality = node_time_quality_summary(node_reader, start_time_ns=start_time_ns, end_time_ns=end_time_ns)
    audio = NodeRenderAudio(
        node_id=node_id,
        samples=samples,
        coverage=coverage,
        sample_rate_hz=node_reader.sample_rate_hz,
        start_time_ns=start_time_ns,
        channel_sensor_ids=tuple(node_reader.header.channel_sensor_ids),
        audio_source=CaptureRenderAudioSource.RAW_STORE.value,
        diagnostics={
            "raw_store_path": str(raw_store_path),
            "timeline_read": {k: v for k, v in asdict(reader.report).items() if not k.startswith("_")},
            "frame_count_by_time_quality": dict(time_quality.frame_count_by_time_quality),
        },
    )
    return audio, time_quality
