"""Raw recording store: write-through per-node RF64 audio + frame timing, block reader, gap fades.

Layout is shared with calibration bundles (``raw_store_layout``). Writer:
``RawRecordingStoreWriter`` (non-blocking append, writer thread). Readers:
``RawRecordingStoreReader`` (exact frames) and ``TimelineBlockReader``
(fixed blocks on a listener timeline with explicit gaps).
"""

from minimappr.recording_store.gap_crossfade import apply_gap_crossfades, find_coverage_gaps, gap_edge_fade_gains
from minimappr.recording_store.raw_store_config import (
    GapCrossfadeConfig,
    ListenerTimelinePlacementConfig,
    RawSampleFormat,
    RawStoreWriterConfig,
)
from minimappr.recording_store.raw_store_layout import SessionDirectoryLayout, raw_store_session_directory
from minimappr.recording_store.raw_store_reader import RawRecordingStoreReader, RawStoreReadError
from minimappr.recording_store.raw_store_status import RawStoreWriterState, RawStoreWriteStatus
from minimappr.recording_store.raw_store_writer import RawRecordingStoreWriter
from minimappr.recording_store.timeline_block_reader import TimelineAudioBlock, TimelineBlockReader, TimelineGap

__all__ = [
    "GapCrossfadeConfig",
    "ListenerTimelinePlacementConfig",
    "RawRecordingStoreReader",
    "RawRecordingStoreWriter",
    "RawSampleFormat",
    "RawStoreReadError",
    "RawStoreWriteStatus",
    "RawStoreWriterConfig",
    "RawStoreWriterState",
    "SessionDirectoryLayout",
    "TimelineAudioBlock",
    "TimelineBlockReader",
    "TimelineGap",
    "apply_gap_crossfades",
    "find_coverage_gaps",
    "gap_edge_fade_gains",
    "raw_store_session_directory",
]
