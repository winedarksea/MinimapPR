"""Bundles that state what a live capture records about geometry, clocks and filters.

They are rewritten from small synthetic bundles, so a test names only the
recorded facts it is about.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable, frame_timing_bundle_path
from minimappr.core.captured_packet_timing import CapturedFrameTiming
from minimappr.models import TimeQuality

NANOSECONDS_PER_SECOND = 1_000_000_000


def rewrite_bundle(
    source_path: Path,
    output_path: Path,
    *,
    node_facts: Mapping[str, Mapping] | None = None,
    frame_timing: Mapping[str, Sequence[CapturedFrameTiming]] | None = None,
    edit_expectations: Callable[[dict], None] | None = None,
) -> Path:
    """Copy a bundle with ``node_facts`` merged into its node entries and new frame timing tables."""
    source_bundle = load_bundle(source_path)
    replaced: dict[str, str] = {}
    manifest = source_bundle.manifest
    for node_id, facts in (node_facts or {}).items():
        source_bundle.node_manifest(node_id).update(facts)
    for node_id, frames in (frame_timing or {}).items():
        node = source_bundle.node_manifest(node_id)
        node["frame_timing_file"] = frame_timing_bundle_path(node_id)
        table = NodeFrameTimingTable(node_id, node["sample_rate_hz"], tuple(frames))
        replaced[node["frame_timing_file"]] = json.dumps(table.to_json_payload())
    replaced["manifest.json"] = json.dumps(manifest)
    if edit_expectations is not None:
        expectations = source_bundle.expectations or {}
        edit_expectations(expectations)
        replaced["expectations.json"] = json.dumps(expectations)
    with zipfile.ZipFile(source_path) as source, zipfile.ZipFile(output_path, "w") as target:
        for name in source.namelist():
            if name not in replaced:
                target.writestr(name, source.read(name))
        for name, payload in replaced.items():
            target.writestr(name, payload)
    return output_path


def contiguous_frame_timing(
    bundle_path: Path,
    node_id: str,
    *,
    frame_samples: int,
    facts_of_frame: Callable[[int], Mapping] = lambda _index: {},
) -> list[CapturedFrameTiming]:
    """GPS-locked frames covering the node's WAV without a gap; ``facts_of_frame`` states the rest."""
    bundle = load_bundle(bundle_path)
    channels_first, sample_rate_hz = bundle.node_audio(node_id)
    first_start_ns = int(bundle.node_manifest(node_id)["audio_start_time_ns"])
    frames = []
    for index, offset in enumerate(range(0, channels_first.shape[1] - frame_samples + 1, frame_samples)):
        frame = CapturedFrameTiming(
            offset,
            frame_samples,
            first_start_ns + offset * NANOSECONDS_PER_SECOND // sample_rate_hz,
            TimeQuality.GPS_LOCKED.value,
            index + 1,
        )
        frames.append(frame._replace(**facts_of_frame(index)))
    return frames
