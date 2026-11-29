"""Per-source stem bundles written by ``minimappr-sim --stems``.

Expected layout (inside the calibration-bundle zip, or under a plain directory):

```text
stems/manifest.json
stems/{node_id}/{source_id}.wav     per-mic channels of one source's contribution
stems/{node_id}/residual.wav        mixture minus every source stem (ambient, noise)
```

``stems/manifest.json``::

    {"kind": "minimappr_sim_stems", "schema_version": 1, "sample_rate_hz": 48000,
     "sources": [{"source_id": "robin-1", "label": "American Robin",
                  "trajectory": {"type": "static", "position_m": [x, y, z]}
                             | {"type": "trajectory",
                                "waypoints": [{"t_ns": 0, "position_m": [x, y, z]}, ...]}}],
     "nodes": [{"node_id": "node-a", "channel_sensor_ids": ["node-a-m0", ...],
                "source_stems": {"robin-1": "stems/node-a/robin-1.wav"},
                "residual_stem": "stems/node-a/residual.wav"}]}

Trajectory geometry reuses the ``ground_truth.json`` event-geometry shape. WAV files may be
PCM16 or IEEE float32; channel i == ``channel_sensor_ids[i]``. Every file path is relative to
the bundle root. All layout names live in ``STEM_BUNDLE_LAYOUT`` so adapting to the simulator's
final output is a one-place edit.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import wavfile

PCM16_FULL_SCALE = 32767.0
NANOSECONDS_PER_SECOND = 1e9


@dataclass(frozen=True)
class StemBundleLayout:
    """Names and keys of the stem bundle layout (single edit point for the integrator)."""

    stems_directory: str = "stems"
    manifest_file_name: str = "manifest.json"
    residual_file_name: str = "residual.wav"
    manifest_kind: str = "minimappr_sim_stems"
    schema_version: int = 1
    sources_key: str = "sources"
    nodes_key: str = "nodes"
    source_id_key: str = "source_id"
    label_key: str = "label"
    trajectory_key: str = "trajectory"
    node_id_key: str = "node_id"
    channel_sensor_ids_key: str = "channel_sensor_ids"
    source_stems_key: str = "source_stems"
    residual_stem_key: str = "residual_stem"
    sample_rate_key: str = "sample_rate_hz"

    @property
    def manifest_path(self) -> str:
        return f"{self.stems_directory}/{self.manifest_file_name}"

    def source_stem_path(self, node_id: str, source_id: str) -> str:
        return f"{self.stems_directory}/{node_id}/{source_id}.wav"

    def residual_stem_path(self, node_id: str) -> str:
        return f"{self.stems_directory}/{node_id}/{self.residual_file_name}"


STEM_BUNDLE_LAYOUT = StemBundleLayout()


@dataclass(frozen=True)
class StemSource:
    """One simulated source: identity, label and ground-truth geometry (raw manifest JSON)."""

    source_id: str
    label: str
    trajectory: dict | None = None

    def trajectory_rows_seconds(self) -> np.ndarray:
        """Ground-truth geometry as ``(n, 4)`` rows ``[t_s, x_m, y_m, z_m]``.

        A static source returns one row with ``t_s = nan`` (valid at all times).
        """
        if self.trajectory is None:
            raise ValueError(f"source {self.source_id!r} has no trajectory in the stem manifest")
        geometry_type = self.trajectory.get("type")
        if geometry_type == "static":
            x_m, y_m, z_m = self.trajectory["position_m"]
            return np.array([[np.nan, x_m, y_m, z_m]], dtype=np.float64)
        if geometry_type == "trajectory":
            rows = [
                [waypoint["t_ns"] / NANOSECONDS_PER_SECOND, *waypoint["position_m"]]
                for waypoint in self.trajectory["waypoints"]
            ]
            return np.asarray(rows, dtype=np.float64)
        raise ValueError(f"source {self.source_id!r}: unknown trajectory type {geometry_type!r}")


@dataclass
class NodeStemEntry:
    """One node's stem files, or in-memory stems for a synthetic bundle.

    In-memory arrays are channels-first float32 ``(n_channels, n_samples)``.
    """

    node_id: str
    channel_sensor_ids: list[str]
    source_stem_files: dict[str, str] = field(default_factory=dict)
    residual_stem_file: str | None = None
    loaded_stems: dict[str, np.ndarray] = field(default_factory=dict, repr=False)


class _StemStorageReader:
    """Reads bundle members from a zip, a directory, or nothing (in-memory bundles)."""

    def __init__(self, root: Path | None) -> None:
        self.root = root

    def read_bytes(self, member_path: str) -> bytes:
        if self.root is None:
            raise FileNotFoundError(f"in-memory stem bundle has no stored file {member_path!r}")
        if self.root.is_dir():
            return (self.root / member_path).read_bytes()
        with zipfile.ZipFile(self.root) as archive:
            return archive.read(member_path)


def decode_stem_wav(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode a PCM16 or float32 WAV into channels-first float32 in [-1, 1]."""
    sample_rate_hz, samples = wavfile.read(io.BytesIO(wav_bytes))
    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / PCM16_FULL_SCALE
    elif samples.dtype == np.float32:
        samples = samples.astype(np.float32, copy=False)
    else:
        raise ValueError(f"stem WAV sample type {samples.dtype} unsupported (PCM16 or float32)")
    channels_first = samples[np.newaxis, :] if samples.ndim == 1 else samples.T
    return np.ascontiguousarray(channels_first), int(sample_rate_hz)


def encode_float32_stem_wav(channels_first: np.ndarray, sample_rate_hz: int) -> bytes:
    """Encode channels-first audio as an IEEE float32 WAV."""
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate_hz, np.asarray(channels_first, dtype=np.float32).T)
    return buffer.getvalue()


@dataclass
class StemBundle:
    """Per-source stems for every node of one simulated scene; file-backed stems load lazily."""

    sample_rate_hz: int
    sources: list[StemSource]
    nodes: dict[str, NodeStemEntry]
    storage_root: Path | None = None
    layout: StemBundleLayout = STEM_BUNDLE_LAYOUT

    def __post_init__(self) -> None:
        self._reader = _StemStorageReader(self.storage_root)

    @property
    def source_ids(self) -> list[str]:
        return [source.source_id for source in self.sources]

    def source(self, source_id: str) -> StemSource:
        for source in self.sources:
            if source.source_id == source_id:
                return source
        raise KeyError(f"source {source_id!r} not in stem bundle")

    def node(self, node_id: str) -> NodeStemEntry:
        if node_id not in self.nodes:
            raise KeyError(f"node {node_id!r} not in stem bundle")
        return self.nodes[node_id]

    def node_source_ids(self, node_id: str) -> list[str]:
        """Source ids (manifest order) that have a stem at ``node_id``."""
        node = self.node(node_id)
        return [
            source_id
            for source_id in self.source_ids
            if source_id in node.source_stem_files or source_id in node.loaded_stems
        ]

    def _load_member(self, node: NodeStemEntry, cache_key: str, member_path: str) -> np.ndarray:
        cached = node.loaded_stems.get(cache_key)
        if cached is not None:
            return cached
        channels_first, file_sample_rate_hz = decode_stem_wav(self._reader.read_bytes(member_path))
        if file_sample_rate_hz != self.sample_rate_hz:
            raise ValueError(
                f"{member_path}: sample rate {file_sample_rate_hz} Hz != manifest "
                f"{self.sample_rate_hz} Hz"
            )
        if channels_first.shape[0] != len(node.channel_sensor_ids):
            raise ValueError(
                f"{member_path}: {channels_first.shape[0]} channels != "
                f"{len(node.channel_sensor_ids)} channel_sensor_ids"
            )
        node.loaded_stems[cache_key] = channels_first
        return channels_first

    def source_stem(self, node_id: str, source_id: str) -> np.ndarray:
        """Channels-first ``(n_channels, n_samples)`` stem of one source at one node."""
        node = self.node(node_id)
        if source_id in node.loaded_stems:
            return node.loaded_stems[source_id]
        if source_id not in node.source_stem_files:
            raise KeyError(f"node {node_id!r} has no stem for source {source_id!r}")
        return self._load_member(node, source_id, node.source_stem_files[source_id])

    def residual_stem(self, node_id: str) -> np.ndarray | None:
        """The node's residual (ambient/noise) stem, or None when the bundle has none."""
        node = self.node(node_id)
        residual_key = self.layout.residual_stem_key
        if residual_key in node.loaded_stems:
            return node.loaded_stems[residual_key]
        if node.residual_stem_file is None:
            return None
        return self._load_member(node, residual_key, node.residual_stem_file)

    def mixture_from_stems(self, node_id: str) -> np.ndarray:
        """Sum of every source stem plus the residual at a node (the pre-limiter mixture)."""
        stems = [self.source_stem(node_id, source_id) for source_id in self.node_source_ids(node_id)]
        residual = self.residual_stem(node_id)
        if residual is not None:
            stems.append(residual)
        if not stems:
            raise ValueError(f"node {node_id!r} has no stems")
        return np.sum(np.stack(stems), axis=0)

    def manifest_payload(self) -> dict:
        layout = self.layout
        return {
            "kind": layout.manifest_kind,
            "schema_version": layout.schema_version,
            layout.sample_rate_key: self.sample_rate_hz,
            layout.sources_key: [
                {
                    layout.source_id_key: source.source_id,
                    layout.label_key: source.label,
                    layout.trajectory_key: source.trajectory,
                }
                for source in self.sources
            ],
            layout.nodes_key: [
                {
                    layout.node_id_key: node.node_id,
                    layout.channel_sensor_ids_key: list(node.channel_sensor_ids),
                    layout.source_stems_key: {
                        source_id: layout.source_stem_path(node.node_id, source_id)
                        for source_id in self.node_source_ids(node.node_id)
                    },
                    layout.residual_stem_key: (
                        layout.residual_stem_path(node.node_id)
                        if self.residual_stem(node.node_id) is not None
                        else None
                    ),
                }
                for node in self.nodes.values()
            ],
        }


def parse_stem_manifest(
    manifest: dict, storage_root: Path | None, layout: StemBundleLayout = STEM_BUNDLE_LAYOUT
) -> StemBundle:
    """Validate a stem manifest and build a lazily loading ``StemBundle``."""
    if manifest.get("kind") != layout.manifest_kind:
        raise ValueError(f"not a stem manifest (kind={manifest.get('kind')!r})")
    if int(manifest.get("schema_version", 0)) != layout.schema_version:
        raise ValueError(f"unsupported stem manifest schema_version {manifest.get('schema_version')}")
    sources = [
        StemSource(
            source_id=str(entry[layout.source_id_key]),
            label=str(entry.get(layout.label_key, "")),
            trajectory=entry.get(layout.trajectory_key),
        )
        for entry in manifest[layout.sources_key]
    ]
    known_source_ids = {source.source_id for source in sources}
    nodes: dict[str, NodeStemEntry] = {}
    for entry in manifest[layout.nodes_key]:
        node_id = str(entry[layout.node_id_key])
        source_stem_files = {str(k): str(v) for k, v in entry[layout.source_stems_key].items()}
        unknown = set(source_stem_files) - known_source_ids
        if unknown:
            raise ValueError(f"node {node_id!r} lists stems for undeclared sources {sorted(unknown)}")
        nodes[node_id] = NodeStemEntry(
            node_id=node_id,
            channel_sensor_ids=[str(s) for s in entry[layout.channel_sensor_ids_key]],
            source_stem_files=source_stem_files,
            residual_stem_file=entry.get(layout.residual_stem_key),
        )
    return StemBundle(
        sample_rate_hz=int(manifest[layout.sample_rate_key]),
        sources=sources,
        nodes=nodes,
        storage_root=storage_root,
        layout=layout,
    )


def load_stem_bundle(bundle_path: Path, layout: StemBundleLayout = STEM_BUNDLE_LAYOUT) -> StemBundle:
    """Load the stem manifest from a bundle zip or a bundle directory (stems stay lazy)."""
    bundle_path = Path(bundle_path)
    reader = _StemStorageReader(bundle_path)
    try:
        manifest_bytes = reader.read_bytes(layout.manifest_path)
    except (KeyError, FileNotFoundError) as missing:
        raise FileNotFoundError(
            f"{bundle_path} has no {layout.manifest_path}; was the scene rendered with --stems?"
        ) from missing
    return parse_stem_manifest(json.loads(manifest_bytes), bundle_path, layout)


def build_synthetic_stem_bundle(
    sample_rate_hz: int,
    node_source_stems: dict[str, dict[str, np.ndarray]],
    source_labels: dict[str, str] | None = None,
    source_trajectories: dict[str, dict] | None = None,
    node_residual_stems: dict[str, np.ndarray] | None = None,
) -> StemBundle:
    """In-memory bundle for tests: ``node_source_stems[node_id][source_id]`` is a 1-D or
    channels-first array; channel sensor ids are generated as ``{node_id}-ch{i}``."""
    source_labels = source_labels or {}
    source_trajectories = source_trajectories or {}
    node_residual_stems = node_residual_stems or {}
    source_ids = sorted({sid for stems in node_source_stems.values() for sid in stems})
    sources = [
        StemSource(sid, source_labels.get(sid, sid), source_trajectories.get(sid)) for sid in source_ids
    ]
    nodes: dict[str, NodeStemEntry] = {}
    for node_id, stems in node_source_stems.items():
        loaded = {sid: np.atleast_2d(np.asarray(sig, dtype=np.float32)) for sid, sig in stems.items()}
        if node_id in node_residual_stems:
            residual = np.atleast_2d(np.asarray(node_residual_stems[node_id], dtype=np.float32))
            loaded[STEM_BUNDLE_LAYOUT.residual_stem_key] = residual
        shapes = {array.shape for array in loaded.values()}
        if len(shapes) != 1:
            raise ValueError(f"node {node_id!r} stems have mismatched shapes {sorted(shapes)}")
        channel_count = next(iter(shapes))[0]
        nodes[node_id] = NodeStemEntry(
            node_id=node_id,
            channel_sensor_ids=[f"{node_id}-ch{i}" for i in range(channel_count)],
            loaded_stems=loaded,
        )
    return StemBundle(sample_rate_hz=sample_rate_hz, sources=sources, nodes=nodes)


def write_stem_bundle_directory(bundle: StemBundle, bundle_directory: Path) -> Path:
    """Write a bundle's manifest and float32 stems under ``bundle_directory`` (test round-trips,
    and a reference for the layout the simulator writes)."""
    bundle_directory = Path(bundle_directory)
    layout = bundle.layout
    for node_id in bundle.nodes:
        node_directory = bundle_directory / layout.stems_directory / node_id
        node_directory.mkdir(parents=True, exist_ok=True)
        for source_id in bundle.node_source_ids(node_id):
            stem = bundle.source_stem(node_id, source_id)
            (bundle_directory / layout.source_stem_path(node_id, source_id)).write_bytes(
                encode_float32_stem_wav(stem, bundle.sample_rate_hz)
            )
        residual = bundle.residual_stem(node_id)
        if residual is not None:
            (bundle_directory / layout.residual_stem_path(node_id)).write_bytes(
                encode_float32_stem_wav(residual, bundle.sample_rate_hz)
            )
    (bundle_directory / layout.manifest_path).write_text(json.dumps(bundle.manifest_payload(), indent=2))
    return bundle_directory
