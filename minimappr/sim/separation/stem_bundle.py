"""Per-source stem bundles written by ``minimappr-sim render-bundle --stems``.

Layout (inside the calibration-bundle zip, or under a plain directory), authoritative
source ``minimappr-sim/src/bundle/source_stems.rs``:

```text
stems/manifest.json
stems/{node_id}/{stem_id}.npy     float32 <f4, C order, shape (channel_count, frame_count)
```

``stems/manifest.json`` (abridged)::

    {"kind": "minimappr_sim_source_stems", "schema_version": 1, "sample_rate_hz": 48000,
     "stage": "receiver_linear_chain_pre_limiter", "dtype": "<f4", "array_layout": "channels_first",
     "nodes": [{"node_id": "tetra-a", "channel_sensor_ids": ["tetra-a:ch0", ...], "frame_count": n}],
     "stems": [{"stem_id": "robin-1", "stem_kind": "bird_individual", "label": "...",
                "files": {"tetra-a": "stems/tetra-a/robin-1.npy"},
                "emissions": [{"start_s": 1.0, "end_s": 3.2, "trajectory_m": [[t, x, y, z], ...], ...}]},
               ...,
               {"stem_id": "background_noise", "stem_kind": "background_noise", ...}]}

Row i of every array is ``channel_sensor_ids[i]``. Every non-noise stem is a *source*
(``bird_individual``, ``device_chirps``, ``distractor``); the ``background_noise`` stem is the
node's *residual*. Summing every stem reproduces the pre-limiter mixture. Trajectory rows are
in the site ENU frame, times in true session seconds; a stationary emission has one row.
All names live in ``STEM_BUNDLE_LAYOUT`` so a simulator layout change is a one-place edit.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STEM_ARRAY_DTYPE = np.dtype("<f4")
TRAJECTORY_ROW_WIDTH = 4


@dataclass(frozen=True)
class StemBundleLayout:
    """Names and keys of the simulator's stem layout (single edit point)."""

    stems_directory: str = "stems"
    manifest_file_name: str = "manifest.json"
    stem_file_extension: str = ".npy"
    manifest_kind: str = "minimappr_sim_source_stems"
    schema_version: int = 1
    background_noise_stem_kind: str = "background_noise"
    background_noise_stem_id: str = "background_noise"
    stems_key: str = "stems"
    nodes_key: str = "nodes"
    stem_id_key: str = "stem_id"
    stem_kind_key: str = "stem_kind"
    label_key: str = "label"
    files_key: str = "files"
    emissions_key: str = "emissions"
    trajectory_key: str = "trajectory_m"
    emission_start_key: str = "start_s"
    emission_end_key: str = "end_s"
    node_id_key: str = "node_id"
    channel_sensor_ids_key: str = "channel_sensor_ids"
    frame_count_key: str = "frame_count"
    sample_rate_key: str = "sample_rate_hz"

    @property
    def manifest_path(self) -> str:
        return f"{self.stems_directory}/{self.manifest_file_name}"

    def stem_path(self, node_id: str, stem_id: str) -> str:
        return f"{self.stems_directory}/{node_id}/{stem_id}{self.stem_file_extension}"


STEM_BUNDLE_LAYOUT = StemBundleLayout()


@dataclass(frozen=True)
class StemSource:
    """One simulated source stem: identity, kind, label and its emissions (raw manifest JSON)."""

    source_id: str
    label: str
    stem_kind: str = "bird_individual"
    emissions: tuple[dict, ...] = ()

    def trajectory_rows_seconds(self, layout: StemBundleLayout = STEM_BUNDLE_LAYOUT) -> np.ndarray:
        """Ground-truth geometry of every emission as ``(n, 4)`` rows ``[t_s, x_m, y_m, z_m]``
        (site ENU), sorted by time. A stationary emission contributes one row."""
        rows = [row for emission in self.emissions for row in emission.get(layout.trajectory_key) or []]
        if not rows:
            raise ValueError(f"source {self.source_id!r} has no emission trajectory in the stem manifest")
        trajectory = np.asarray(rows, dtype=np.float64).reshape(-1, TRAJECTORY_ROW_WIDTH)
        return trajectory[np.argsort(trajectory[:, 0], kind="stable")]

    def emission_intervals_seconds(self, layout: StemBundleLayout = STEM_BUNDLE_LAYOUT) -> list[tuple[float, float]]:
        """``(start_s, end_s)`` of every emission (emission time at the source, not arrival)."""
        return [
            (float(emission[layout.emission_start_key]), float(emission[layout.emission_end_key]))
            for emission in self.emissions
        ]


@dataclass
class NodeStemEntry:
    """One node's stem files, or in-memory stems for a synthetic bundle.

    In-memory arrays are channels-first float32 ``(n_channels, n_samples)``.
    """

    node_id: str
    channel_sensor_ids: list[str]
    frame_count: int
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


def decode_stem_npy(npy_bytes: bytes) -> np.ndarray:
    """Decode a simulator stem ``.npy`` (``<f4``, 2-D channels-first); other dtypes are rejected."""
    array = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
    if array.dtype != STEM_ARRAY_DTYPE:
        raise ValueError(f"stem array dtype {array.dtype} unsupported (expected {STEM_ARRAY_DTYPE})")
    if array.ndim != 2:
        raise ValueError(f"stem array must be 2-D (channels, frames); got shape {array.shape}")
    return np.ascontiguousarray(array)


def encode_stem_npy(channels_first: np.ndarray) -> bytes:
    """Encode channels-first audio exactly as the simulator writes it."""
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(channels_first, dtype=STEM_ARRAY_DTYPE), allow_pickle=False)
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
        channels_first = decode_stem_npy(self._reader.read_bytes(member_path))
        expected_shape = (len(node.channel_sensor_ids), node.frame_count)
        if channels_first.shape != expected_shape:
            raise ValueError(
                f"{member_path}: shape {channels_first.shape} != (channels, frame_count) {expected_shape}"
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
        """The node's background-noise stem, or None when the bundle has none."""
        node = self.node(node_id)
        residual_key = self.layout.background_noise_stem_id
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
        """The simulator-format manifest for this bundle (subset of keys the loader reads)."""
        layout = self.layout
        stem_entries = [
            {
                layout.stem_id_key: source.source_id,
                layout.stem_kind_key: source.stem_kind,
                layout.label_key: source.label,
                layout.files_key: {
                    node_id: layout.stem_path(node_id, source.source_id)
                    for node_id in self.nodes
                    if source.source_id in self.node_source_ids(node_id)
                },
                layout.emissions_key: list(source.emissions),
            }
            for source in self.sources
        ]
        noise_files = {
            node_id: layout.stem_path(node_id, layout.background_noise_stem_id)
            for node_id in self.nodes
            if self.residual_stem(node_id) is not None
        }
        if noise_files:
            stem_entries.append(
                {
                    layout.stem_id_key: layout.background_noise_stem_id,
                    layout.stem_kind_key: layout.background_noise_stem_kind,
                    layout.label_key: layout.background_noise_stem_id,
                    layout.files_key: noise_files,
                    layout.emissions_key: [],
                }
            )
        return {
            "kind": layout.manifest_kind,
            "schema_version": layout.schema_version,
            layout.sample_rate_key: self.sample_rate_hz,
            layout.nodes_key: [
                {
                    layout.node_id_key: node.node_id,
                    layout.channel_sensor_ids_key: list(node.channel_sensor_ids),
                    layout.frame_count_key: node.frame_count,
                }
                for node in self.nodes.values()
            ],
            layout.stems_key: stem_entries,
        }


def parse_stem_manifest(
    manifest: dict, storage_root: Path | None, layout: StemBundleLayout = STEM_BUNDLE_LAYOUT
) -> StemBundle:
    """Validate a simulator stem manifest and build a lazily loading ``StemBundle``."""
    if manifest.get("kind") != layout.manifest_kind:
        raise ValueError(f"not a stem manifest (kind={manifest.get('kind')!r})")
    if int(manifest.get("schema_version", 0)) != layout.schema_version:
        raise ValueError(f"unsupported stem manifest schema_version {manifest.get('schema_version')}")
    nodes: dict[str, NodeStemEntry] = {
        str(entry[layout.node_id_key]): NodeStemEntry(
            node_id=str(entry[layout.node_id_key]),
            channel_sensor_ids=[str(s) for s in entry[layout.channel_sensor_ids_key]],
            frame_count=int(entry[layout.frame_count_key]),
        )
        for entry in manifest[layout.nodes_key]
    }
    sources: list[StemSource] = []
    for entry in manifest[layout.stems_key]:
        stem_id = str(entry[layout.stem_id_key])
        stem_kind = str(entry[layout.stem_kind_key])
        files = {str(node_id): str(path) for node_id, path in entry[layout.files_key].items()}
        undeclared = set(files) - set(nodes)
        if undeclared:
            raise ValueError(f"stem {stem_id!r} lists files for undeclared nodes {sorted(undeclared)}")
        is_noise = stem_kind == layout.background_noise_stem_kind
        for node_id, path in files.items():
            if is_noise:
                nodes[node_id].residual_stem_file = path
            else:
                nodes[node_id].source_stem_files[stem_id] = path
        if not is_noise:
            sources.append(
                StemSource(
                    source_id=stem_id,
                    label=str(entry.get(layout.label_key) or stem_id),
                    stem_kind=stem_kind,
                    emissions=tuple(entry.get(layout.emissions_key) or ()),
                )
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


def stationary_emission(start_s: float, end_s: float, position_m: tuple[float, float, float]) -> dict:
    """A manifest emission dict for a stationary source (synthetic bundles and tests)."""
    layout = STEM_BUNDLE_LAYOUT
    return {
        layout.emission_start_key: start_s,
        layout.emission_end_key: end_s,
        layout.trajectory_key: [[start_s, *position_m]],
    }


def build_synthetic_stem_bundle(
    sample_rate_hz: int,
    node_source_stems: dict[str, dict[str, np.ndarray]],
    source_labels: dict[str, str] | None = None,
    source_emissions: dict[str, list[dict]] | None = None,
    node_residual_stems: dict[str, np.ndarray] | None = None,
) -> StemBundle:
    """In-memory bundle for tests: ``node_source_stems[node_id][source_id]`` is a 1-D or
    channels-first array; channel sensor ids are generated as ``{node_id}:ch{i}``."""
    source_labels = source_labels or {}
    source_emissions = source_emissions or {}
    node_residual_stems = node_residual_stems or {}
    source_ids = sorted({sid for stems in node_source_stems.values() for sid in stems})
    sources = [
        StemSource(sid, source_labels.get(sid, sid), emissions=tuple(source_emissions.get(sid, ())))
        for sid in source_ids
    ]
    nodes: dict[str, NodeStemEntry] = {}
    for node_id, stems in node_source_stems.items():
        loaded = {sid: np.atleast_2d(np.asarray(sig, dtype=np.float32)) for sid, sig in stems.items()}
        if node_id in node_residual_stems:
            residual = np.atleast_2d(np.asarray(node_residual_stems[node_id], dtype=np.float32))
            loaded[STEM_BUNDLE_LAYOUT.background_noise_stem_id] = residual
        shapes = {array.shape for array in loaded.values()}
        if len(shapes) != 1:
            raise ValueError(f"node {node_id!r} stems have mismatched shapes {sorted(shapes)}")
        channel_count, frame_count = next(iter(shapes))
        nodes[node_id] = NodeStemEntry(
            node_id=node_id,
            channel_sensor_ids=[f"{node_id}:ch{i}" for i in range(channel_count)],
            frame_count=frame_count,
            loaded_stems=loaded,
        )
    return StemBundle(sample_rate_hz=sample_rate_hz, sources=sources, nodes=nodes)


def write_stem_bundle_directory(bundle: StemBundle, bundle_directory: Path) -> Path:
    """Write a bundle's manifest and ``.npy`` stems in the simulator layout (test round-trips)."""
    bundle_directory = Path(bundle_directory)
    layout = bundle.layout
    for node_id in bundle.nodes:
        (bundle_directory / layout.stems_directory / node_id).mkdir(parents=True, exist_ok=True)
        for source_id in bundle.node_source_ids(node_id):
            (bundle_directory / layout.stem_path(node_id, source_id)).write_bytes(
                encode_stem_npy(bundle.source_stem(node_id, source_id))
            )
        residual = bundle.residual_stem(node_id)
        if residual is not None:
            (bundle_directory / layout.stem_path(node_id, layout.background_noise_stem_id)).write_bytes(
                encode_stem_npy(residual)
            )
    (bundle_directory / layout.manifest_path).write_text(json.dumps(bundle.manifest_payload(), indent=2))
    return bundle_directory
