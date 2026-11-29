"""Versioned per-session JSON manifest of an object recording render.

Written next to the session's artifacts; ``capture_sessions.manifest_path``
names it. It is the index the download routes read (which file serves which
format, with which status) and the audit record of what the extractor did
(covariance tier per stem, dropped nulls, provenance), so nothing the render
decided is silent.

Paths inside the manifest are stored relative to the manifest's directory when
they live under it (the artifact dir can move as a unit) and absolute
otherwise (the raw store lives under its own root).

Bed / listener convention is fixed: AmbiX ACN/SN3D, listener frame +X front,
+Y left, +Z up (``object_render/types.py``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from minimappr.core.object_recording_config import OBJECT_RECORDING_EXPORT_FORMATS, ObjectRecordingConfig
from minimappr.object_render.types import CovarianceTier, DroppedNullReason, RenderStatus

SESSION_MANIFEST_KIND = "minimappr_object_recording_session"
SESSION_MANIFEST_SCHEMA_VERSION = 1
SESSION_MANIFEST_FILE_SUFFIX = "_session_manifest.json"

AMBIX_CHANNEL_ORDERING = "ACN"
AMBIX_NORMALIZATION = "SN3D"
AMBIX_LISTENER_FRAME = "+X front, +Y left, +Z up; azimuth CCW from +X"


class SessionManifestValidationError(ValueError):
    """The manifest JSON does not match the supported schema."""


@dataclass(frozen=True, slots=True)
class ManifestListenerPose:
    listener_id: str
    position_site_m: tuple[float, float, float]
    # Node orientation convention; None = body frame aligned with site ENU.
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None


@dataclass(frozen=True, slots=True)
class ManifestDroppedNull:
    interferer_source_id: str
    reason: str  # DroppedNullReason value
    angular_separation_deg: float
    affected_frame_count: int


@dataclass(frozen=True, slots=True)
class ManifestActivityInterval:
    start_ns: int
    end_ns: int


@dataclass(frozen=True, slots=True)
class ManifestObjectEntry:
    source_id: str
    track_id: str | None
    node_id: str
    trajectory_origin: str  # TrajectoryOrigin value
    # Relative (to the manifest dir) or absolute; None when that export did not produce it.
    stem_file: str | None
    trajectory_file: str | None
    activity_intervals: tuple[ManifestActivityInterval, ...]
    # CovarianceTier value; None when no stem was extracted for this source.
    covariance_tier: str | None
    nulled_source_ids: tuple[str, ...]
    dropped_nulls: tuple[ManifestDroppedNull, ...]
    # Trajectory sample counts per provenance (e.g. TrajectoryOrigin value -> samples).
    provenance_counts: dict[str, int]
    # False when any direction sample carries the nominal (unobserved) distance.
    distance_observed: bool
    label: str | None = None
    label_category: str | None = None
    gain_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ManifestBedInfo:
    ambisonic_order: int
    channel_count: int
    mixdown_ambisonic_order: int
    residual_bed_mic_domain: bool
    # Residual bed WAV (first-order AmbiX), included in the stems download when present.
    bed_file: str | None = None
    channel_ordering: str = AMBIX_CHANNEL_ORDERING
    normalization: str = AMBIX_NORMALIZATION
    listener_frame: str = AMBIX_LISTENER_FRAME


@dataclass(frozen=True, slots=True)
class ManifestArtifactEntry:
    export_format: str
    status: str  # RenderStatus value
    # File (adm/ambix/iamf) or directory (stems/trajectories/raw); None if never produced.
    path: str | None
    size_bytes: int | None = None
    # Files only; directory artifacts list their member files through the objects.
    sha256: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ManifestRawStoreReference:
    path: str
    node_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionManifest:
    session_id: str
    created_ns: int
    start_time_ns: int
    end_time_ns: int
    node_ids: tuple[str, ...]
    listener_pose: ManifestListenerPose
    render_backend: str
    is_rerender: bool
    # {"extraction": {...}, "mixdown": {...}, "recording": {...}} snapshot of the config used.
    config_snapshot: dict[str, dict[str, Any]]
    objects: tuple[ManifestObjectEntry, ...]
    bed: ManifestBedInfo
    artifacts: dict[str, ManifestArtifactEntry]
    raw_store: ManifestRawStoreReference | None
    notes: tuple[str, ...] = ()
    schema_version: int = SESSION_MANIFEST_SCHEMA_VERSION
    kind: str = field(default=SESSION_MANIFEST_KIND)

    def artifact(self, export_format: str) -> ManifestArtifactEntry | None:
        return self.artifacts.get(export_format)

    def render_status_by_format(self) -> dict[str, str]:
        return {name: entry.status for name, entry in self.artifacts.items()}

    def render_errors_by_format(self) -> dict[str, str]:
        return {name: entry.error for name, entry in self.artifacts.items() if entry.error}


# ── Paths ─────────────────────────────────────────────────────────────────────

def session_manifest_path(artifacts_dir: Path, session_id: str) -> Path:
    return Path(artifacts_dir) / f"{session_id}{SESSION_MANIFEST_FILE_SUFFIX}"


def manifest_relative_path(manifest_dir: Path, target: Path) -> str:
    """Relative to the manifest dir when under it, else absolute."""
    target_resolved = Path(target).resolve()
    try:
        return target_resolved.relative_to(Path(manifest_dir).resolve()).as_posix()
    except ValueError:
        return str(target_resolved)


def resolve_manifest_path(manifest_dir: Path, stored: str) -> Path:
    stored_path = Path(stored)
    return stored_path if stored_path.is_absolute() else Path(manifest_dir) / stored_path


# ── Builders ──────────────────────────────────────────────────────────────────

def config_snapshot_from_object_recording_config(config: ObjectRecordingConfig) -> dict[str, dict[str, Any]]:
    extraction = asdict(config.extraction)
    extraction["effective_diagonal_loading_trace_relative"] = (
        config.extraction.effective_diagonal_loading_trace_relative
    )
    return {
        "extraction": extraction,
        "mixdown": asdict(config.mixdown),
        "recording": {
            "single_node_nominal_distance_m": config.single_node_nominal_distance_m,
            "export_formats": list(config.export_formats),
            "render_backend": config.render_backend,
        },
    }


# ── Serialisation ─────────────────────────────────────────────────────────────

def session_manifest_to_json_dict(manifest: SessionManifest) -> dict[str, Any]:
    document = asdict(manifest)
    document["artifacts"] = {name: asdict(entry) for name, entry in sorted(manifest.artifacts.items())}
    # asdict keeps tuples; normalise to the JSON shape (lists) the loader validates.
    return json.loads(json.dumps(document))


def write_session_manifest(manifest: SessionManifest, path: Path) -> Path:
    """Validate, then write atomically (tmp + replace) so readers never see a partial file."""
    document = session_manifest_to_json_dict(manifest)
    session_manifest_from_json_dict(document)  # round-trip validation before anything hits disk
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(document, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(temporary_path, path)
    return path


def load_session_manifest(path: Path) -> SessionManifest:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SessionManifestValidationError(f"{path}: not valid JSON ({exc})") from exc
    return session_manifest_from_json_dict(document)


def session_manifest_from_json_dict(document: Any) -> SessionManifest:
    reader = _ManifestReader(document, "manifest")
    kind = reader.string("kind")
    if kind != SESSION_MANIFEST_KIND:
        raise SessionManifestValidationError(f"manifest.kind {kind!r} != {SESSION_MANIFEST_KIND!r}")
    schema_version = reader.integer("schema_version")
    if schema_version != SESSION_MANIFEST_SCHEMA_VERSION:
        raise SessionManifestValidationError(
            f"manifest.schema_version {schema_version} unsupported (expected {SESSION_MANIFEST_SCHEMA_VERSION})"
        )
    start_time_ns = reader.integer("start_time_ns")
    end_time_ns = reader.integer("end_time_ns")
    if end_time_ns < start_time_ns:
        raise SessionManifestValidationError("manifest.end_time_ns must be >= start_time_ns")
    config_snapshot = reader.mapping("config_snapshot")
    for section_name, section in config_snapshot.items():
        if not isinstance(section, dict):
            raise SessionManifestValidationError(f"manifest.config_snapshot.{section_name} must be an object")
    artifacts_document = reader.mapping("artifacts")
    artifacts = {name: _artifact_entry(name, value) for name, value in artifacts_document.items()}
    raw_store_document = reader.optional_mapping("raw_store")
    return SessionManifest(
        session_id=reader.string("session_id"),
        created_ns=reader.integer("created_ns"),
        start_time_ns=start_time_ns,
        end_time_ns=end_time_ns,
        node_ids=reader.string_tuple("node_ids"),
        listener_pose=_listener_pose(reader.mapping("listener_pose")),
        render_backend=reader.string("render_backend"),
        is_rerender=reader.boolean("is_rerender"),
        config_snapshot=dict(config_snapshot),
        objects=tuple(
            _object_entry(_ManifestReader(item, f"manifest.objects[{index}]"))
            for index, item in enumerate(reader.sequence("objects"))
        ),
        bed=_bed_info(_ManifestReader(reader.mapping("bed"), "manifest.bed")),
        artifacts=artifacts,
        raw_store=None if raw_store_document is None else _raw_store(raw_store_document),
        notes=reader.string_tuple("notes"),
        schema_version=schema_version,
        kind=kind,
    )


def _listener_pose(document: Mapping[str, Any]) -> ManifestListenerPose:
    reader = _ManifestReader(document, "manifest.listener_pose")
    position = reader.sequence("position_site_m")
    if len(position) != 3 or not all(_is_number(value) for value in position):
        raise SessionManifestValidationError("manifest.listener_pose.position_site_m must be 3 numbers")
    return ManifestListenerPose(
        listener_id=reader.string("listener_id"),
        position_site_m=(float(position[0]), float(position[1]), float(position[2])),
        yaw_deg=reader.optional_number("yaw_deg"),
        pitch_deg=reader.optional_number("pitch_deg"),
        roll_deg=reader.optional_number("roll_deg"),
    )


def _object_entry(reader: "_ManifestReader") -> ManifestObjectEntry:
    covariance_tier = reader.optional_string("covariance_tier")
    if covariance_tier is not None:
        reader.require_member("covariance_tier", covariance_tier, {tier.value for tier in CovarianceTier})
    intervals = []
    for index, item in enumerate(reader.sequence("activity_intervals")):
        interval_reader = _ManifestReader(item, f"{reader.where}.activity_intervals[{index}]")
        start_ns, end_ns = interval_reader.integer("start_ns"), interval_reader.integer("end_ns")
        if end_ns < start_ns:
            raise SessionManifestValidationError(f"{interval_reader.where}: end_ns must be >= start_ns")
        intervals.append(ManifestActivityInterval(start_ns=start_ns, end_ns=end_ns))
    dropped_nulls = []
    for index, item in enumerate(reader.sequence("dropped_nulls")):
        null_reader = _ManifestReader(item, f"{reader.where}.dropped_nulls[{index}]")
        reason = null_reader.string("reason")
        null_reader.require_member("reason", reason, {value.value for value in DroppedNullReason})
        dropped_nulls.append(
            ManifestDroppedNull(
                interferer_source_id=null_reader.string("interferer_source_id"),
                reason=reason,
                angular_separation_deg=null_reader.number("angular_separation_deg"),
                affected_frame_count=null_reader.integer("affected_frame_count"),
            )
        )
    provenance_counts = reader.mapping("provenance_counts")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in provenance_counts.values()):
        raise SessionManifestValidationError(f"{reader.where}.provenance_counts values must be integers")
    return ManifestObjectEntry(
        source_id=reader.string("source_id"),
        track_id=reader.optional_string("track_id"),
        node_id=reader.string("node_id"),
        trajectory_origin=reader.string("trajectory_origin"),
        stem_file=reader.optional_string("stem_file"),
        trajectory_file=reader.optional_string("trajectory_file"),
        activity_intervals=tuple(intervals),
        covariance_tier=covariance_tier,
        nulled_source_ids=reader.string_tuple("nulled_source_ids"),
        dropped_nulls=tuple(dropped_nulls),
        provenance_counts={str(key): int(value) for key, value in provenance_counts.items()},
        distance_observed=reader.boolean("distance_observed"),
        label=reader.optional_string("label"),
        label_category=reader.optional_string("label_category"),
        gain_notes=reader.string_tuple("gain_notes"),
    )


def _bed_info(reader: "_ManifestReader") -> ManifestBedInfo:
    bed = ManifestBedInfo(
        ambisonic_order=reader.integer("ambisonic_order"),
        channel_count=reader.integer("channel_count"),
        mixdown_ambisonic_order=reader.integer("mixdown_ambisonic_order"),
        residual_bed_mic_domain=reader.boolean("residual_bed_mic_domain"),
        bed_file=reader.optional_string("bed_file"),
        channel_ordering=reader.string("channel_ordering"),
        normalization=reader.string("normalization"),
        listener_frame=reader.string("listener_frame"),
    )
    if bed.channel_count != (bed.ambisonic_order + 1) ** 2:
        raise SessionManifestValidationError("manifest.bed.channel_count must be (ambisonic_order + 1)^2")
    if (bed.channel_ordering, bed.normalization) != (AMBIX_CHANNEL_ORDERING, AMBIX_NORMALIZATION):
        raise SessionManifestValidationError("manifest.bed must use the AmbiX ACN/SN3D convention")
    return bed


def _artifact_entry(export_format: str, document: Any) -> ManifestArtifactEntry:
    if export_format not in OBJECT_RECORDING_EXPORT_FORMATS:
        raise SessionManifestValidationError(f"manifest.artifacts: unknown export format {export_format!r}")
    reader = _ManifestReader(document, f"manifest.artifacts.{export_format}")
    entry_format = reader.string("export_format")
    if entry_format != export_format:
        raise SessionManifestValidationError(f"{reader.where}.export_format {entry_format!r} != key")
    status = reader.string("status")
    reader.require_member("status", status, {value.value for value in RenderStatus})
    entry = ManifestArtifactEntry(
        export_format=entry_format,
        status=status,
        path=reader.optional_string("path"),
        size_bytes=reader.optional_integer("size_bytes"),
        sha256=reader.optional_string("sha256"),
        error=reader.optional_string("error"),
    )
    if entry.status == RenderStatus.COMPLETED.value and entry.path is None:
        raise SessionManifestValidationError(f"{reader.where}: completed artifact needs a path")
    if entry.status == RenderStatus.FAILED.value and not entry.error:
        raise SessionManifestValidationError(f"{reader.where}: failed artifact needs an error")
    return entry


def _raw_store(document: Mapping[str, Any]) -> ManifestRawStoreReference:
    reader = _ManifestReader(document, "manifest.raw_store")
    return ManifestRawStoreReference(path=reader.string("path"), node_ids=reader.string_tuple("node_ids"))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class _ManifestReader:
    """Typed field access with error messages naming the JSON location."""

    def __init__(self, document: Any, where: str) -> None:
        if not isinstance(document, dict):
            raise SessionManifestValidationError(f"{where} must be a JSON object")
        self._document = document
        self.where = where

    def _value(self, key: str) -> Any:
        if key not in self._document:
            raise SessionManifestValidationError(f"{self.where}.{key} is missing")
        return self._document[key]

    def _fail(self, key: str, expected: str) -> SessionManifestValidationError:
        return SessionManifestValidationError(f"{self.where}.{key} must be {expected}")

    def string(self, key: str) -> str:
        value = self._value(key)
        if not isinstance(value, str):
            raise self._fail(key, "a string")
        return value

    def optional_string(self, key: str) -> str | None:
        value = self._document.get(key)
        if value is not None and not isinstance(value, str):
            raise self._fail(key, "a string or null")
        return value

    def integer(self, key: str) -> int:
        value = self._value(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise self._fail(key, "an integer")
        return value

    def optional_integer(self, key: str) -> int | None:
        value = self._document.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            raise self._fail(key, "an integer or null")
        return value

    def number(self, key: str) -> float:
        value = self._value(key)
        if not _is_number(value):
            raise self._fail(key, "a number")
        return float(value)

    def optional_number(self, key: str) -> float | None:
        value = self._document.get(key)
        if value is not None and not _is_number(value):
            raise self._fail(key, "a number or null")
        return None if value is None else float(value)

    def boolean(self, key: str) -> bool:
        value = self._value(key)
        if not isinstance(value, bool):
            raise self._fail(key, "a boolean")
        return value

    def mapping(self, key: str) -> dict[str, Any]:
        value = self._value(key)
        if not isinstance(value, dict):
            raise self._fail(key, "an object")
        return value

    def optional_mapping(self, key: str) -> dict[str, Any] | None:
        value = self._document.get(key)
        if value is not None and not isinstance(value, dict):
            raise self._fail(key, "an object or null")
        return value

    def sequence(self, key: str) -> list[Any]:
        value = self._value(key)
        if not isinstance(value, list):
            raise self._fail(key, "a list")
        return value

    def string_tuple(self, key: str) -> tuple[str, ...]:
        values = self.sequence(key)
        if not all(isinstance(value, str) for value in values):
            raise self._fail(key, "a list of strings")
        return tuple(values)

    def require_member(self, key: str, value: str, allowed: set[str]) -> None:
        if value not in allowed:
            raise SessionManifestValidationError(f"{self.where}.{key} {value!r} not in {sorted(allowed)}")
