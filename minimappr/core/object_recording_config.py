"""Object recording contract (C1): settings keys, defaults and the frozen sub-config.

Covers the recording lifecycle cap, raw write-through storage and retention,
the offline LCMV extractor (``minimappr/object_render``), the third-order
mixdown, the enabled export formats and the render backend. Built by
``Settings.object_recording_config()``; downstream packages read this
dataclass, never the flat keys, so they carry no operational constants.

Probe C (Wave 0) set the extractor loading defaults: trace-relative diagonal
loading 1e-3 keeps nulls deep (37-50 dB median under capsule mismatch), while
target leakage into the noise covariance cancels the target at low loading, so
a leak-robust mode raises loading into the 1e-2..1e-1 band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from minimappr.core.setting_spec import SettingSpec, parse_comma_separated_names

# --- vocabulary ---------------------------------------------------------------
EXPORT_FORMAT_ADM = "adm"  # ADM BW64: first-order bed + every source as a positioned object
EXPORT_FORMAT_AMBIX = "ambix"  # 16-channel third-order AmbiX WAV (ACN/SN3D), objects encoded in
EXPORT_FORMAT_IAMF = "iamf"  # third-order IAMF scene element (ffmpeg), objects encoded in
EXPORT_FORMAT_STEMS = "stems"  # one mono WAV per extracted source + residual bed
EXPORT_FORMAT_TRAJECTORIES = "trajectories"  # per-source direction samples (JSON)
EXPORT_FORMAT_RAW = "raw"  # the per-node RF64 raw capture + frame timing
OBJECT_RECORDING_EXPORT_FORMATS: tuple[str, ...] = (
    EXPORT_FORMAT_ADM,
    EXPORT_FORMAT_AMBIX,
    EXPORT_FORMAT_IAMF,
    EXPORT_FORMAT_STEMS,
    EXPORT_FORMAT_TRAJECTORIES,
    EXPORT_FORMAT_RAW,
)

OBJECT_RENDER_BACKEND_PYTHON = "python"
# Rust port of the LCMV extractor served by the ingest sidecar (R16); selecting it
# never falls back to Python: an unreachable sidecar fails the render explicitly.
OBJECT_RENDER_BACKEND_RUST_SIDECAR = "rust_sidecar"
OBJECT_RENDER_BACKENDS: frozenset[str] = frozenset({OBJECT_RENDER_BACKEND_PYTHON, OBJECT_RENDER_BACKEND_RUST_SIDECAR})



class RecordingTrajectorySourcePolicy(StrEnum):
    """Where a recording render's source trajectories come from (``recording_render.recording_trajectory_sources``)."""

    OFFLINE_ONSET_LOCALIZER = "offline_onset_localizer"  # offline localizer over the render audio
    LIVE_TRACK = "live_track"  # positions solved live during the recording (stored trajectory points)
    LIVE_TRACK_ELSE_OFFLINE = "live_track_else_offline"  # offline only when live yields nothing (recorded)


# A 4-capsule tetra has 4 spatial degrees of freedom: one distortionless target
# constraint leaves at most 3 nulls.
TETRA_MAX_LCMV_NULLS = 3
SECONDS_PER_DAY = 86_400.0

# --- defaults -----------------------------------------------------------------
DEFAULT_OBJECT_RECORDING_MAX_DURATION_SECONDS = 300.0
DEFAULT_OBJECT_RECORDING_RAW_WRITE_THROUGH_ENABLED = True
DEFAULT_OBJECT_RECORDING_RAW_ROOT_DIR = Path("data/recordings_raw")
DEFAULT_OBJECT_RECORDING_RAW_RETENTION_DAYS = 14.0
DEFAULT_OBJECT_RECORDING_RENDERED_RETENTION_DAYS = 90.0
# 0 = keep forever: calibration bundles are curated training/replay data (owner decision 2026-12-11).
DEFAULT_CALIBRATION_BUNDLE_RETENTION_DAYS = 0.0
DEFAULT_OBJECT_EXTRACTION_STFT_SIZE = 1024
DEFAULT_OBJECT_EXTRACTION_STFT_HOP = 256
DEFAULT_OBJECT_EXTRACTION_DIAGONAL_LOADING = 1e-3
DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_ENABLED = False
DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_DIAGONAL_LOADING = 3e-2
DEFAULT_OBJECT_EXTRACTION_MAX_NULLS = TETRA_MAX_LCMV_NULLS
DEFAULT_OBJECT_EXTRACTION_POSTFILTER_FLOOR_DB = -15.0
DEFAULT_OBJECT_EXTRACTION_ACTIVITY_FADE_MS = 20.0
DEFAULT_OBJECT_RECORDING_SINGLE_NODE_NOMINAL_DISTANCE_M = 10.0
DEFAULT_OBJECT_MIXDOWN_COMMON_GAIN_DB = 0.0
DEFAULT_OBJECT_MIXDOWN_DITHER_ENABLED = True
DEFAULT_OBJECT_MIXDOWN_TARGET_LOUDNESS_LUFS = -23.0
DEFAULT_OBJECT_RECORDING_EXPORT_FORMATS = ",".join(OBJECT_RECORDING_EXPORT_FORMATS)
DEFAULT_OBJECT_RENDER_BACKEND = OBJECT_RENDER_BACKEND_PYTHON
DEFAULT_OBJECT_RECORDING_TRAJECTORY_SOURCE = RecordingTrajectorySourcePolicy.OFFLINE_ONSET_LOCALIZER.value

OBJECT_RECORDING_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "object_recording_max_duration_seconds", float, DEFAULT_OBJECT_RECORDING_MAX_DURATION_SECONDS, True,
        "Recording sessions auto-stop at this length (replaces the hard-coded 300 s cap).",
    ),
    SettingSpec(
        "object_recording_raw_write_through_enabled", bool, DEFAULT_OBJECT_RECORDING_RAW_WRITE_THROUGH_ENABLED, True,
        "Stream each node's raw capture to RF64 + frame timing while recording, so long sessions "
        "are not bounded by RAM and can be re-rendered later.",
    ),
    SettingSpec(
        "object_recording_raw_root_dir", Path, DEFAULT_OBJECT_RECORDING_RAW_ROOT_DIR, False,
        "Root of the raw write-through store (<root>/<session_id>/, calibration-bundle layout).",
    ),
    SettingSpec(
        "object_recording_raw_retention_days", float, DEFAULT_OBJECT_RECORDING_RAW_RETENTION_DAYS, True,
        "Raw captures older than this (by session end) are deleted by housekeeping.",
    ),
    SettingSpec(
        "object_recording_rendered_retention_days", float, DEFAULT_OBJECT_RECORDING_RENDERED_RETENTION_DAYS, True,
        "Rendered sessions (artifacts + row) older than this are deleted by housekeeping.",
    ),
    SettingSpec(
        "calibration_bundle_retention_days", float, DEFAULT_CALIBRATION_BUNDLE_RETENTION_DAYS, True,
        "Calibration capture bundles (bundle dir, raw store, ground truth, session row) older than "
        "this are deleted by housekeeping; 0 keeps them forever. Full cleanup always removes them.",
    ),
    SettingSpec(
        "object_extraction_stft_size", int, DEFAULT_OBJECT_EXTRACTION_STFT_SIZE, True,
        "Extractor STFT frame length in samples at capture rate (power of two).",
    ),
    SettingSpec(
        "object_extraction_stft_hop", int, DEFAULT_OBJECT_EXTRACTION_STFT_HOP, True,
        "Extractor STFT hop in samples (<= frame length).",
    ),
    SettingSpec(
        "object_extraction_diagonal_loading", float, DEFAULT_OBJECT_EXTRACTION_DIAGONAL_LOADING, True,
        "Noise-covariance diagonal loading, relative to trace(R)/M (probe C: 1e-3 keeps nulls deep).",
    ),
    SettingSpec(
        "object_extraction_leak_robust_enabled", bool, DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_ENABLED, True,
        "Use the leak-robust loading below when target energy may leak into target-silent frames.",
    ),
    SettingSpec(
        "object_extraction_leak_robust_diagonal_loading", float,
        DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_DIAGONAL_LOADING, True,
        "Trace-relative loading in leak-robust mode (probe C band 1e-2..1e-1).",
    ),
    SettingSpec(
        "object_extraction_max_nulls", int, DEFAULT_OBJECT_EXTRACTION_MAX_NULLS, True,
        "Most simultaneously active other sources the LCMV nulls (tetra limit 3); extra ones are "
        "recorded as dropped nulls in the manifest.",
    ),
    SettingSpec(
        "object_extraction_postfilter_floor_db", float, DEFAULT_OBJECT_EXTRACTION_POSTFILTER_FLOOR_DB, True,
        "Wiener post-filter gain floor (dB, <= 0); limits musical noise.",
    ),
    SettingSpec(
        "object_extraction_activity_fade_ms", float, DEFAULT_OBJECT_EXTRACTION_ACTIVITY_FADE_MS, True,
        "Raised-cosine fade at each activity-gate edge of a stem.",
    ),
    SettingSpec(
        "object_recording_single_node_nominal_distance_m", float,
        DEFAULT_OBJECT_RECORDING_SINGLE_NODE_NOMINAL_DISTANCE_M, True,
        "A single tetra observes bearing only: single-node objects carry this distance with "
        "distance_observed=False.",
    ),
    SettingSpec(
        "object_mixdown_common_gain_db", float, DEFAULT_OBJECT_MIXDOWN_COMMON_GAIN_DB, True,
        "One gain applied to bed and every object in the third-order mixdown (keeps their balance).",
    ),
    SettingSpec(
        "object_mixdown_dither_enabled", bool, DEFAULT_OBJECT_MIXDOWN_DITHER_ENABLED, True,
        "TPDF dither when quantising the mixdown to PCM.",
    ),
    SettingSpec(
        "object_mixdown_target_loudness_lufs", float, DEFAULT_OBJECT_MIXDOWN_TARGET_LOUDNESS_LUFS, True,
        "Integrated loudness the mixdown is normalised to (EBU R128 default -23 LUFS).",
    ),
    SettingSpec(
        "object_recording_export_formats", str, DEFAULT_OBJECT_RECORDING_EXPORT_FORMATS, True,
        "Comma list of rendered formats: adm, ambix, iamf, stems, trajectories, raw.",
    ),
    SettingSpec(
        "object_render_backend", str, DEFAULT_OBJECT_RENDER_BACKEND, True,
        "Object extractor: python (reference) or rust_sidecar (Rust port in the ingest sidecar; no fallback if unreachable).",
    ),
    SettingSpec(
        "object_recording_trajectory_source", str, DEFAULT_OBJECT_RECORDING_TRAJECTORY_SOURCE, True,
        "Where object trajectories come from: offline_onset_localizer (re-localize the recording), "
        "live_track (live solved positions) or live_track_else_offline.",
    ),
)

OBJECT_RECORDING_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in OBJECT_RECORDING_SETTING_SPECS)


@dataclass(frozen=True, slots=True)
class ObjectExtractionConfig:
    stft_size: int
    stft_hop: int
    diagonal_loading_trace_relative: float
    leak_robust_enabled: bool
    leak_robust_diagonal_loading_trace_relative: float
    max_nulls: int
    postfilter_floor_db: float
    activity_fade_ms: float

    @property
    def effective_diagonal_loading_trace_relative(self) -> float:
        if self.leak_robust_enabled:
            return self.leak_robust_diagonal_loading_trace_relative
        return self.diagonal_loading_trace_relative


@dataclass(frozen=True, slots=True)
class ThirdOrderMixdownConfig:
    common_gain_db: float
    dither_enabled: bool
    target_loudness_lufs: float


@dataclass(frozen=True, slots=True)
class ObjectRecordingConfig:
    max_duration_seconds: float
    raw_write_through_enabled: bool
    raw_root_dir: Path
    raw_retention_seconds: float
    rendered_retention_seconds: float
    # 0 = calibration bundles are never expired by housekeeping.
    calibration_bundle_retention_seconds: float
    extraction: ObjectExtractionConfig
    single_node_nominal_distance_m: float
    mixdown: ThirdOrderMixdownConfig
    export_formats: tuple[str, ...]
    render_backend: str
    trajectory_source: RecordingTrajectorySourcePolicy

    def format_enabled(self, export_format: str) -> bool:
        return export_format in self.export_formats


def object_recording_config_from_settings(settings) -> ObjectRecordingConfig:
    return ObjectRecordingConfig(
        max_duration_seconds=float(settings.object_recording_max_duration_seconds),
        raw_write_through_enabled=bool(settings.object_recording_raw_write_through_enabled),
        raw_root_dir=Path(settings.object_recording_raw_root_dir),
        raw_retention_seconds=float(settings.object_recording_raw_retention_days) * SECONDS_PER_DAY,
        rendered_retention_seconds=float(settings.object_recording_rendered_retention_days) * SECONDS_PER_DAY,
        calibration_bundle_retention_seconds=float(settings.calibration_bundle_retention_days) * SECONDS_PER_DAY,
        extraction=ObjectExtractionConfig(
            stft_size=int(settings.object_extraction_stft_size),
            stft_hop=int(settings.object_extraction_stft_hop),
            diagonal_loading_trace_relative=float(settings.object_extraction_diagonal_loading),
            leak_robust_enabled=bool(settings.object_extraction_leak_robust_enabled),
            leak_robust_diagonal_loading_trace_relative=float(
                settings.object_extraction_leak_robust_diagonal_loading
            ),
            max_nulls=int(settings.object_extraction_max_nulls),
            postfilter_floor_db=float(settings.object_extraction_postfilter_floor_db),
            activity_fade_ms=float(settings.object_extraction_activity_fade_ms),
        ),
        single_node_nominal_distance_m=float(settings.object_recording_single_node_nominal_distance_m),
        mixdown=ThirdOrderMixdownConfig(
            common_gain_db=float(settings.object_mixdown_common_gain_db),
            dither_enabled=bool(settings.object_mixdown_dither_enabled),
            target_loudness_lufs=float(settings.object_mixdown_target_loudness_lufs),
        ),
        export_formats=parse_comma_separated_names(settings.object_recording_export_formats),
        render_backend=str(settings.object_render_backend).strip().lower(),
        trajectory_source=RecordingTrajectorySourcePolicy(str(settings.object_recording_trajectory_source).strip().lower()),
    )


def _is_positive_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def object_recording_setting_errors(values) -> list[str]:
    """Errors for the C1 keys on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    for key in (
        "object_recording_max_duration_seconds",
        "object_recording_raw_retention_days",
        "object_recording_rendered_retention_days",
        "object_extraction_diagonal_loading",
        "object_extraction_leak_robust_diagonal_loading",
        "object_recording_single_node_nominal_distance_m",
    ):
        if not _is_positive_finite(getattr(values, key)):
            errors.append(f"{key}: must be finite and > 0")
    calibration_retention_days = getattr(values, "calibration_bundle_retention_days")
    if not (
        isinstance(calibration_retention_days, (int, float))
        and not isinstance(calibration_retention_days, bool)
        and math.isfinite(calibration_retention_days)
        and calibration_retention_days >= 0
    ):
        errors.append("calibration_bundle_retention_days: must be finite and >= 0 (0 keeps bundles forever)")
    stft_size = getattr(values, "object_extraction_stft_size")
    stft_hop = getattr(values, "object_extraction_stft_hop")
    if not (isinstance(stft_size, int) and stft_size >= 64 and stft_size & (stft_size - 1) == 0):
        errors.append("object_extraction_stft_size: must be a power of two >= 64")
    if not (isinstance(stft_hop, int) and 0 < stft_hop <= (stft_size if isinstance(stft_size, int) else 0)):
        errors.append("object_extraction_stft_hop: must be in (0, object_extraction_stft_size]")
    max_nulls = getattr(values, "object_extraction_max_nulls")
    if not (isinstance(max_nulls, int) and 0 <= max_nulls <= TETRA_MAX_LCMV_NULLS):
        errors.append(f"object_extraction_max_nulls: must be in [0, {TETRA_MAX_LCMV_NULLS}]")
    floor_db = getattr(values, "object_extraction_postfilter_floor_db")
    if not (math.isfinite(floor_db) and floor_db <= 0.0):
        errors.append("object_extraction_postfilter_floor_db: must be finite and <= 0")
    fade_ms = getattr(values, "object_extraction_activity_fade_ms")
    if not (math.isfinite(fade_ms) and fade_ms >= 0.0):
        errors.append("object_extraction_activity_fade_ms: must be finite and >= 0")
    if not math.isfinite(getattr(values, "object_mixdown_common_gain_db")):
        errors.append("object_mixdown_common_gain_db: must be finite")
    loudness = getattr(values, "object_mixdown_target_loudness_lufs")
    if not (math.isfinite(loudness) and loudness < 0.0):
        errors.append("object_mixdown_target_loudness_lufs: must be finite and < 0")
    formats = parse_comma_separated_names(getattr(values, "object_recording_export_formats"))
    unknown_formats = sorted(set(formats) - set(OBJECT_RECORDING_EXPORT_FORMATS))
    if unknown_formats:
        errors.append(
            f"object_recording_export_formats: unknown {unknown_formats}; "
            f"known {list(OBJECT_RECORDING_EXPORT_FORMATS)}"
        )
    backend = str(getattr(values, "object_render_backend")).strip().lower()
    if backend not in OBJECT_RENDER_BACKENDS:
        errors.append(f"object_render_backend: must be one of {sorted(OBJECT_RENDER_BACKENDS)}")
    trajectory_source = str(getattr(values, "object_recording_trajectory_source")).strip().lower()
    if trajectory_source not in {policy.value for policy in RecordingTrajectorySourcePolicy}:
        errors.append(
            "object_recording_trajectory_source: must be one of "
            f"{[policy.value for policy in RecordingTrajectorySourcePolicy]}"
        )
    return errors

