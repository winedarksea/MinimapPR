"""Internal Rust DSP manifest delivery types."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from minimappr.api.classifier_render_clip_contract import (
    ClassifierClipKind,
    parse_classifier_render_clip_fields,
)
from minimappr.api.journal_reader import JournalPayloadHandle
from minimappr.api.rust_localization_solve_contract import RustLocalizationSolve
from minimappr.api.rust_solve_contract_degradation import parse_rust_localization_solve_or_degrade
from minimappr.api.rust_manifest_value_coercion import (
    coerce_covariance_matrix,
    coerce_pair_tdoas,
    coerce_vec3,
    optional_bounded_float,
    optional_finite_float,
    optional_int,
    optional_nonempty_string,
    optional_nonnegative_float,
)
from minimappr.core.audio_buffer import AudioCoverageStats
from minimappr.core.time_bound_label_fanout import CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY
from minimappr.core.detector_family_config import DetectorFamily
from minimappr.models import (
    ClassificationResult,
    EnvironmentSampleIn,
    NodeSpec,
    TimeQuality,
)
from minimappr.utils.pcm_sample_codec import decode_pcm_samples, parse_pcm_sample_encoding


@dataclass(slots=True)
class LocalizedClassifierRenderRequest:
    manifest_id: str
    node: NodeSpec
    event_time_ns: int
    sample_rate_hz: int
    decoded_audio: np.ndarray
    localization_position_m: tuple[float, float, float]
    localization_confidence: float
    localization_gdop: float = float("inf")
    localization_position_covariance_m2: list[list[float]] | None = None
    localization_range_observability: float | None = None
    localization_residual_rms_seconds: float | None = None
    localization_range_projection_mode: str | None = None
    # Front-end measurements the sidecar produced; used by the python_cartesian
    # single-node solver to re-home the position solve to Python (see
    # core/rust_tdoa_solve.py). Each entry: {ch_a, ch_b, lag_seconds, confidence}.
    localization_pair_tdoas: list[dict] | None = None
    localization_steering_direction: tuple[float, float, float] | None = None
    localization_sound_speed_mps: float | None = None
    # Power-weighted mean frequency (Hz) of the reference channel reported by the
    # sidecar. Used to scale lateral covariance for low-frequency signals on the
    # single-node path (see fusion_node). Absent on un-rebuilt sidecars → None.
    localization_dominant_frequency_hz: float | None = None
    # Received level (dBFS) of the reference channel reported by the sidecar. Feeds
    # the amplitude/SNR-informed range prior on the single-node path (Phase 1c).
    # Absent on un-rebuilt sidecars → None (falls back to the config default range).
    localization_received_level_dbfs: float | None = None
    localization_method: str = "rust_dsp_worker"
    # Three-point-node outcome record (sidecar ``height_constraint``); also on a
    # heard outcome, which carries no position.
    localization_height_constraint: dict[str, Any] | None = None
    source_type: str = "raw_sensor"
    reporting_modality: Literal["localized", "omni"] = "localized"
    time_quality: TimeQuality = TimeQuality.FREE_RUNNING
    source_observation_ids: list[str] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    render_kind: str | None = None
    render_start_ns: int | None = None
    render_end_ns: int | None = None
    # What the render's audio is (classifier_render_clip_contract.py); absent
    # on the wire = a survey render of a broadband solve.
    clip_kind: ClassifierClipKind = ClassifierClipKind.SURVEY
    detector_family: DetectorFamily = DetectorFamily.BROADBAND
    clip_start_ns: int | None = None
    fallback_reason: str | None = None
    audio_quality: AudioCoverageStats | None = None
    authoritative_classification: ClassificationResult | None = None
    # The solve this render covers (``localization.solve_provenance`` + admitted
    # pairs). ``None`` for a legacy sidecar that emits no provenance.
    localization_solve: RustLocalizationSolve | None = None

    def __post_init__(self) -> None:
        # The stored observation time is the solve's packet-derived window
        # centre; a request carrying a solve with any other time would store a
        # detection at a time the solve never observed.
        if (
            self.localization_solve is not None
            and self.event_time_ns != self.localization_solve.provenance.window_center_time_ns
        ):
            raise ValueError(
                "LocalizedClassifierRenderRequest.event_time_ns must equal the solve's window_center_time_ns "
                f"({self.event_time_ns} != {self.localization_solve.provenance.window_center_time_ns})"
            )


@dataclass(frozen=True, slots=True)
class JournalCursorUpdate:
    journal_id: str
    stream_key: str
    journal_epoch: int
    journal_sequence: int


@dataclass(frozen=True, slots=True)
class LocalizedRenderManifestBundle:
    request: LocalizedClassifierRenderRequest
    cursor_updates: tuple[JournalCursorUpdate, ...]


def manifest_source_key(manifest_payload: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    source_handles = manifest_payload.get("source_handles")
    if not isinstance(source_handles, list):
        return ()
    key_parts: list[tuple[Any, ...]] = []
    for handle_payload in source_handles:
        if not isinstance(handle_payload, dict):
            return ()
        key_parts.append(
            (
                int(handle_payload.get("journal_epoch") or 0),
                str(handle_payload.get("stream_key") or ""),
                str(handle_payload.get("segment_id") or ""),
                int(handle_payload.get("payload_offset_bytes") or handle_payload.get("body_offset_bytes") or 0),
                int(handle_payload.get("payload_length_bytes") or handle_payload.get("body_length_bytes") or 0),
            )
        )
    return tuple(key_parts)


def load_localized_render_manifest_bundle(
    *,
    manifest_payload: dict[str, Any],
    journal_streams_dir: Path | None = None,
    paired_classifier_manifest_payload: dict[str, Any] | None = None,
) -> LocalizedRenderManifestBundle:
    source_handles_payload = manifest_payload.get("source_handles")
    if not isinstance(source_handles_payload, list) or not source_handles_payload:
        raise ValueError("Rust DSP manifest omitted source_handles")

    derived_handle_payload = manifest_payload.get("derived_handle")
    if derived_handle_payload is None and paired_classifier_manifest_payload is not None:
        derived_handle_payload = paired_classifier_manifest_payload.get("derived_handle")
    if not isinstance(derived_handle_payload, dict):
        raise ValueError("Rust DSP manifest omitted derived_handle")

    classifier_render_payload = manifest_payload.get("classifier_render")
    if classifier_render_payload is None and paired_classifier_manifest_payload is not None:
        classifier_render_payload = paired_classifier_manifest_payload.get("classifier_render")
    if not isinstance(classifier_render_payload, dict):
        raise ValueError("Rust DSP manifest omitted classifier_render payload")

    birdnet_payload = manifest_payload.get("birdnet")
    if birdnet_payload is None and paired_classifier_manifest_payload is not None:
        birdnet_payload = paired_classifier_manifest_payload.get("birdnet")
    birdnet_payload = birdnet_payload if isinstance(birdnet_payload, dict) else {}
    render_kind = optional_nonempty_string(classifier_render_payload.get("render_kind"))
    clip_fields = parse_classifier_render_clip_fields(classifier_render_payload)
    fallback_reason = optional_nonempty_string(
        birdnet_payload.get("fallback_reason")
        or classifier_render_payload.get("fallback_reason")
    )
    authoritative_classification = _load_authoritative_classification(birdnet_payload)
    manifest_id = str(manifest_payload.get("manifest_id") or "")
    if not manifest_id and paired_classifier_manifest_payload is not None:
        manifest_id = str(paired_classifier_manifest_payload.get("manifest_id") or "")

    node_context_payload = manifest_payload.get("node_context")
    if not isinstance(node_context_payload, dict):
        raise ValueError("Rust DSP manifest omitted in-memory source node_context")
    # Parsed before the source context: a solve's window centre is the stored
    # time, so only a legacy (no-provenance) manifest needs node_context.toa_ns.
    localization_payload = manifest_payload.get("localization")
    localization_solve, solve_contract_violation = parse_rust_localization_solve_or_degrade(
        localization_payload, manifest_id=manifest_id
    )
    if solve_contract_violation is not None:
        # None of the broken solve's numbers are trusted; omni at the node.
        localization_payload = None
        fallback_reason = solve_contract_violation
    node, event_time_ns, source_type, time_quality, environment = load_source_context_from_channel_manifest(
        node_context_payload,
        solve_window_center_time_ns=(
            localization_solve.provenance.window_center_time_ns if localization_solve is not None else None
        ),
    )
    derived_handle = JournalPayloadHandle.from_mapping(derived_handle_payload, journal_streams_dir=journal_streams_dir)
    # Prefer inline base64 PCM from the SSE manifest (memory-only path, no disk read).
    # Fall back to reading the derived_handle segment_path for disk-backed (spool) consumers.
    raw_render_bytes_b64 = manifest_payload.get("raw_render_bytes")
    if raw_render_bytes_b64 is None and paired_classifier_manifest_payload is not None:
        raw_render_bytes_b64 = paired_classifier_manifest_payload.get("raw_render_bytes")
    decoded_audio = _decode_classifier_render_audio(
        derived_handle, classifier_render_payload, raw_render_bytes_b64
    )
    coverage_payload = manifest_payload.get("coverage_stats")
    if coverage_payload is None and paired_classifier_manifest_payload is not None:
        coverage_payload = paired_classifier_manifest_payload.get("coverage_stats")
    audio_quality = _load_audio_coverage_stats(coverage_payload)

    if isinstance(localization_payload, dict) and isinstance(localization_payload.get("position_m"), list):
        localization_fields = sidecar_localization_request_fields(localization_payload)
        # The render's audio modality: an omni fallback render is omni PCM. The
        # retained solve is kept; the handoff decides its spatial status
        # (core/handoff_spatial_status.py: a qualified srp_phat bearing is gated
        # like a localized render, anything else is placed at the node).
        reporting_modality: Literal["localized", "omni"] = (
            "omni"
            if render_kind == "birdnet_omni_fallback" or fallback_reason is not None
            else "localized"
        )
    else:
        if node.position_m is None:
            raise ValueError("Standalone classifier render manifest requires node.position_m")
        localization_fields = {
            "localization_position_m": tuple(float(value) for value in node.position_m),
            "localization_confidence": 0.0,
            "localization_method": "rust_classifier_render_fallback",
        }
        reporting_modality = "omni"

    if isinstance(localization_payload, dict) and isinstance(localization_payload.get("height_constraint"), dict):
        localization_fields["localization_height_constraint"] = localization_payload["height_constraint"]
    cursor_updates = _resolve_cursor_updates(source_handles_payload, journal_streams_dir)
    return LocalizedRenderManifestBundle(
        request=LocalizedClassifierRenderRequest(
            manifest_id=manifest_id,
            node=node,
            event_time_ns=event_time_ns,
            sample_rate_hz=int(classifier_render_payload.get("sample_rate_hz") or 0),
            decoded_audio=decoded_audio,
            **localization_fields,
            source_type=source_type,
            reporting_modality=reporting_modality,
            time_quality=time_quality,
            environment=environment,
            render_kind=render_kind or optional_nonempty_string(
                birdnet_payload.get("spatial_blend_mode")
            ),
            render_start_ns=optional_int(classifier_render_payload.get("render_start_ns")),
            render_end_ns=optional_int(classifier_render_payload.get("render_end_ns")),
            clip_kind=clip_fields.clip_kind,
            detector_family=clip_fields.detector_family,
            clip_start_ns=clip_fields.clip_start_ns,
            fallback_reason=fallback_reason,
            audio_quality=audio_quality,
            authoritative_classification=authoritative_classification,
            localization_solve=localization_solve,
        ),
        cursor_updates=cursor_updates,
    )


def sidecar_localization_request_fields(localization_payload: dict[str, Any]) -> dict[str, Any]:
    """``LocalizedClassifierRenderRequest`` localization keywords from a manifest's
    ``localization`` block (which must carry ``position_m``)."""
    return {
        "localization_position_m": tuple(float(value) for value in localization_payload["position_m"]),
        "localization_confidence": float(localization_payload.get("confidence") or 0.0),
        "localization_position_covariance_m2": coerce_covariance_matrix(
            localization_payload.get("position_covariance_m2")
        ),
        "localization_range_observability": optional_bounded_float(localization_payload.get("range_observability")),
        "localization_residual_rms_seconds": optional_nonnegative_float(
            localization_payload.get("residual_rms_seconds")
        ),
        "localization_range_projection_mode": optional_nonempty_string(
            localization_payload.get("range_projection_mode")
        ),
        "localization_method": str(
            localization_payload.get("resolved_algorithm")
            or localization_payload.get("attempted_algorithm")
            or "rust_dsp_worker"
        ),
        "localization_pair_tdoas": coerce_pair_tdoas(localization_payload.get("pair_tdoas")),
        "localization_steering_direction": coerce_vec3(localization_payload.get("steering_direction")),
        "localization_sound_speed_mps": optional_nonnegative_float(localization_payload.get("sound_speed_mps")),
        "localization_dominant_frequency_hz": optional_nonnegative_float(
            localization_payload.get("dominant_frequency_hz")
        ),
        "localization_received_level_dbfs": optional_finite_float(localization_payload.get("received_level_dbfs")),
    }


def _load_audio_coverage_stats(payload: Any) -> AudioCoverageStats | None:
    if not isinstance(payload, dict):
        return None
    per_channel = payload.get("per_channel")
    if isinstance(per_channel, list):
        stats = [
            _audio_coverage_stats_from_mapping(item)
            for item in per_channel
            if isinstance(item, dict)
        ]
        stats = [item for item in stats if item is not None]
        if stats:
            return max(stats, key=lambda item: (item.missing_ratio, item.max_gap_seconds))
    return _audio_coverage_stats_from_mapping(payload)


def _audio_coverage_stats_from_mapping(payload: dict[str, Any]) -> AudioCoverageStats | None:
    try:
        sample_count = int(payload.get("sample_count") or 0)
        covered_samples = int(payload.get("covered_samples") or 0)
        missing_samples = int(payload.get("missing_samples") or 0)
        coverage_ratio = float(payload.get("coverage_ratio") or 0.0)
        missing_ratio = float(payload.get("missing_ratio") or 0.0)
        max_gap_samples = int(payload.get("max_gap_samples") or 0)
        max_gap_seconds = float(payload.get("max_gap_seconds") or 0.0)
    except (TypeError, ValueError):
        return None
    return AudioCoverageStats(
        sample_count=sample_count,
        covered_samples=covered_samples,
        missing_samples=missing_samples,
        coverage_ratio=coverage_ratio,
        missing_ratio=missing_ratio,
        max_gap_samples=max_gap_samples,
        max_gap_seconds=max_gap_seconds,
        warning=bool(payload.get("warning")),
        degraded=bool(payload.get("degraded")),
    )


def _load_authoritative_classification(
    birdnet_payload: dict[str, Any],
) -> ClassificationResult | None:
    label = str(birdnet_payload.get("label") or "").strip()
    if not label:
        return None

    confidence = birdnet_payload.get("label_confidence")
    if confidence is None:
        confidence = birdnet_payload.get("confidence")
    try:
        parsed_confidence = float(confidence)
    except (TypeError, ValueError):
        parsed_confidence = 0.0
    parsed_confidence = min(1.0, max(0.0, parsed_confidence))

    parsed_scores: dict[str, float] = {}
    scores_payload = birdnet_payload.get("scores")
    if isinstance(scores_payload, dict):
        for raw_label, raw_score in scores_payload.items():
            try:
                parsed_scores[str(raw_label)] = float(raw_score)
            except (TypeError, ValueError):
                continue

    features: dict[str, Any] = {}
    helper_features = birdnet_payload.get("features")
    if isinstance(helper_features, dict):
        features.update(helper_features)
    # Helper protocol v2 per-segment rows (times from the clip's first sample),
    # already validated by the sidecar's protocol negotiation: several
    # time-bound labels per render (core/time_bound_label_fanout.py).
    segment_rows_payload = birdnet_payload.get("segment_rows")
    if segment_rows_payload is not None:
        if not isinstance(segment_rows_payload, list) or not all(isinstance(row, dict) for row in segment_rows_payload):
            raise ValueError("Rust DSP manifest birdnet.segment_rows must be a list of objects")
        if segment_rows_payload:
            features[CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY] = [dict(row) for row in segment_rows_payload]
    classifier_source_node = birdnet_payload.get("classifier_source_node")
    if classifier_source_node is not None:
        features["rust_classifier_source_node"] = str(classifier_source_node)

    return ClassificationResult(
        label=label,
        confidence=parsed_confidence,
        scores=parsed_scores,
        features=features,
    )


def load_source_context_from_channel_manifest(
    node_context: dict[str, Any],
    *,
    solve_window_center_time_ns: int | None,
) -> tuple[NodeSpec, int, str, TimeQuality, dict[str, Any]]:
    """Reconstruct source context from node_context embedded in memory-path manifests.

    The event time is packet-derived only: the solve's window centre, else
    (legacy manifest) ``toa_ns``. Receipt time (``tor_ns``) is never
    substituted: it can sit seconds away from when the sound arrived.
    """
    node = NodeSpec.model_validate(node_context["node"])
    event_time_ns = solve_window_center_time_ns
    if event_time_ns is None:
        toa_ns = node_context.get("toa_ns")
        if not toa_ns:
            raise ValueError("Rust DSP manifest carries no packet-derived time (node_context.toa_ns)")
        event_time_ns = int(toa_ns)
    source_type = str(node_context.get("source_type") or "raw_sensor")
    time_quality_str = str(node_context.get("time_quality") or "free_running")
    try:
        time_quality = TimeQuality(time_quality_str)
    except ValueError:
        time_quality = TimeQuality.FREE_RUNNING
    environment_payload = node_context.get("environment")
    environment: EnvironmentSampleIn | None = None
    if isinstance(environment_payload, dict):
        sample_payload = dict(environment_payload)
        sample_payload.setdefault("timestamp_ns", event_time_ns)
        try:
            environment = EnvironmentSampleIn.model_validate(sample_payload)
        except Exception:  # noqa: BLE001
            environment = None
    return (node, event_time_ns, source_type, time_quality, _environment_summary(environment))


def _decode_classifier_render_audio(
    derived_handle: JournalPayloadHandle,
    classifier_render_payload: dict[str, Any],
    raw_render_bytes_b64: str | None = None,
) -> np.ndarray:
    # pcm16le (legacy) or f32le (`classifier_render_f32le_enabled`, plan 4E); unknown raises.
    sample_encoding = parse_pcm_sample_encoding(str(classifier_render_payload.get("sample_format") or ""))

    channels = int(classifier_render_payload.get("channels") or 1)
    if channels < 1:
        raise ValueError("Classifier render channels must be >= 1")

    if raw_render_bytes_b64 is not None:
        # Memory-only path: PCM bytes are inline in the SSE manifest (no disk read).
        raw_payload = base64.b64decode(raw_render_bytes_b64)
    else:
        # Disk-backed path: read from the derived_handle segment file (spool consumer).
        raw_payload = derived_handle.read_bytes()

    decoded = decode_pcm_samples(raw_payload, sample_encoding)
    if decoded.size % channels != 0:
        raise ValueError("Classifier render payload length is not aligned to the channel count")
    if channels == 1:
        return decoded
    return decoded.reshape((-1, channels)).mean(axis=1)


def _resolve_cursor_updates(
    source_handles_payload: list[dict[str, Any]],
    journal_streams_dir: Path | None,
) -> tuple[JournalCursorUpdate, ...]:
    latest_by_stream: dict[str, JournalCursorUpdate] = {}
    for handle_payload in source_handles_payload:
        handle = JournalPayloadHandle.from_mapping(handle_payload, journal_streams_dir=journal_streams_dir)
        cursor_update = _lookup_cursor_update(handle, journal_streams_dir)
        existing = latest_by_stream.get(cursor_update.stream_key)
        if existing is None or _cursor_update_is_newer(existing, cursor_update):
            latest_by_stream[cursor_update.stream_key] = cursor_update
    return tuple(latest_by_stream.values())


def _lookup_cursor_update(
    handle: JournalPayloadHandle,
    journal_streams_dir: Path,
) -> JournalCursorUpdate:
    # Memory-path manifests use virtual segment IDs ("seg-mem-{epoch}-{seq}").
    # Synthesize the cursor update from the segment_id.
    if handle.segment_id.startswith("seg-mem-"):
        parts = handle.segment_id.split("-")
        # Format: seg-mem-{epoch:020}-{sequence:020} → parts[2]=epoch, parts[3]=sequence
        try:
            epoch = int(parts[2]) if len(parts) > 2 else handle.journal_epoch
            sequence = int(parts[3]) if len(parts) > 3 else 0
        except (ValueError, IndexError):
            epoch = handle.journal_epoch
            sequence = 0
        return JournalCursorUpdate(
            journal_id=handle.segment_id,
            stream_key=handle.stream_key,
            journal_epoch=epoch,
            journal_sequence=sequence,
        )
    raise ValueError(
        f"Unsupported persisted source handle for {handle.stream_key}/{handle.segment_id}"
    )


def _cursor_update_is_newer(existing: JournalCursorUpdate, candidate: JournalCursorUpdate) -> bool:
    if candidate.journal_epoch != existing.journal_epoch:
        return candidate.journal_epoch > existing.journal_epoch
    return candidate.journal_sequence > existing.journal_sequence


def _environment_summary(environment: EnvironmentSampleIn | None) -> dict[str, Any]:
    if environment is None:
        return {}
    return {
        "temperature_c": environment.temperature_c,
        "humidity_fraction": environment.humidity_fraction,
        "pressure_pa": environment.pressure_pa,
        "wind_speed_mps": environment.wind_speed_mps,
        "wind_dir_deg": environment.wind_dir_deg,
        "solar_lux": environment.solar_lux,
        "metadata": dict(environment.metadata),
    }
