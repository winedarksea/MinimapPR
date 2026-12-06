"""Typed parse of the sidecar's per-solve provenance (``localization.solve_provenance``)
and admitted ``pair_tdoas``, exactly per ``docs/localization_solve_contract.md``.

The wire shapes are owned by ``minimappr-core/src/localization_sensor_entry.rs``;
this module mirrors them field for field. A manifest without
``solve_provenance`` is a legacy manifest and parses to ``None``. A manifest
that carries one but breaks the contract (missing field, unknown enum value,
an index outside ``sensors``) raises ``SolveContractError``: a half-understood
solve must never reach geometry, because every index in it is meaningful only
against this solve's own ``sensors`` list.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from minimappr.api.rust_solve_contract_readers import (  # noqa: F401  (SolveContractError re-exported)
    SolveContractError,
    _require_mapping,
    _require_key,
    _require_list,
    _require_int,
    _optional_int,
    _require_sensor_index,
    _require_finite_float,
    _optional_finite_float,
    _require_nonempty_string,
    _optional_string,
    _require_enum,
    _require_vec3,
)
from minimappr.core.detector_family_config import DetectorFamily

# 2 added the detector-family attempt kinds, ``detector_family`` and
# ``onset_cluster``; a v1 manifest still parses (broadband, no onset cluster).
SOLVE_PROVENANCE_SCHEMA_VERSION = 2
SUPPORTED_SOLVE_PROVENANCE_SCHEMA_VERSIONS = frozenset({1, 2})
SOLVE_PROVENANCE_FIELD = "solve_provenance"


class SolveAttemptKind(StrEnum):
    EVENT_TRIGGER_ABSOLUTE_RMS = "event_trigger_absolute_rms"
    EVENT_TRIGGER_NOISE_FLOOR_RELATIVE = "event_trigger_noise_floor_relative"
    SCHEDULED_CLASSIFIER_RENDER = "scheduled_classifier_render"
    NOT_ATTEMPTED = "not_attempted"
    # Schema 2 (detector families, use-case plan 0A).
    EVENT_TRIGGER_IMPULSE = "event_trigger_impulse"
    EVENT_TRIGGER_SUSTAINED_NARROWBAND = "event_trigger_sustained_narrowband"
    # May update a track but never start one.
    CONTINUOUS_SOURCE_CADENCE = "continuous_source_cadence"
    # One cluster of an onset-clustered window; ``onset_cluster`` says which.
    ONSET_CLUSTER = "onset_cluster"


# Same set as Rust ``SolveAttemptKind::is_event_triggered``: these may start a
# provisional track; cadence solves and scheduled renders may not.
EVENT_TRIGGERED_ATTEMPT_KINDS = frozenset(
    {
        SolveAttemptKind.EVENT_TRIGGER_ABSOLUTE_RMS,
        SolveAttemptKind.EVENT_TRIGGER_NOISE_FLOOR_RELATIVE,
        SolveAttemptKind.EVENT_TRIGGER_IMPULSE,
        SolveAttemptKind.EVENT_TRIGGER_SUSTAINED_NARROWBAND,
        SolveAttemptKind.ONSET_CLUSTER,
    }
)


class OnsetClusterStatus(StrEnum):
    ACCEPTED = "accepted"
    TENTATIVE = "tentative"
    ECHO = "echo"


class SolveBufferScope(StrEnum):
    NODE_LOCAL = "node_local"
    EXPLICIT_CLUSTER = "explicit_cluster"
    AUTOMATIC_SITE_CLUSTER = "automatic_site_cluster"


class NodeLocalRoutingReason(StrEnum):
    NODE_ARRAY_GEOMETRY_UNUSABLE = "node_array_geometry_unusable"
    NODE_POSITION_UNTRUSTED_NO_OVERRIDE = "node_position_untrusted_no_override"
    EXPLICIT_CLUSTER_INCOMPLETE = "explicit_cluster_incomplete"
    EXPLICIT_CLUSTER_BELOW_MINIMUM_SENSORS = "explicit_cluster_below_minimum_sensors"
    NODE_CHANNELS_MISSING_FROM_EXPLICIT_CLUSTER = "node_channels_missing_from_explicit_cluster"


class CoordinateFrameKind(StrEnum):
    SITE_ENU = "site_enu"
    SIDECAR_AUTOMATIC_ENU = "sidecar_automatic_enu"
    EXPLICIT_CLUSTER_POSITIONS = "explicit_cluster_positions"
    NODE_BODY = "node_body"


class CoordinateProjection(StrEnum):
    FLAT_WGS84_SERIES = "flat_wgs84_series"
    GEODETIC_ECEF_ENU = "geodetic_ecef_enu"


class SensorPositionSource(StrEnum):
    OPERATOR_OVERRIDE = "operator_override"
    STATIONARY_ESTIMATE = "stationary_estimate"
    REPORTED_GPS = "reported_gps"
    FALLBACK_STATIC = "fallback_static"
    EXPLICIT_CLUSTER_MANIFEST = "explicit_cluster_manifest"
    NODE_BODY_OFFSET = "node_body_offset"


class NodeTimeQuality(StrEnum):
    GPS_LOCKED = "gps_locked"
    GPS_HOLDOVER = "gps_holdover"
    NTP_DISCIPLINED = "ntp_disciplined"
    FREE_RUNNING = "free_running"
    UNKNOWN = "unknown"


class SolveExclusionReason(StrEnum):
    SAMPLE_RATE_MISMATCH = "sample_rate_mismatch"
    PAIR_BASELINE_BELOW_MINIMUM = "pair_baseline_below_minimum"
    COVERAGE_BELOW_THRESHOLD = "coverage_below_threshold"
    TIMELINE_RESIDUAL_OVER_LIMIT = "timeline_residual_over_limit"
    CROSS_NODE_CLOCK_UNTRUSTED = "cross_node_clock_untrusted"
    NODE_POSITION_UNTRUSTED_NO_OVERRIDE = "node_position_untrusted_no_override"
    NODE_ARRAY_GEOMETRY_UNUSABLE = "node_array_geometry_unusable"
    MAX_SOLVE_SENSORS_EXCEEDED = "max_solve_sensors_exceeded"


@dataclass(frozen=True, slots=True)
class GeodeticOrigin:
    lat: float
    lon: float
    alt_m: float


@dataclass(frozen=True, slots=True)
class SolveCoordinateFrame:
    frame_id: str | None
    kind: CoordinateFrameKind
    origin: GeodeticOrigin | None
    projection: CoordinateProjection | None


@dataclass(frozen=True, slots=True)
class SolveSensorEntry:
    sensor_id: str
    node_id: str
    node_channel_index: int
    position_m: tuple[float, float, float]
    sample_rate_hz: int
    position_source: SensorPositionSource
    position_std_m: float | None
    clock_source: NodeTimeQuality
    clock_domain: str
    clock_offset_std_s: float | None


@dataclass(frozen=True, slots=True)
class ExcludedSensor:
    sensor_index: int
    sensor_id: str
    reason: SolveExclusionReason


@dataclass(frozen=True, slots=True)
class ExcludedSensorPair:
    sensor_index_a: int
    sensor_index_b: int
    reason: SolveExclusionReason


@dataclass(frozen=True, slots=True)
class NodeTimingEvidence:
    node_id: str
    time_quality: NodeTimeQuality
    clock_offset_std_s: float | None
    timeline_residual_ns: int | None
    last_timestamp_step_ns: int | None
    timestamp_step_count: int
    # Buffer timeline corrections (minimappr-core timeline_discipline.rs);
    # absent from manifests written before them, read as 0.
    timeline_step_reanchor_count: int = 0
    timeline_drift_slew_count: int = 0


@dataclass(frozen=True, slots=True)
class OnsetClusterProvenance:
    """``solve_provenance.onset_cluster``; siblings share ``analysis_window_id``."""

    cluster_id: str
    analysis_window_id: str
    cluster_index: int
    sibling_cluster_count: int
    status: OnsetClusterStatus
    onset_time_ns: int
    member_count: int
    independent_onset_count: int
    band_min_hz: float
    band_max_hz: float
    analysis_window_start_ns: int
    analysis_window_end_ns: int
    loudest_node_id: str | None


@dataclass(frozen=True, slots=True)
class SolveProvenance:
    schema_version: int
    solve_id: str
    attempt_kind: SolveAttemptKind
    buffer_scope: SolveBufferScope
    cluster_id: str | None
    reporting_node_id: str
    # Why the reporter solved node-local; None for cluster solves.
    node_local_routing_reason: NodeLocalRoutingReason | None
    coordinate_frame: SolveCoordinateFrame
    layout_revision: int
    geometry_push_revision: int | None
    sensors: tuple[SolveSensorEntry, ...]
    active_sensor_indices: tuple[int, ...]
    excluded_sensors: tuple[ExcludedSensor, ...]
    excluded_pairs: tuple[ExcludedSensorPair, ...]
    node_timing: tuple[NodeTimingEvidence, ...]
    window_center_time_ns: int
    window_seconds: float
    solve_sample_rate_hz: int
    # Schema 2; a v1 manifest reads as broadband with no onset cluster.
    detector_family: DetectorFamily = DetectorFamily.BROADBAND
    onset_cluster: OnsetClusterProvenance | None = None

    @property
    def ordered_sensor_ids(self) -> list[str]:
        return [sensor.sensor_id for sensor in self.sensors]


@dataclass(frozen=True, slots=True)
class AdmittedPairTdoa:
    """One admitted pair; ``ch_a``/``ch_b`` index ``SolveProvenance.sensors``.

    ``lag_seconds`` is arrival at ``ch_a`` minus arrival at ``ch_b``.
    """

    ch_a: int
    ch_b: int
    lag_seconds: float
    confidence: float
    delay_samples: float | None
    is_cross_node: bool | None
    timing_uncertainty_seconds: float | None


@dataclass(frozen=True, slots=True)
class RustLocalizationSolve:
    """A solve's provenance together with the pairs it admitted."""

    provenance: SolveProvenance
    admitted_pair_tdoas: tuple[AdmittedPairTdoa, ...]

    def contributing_sensor_indices(self) -> list[int]:
        """Sensors whose audio entered an admitted pair, in solve order.

        A solve that admitted no pairs (e.g. not attempted) reports its active
        sensors instead, so the record still names the audio it considered.
        """
        if not self.admitted_pair_tdoas:
            return sorted(set(self.provenance.active_sensor_indices))
        return sorted({pair.ch_a for pair in self.admitted_pair_tdoas} | {pair.ch_b for pair in self.admitted_pair_tdoas})


def parse_rust_localization_solve(localization_payload: Any) -> RustLocalizationSolve | None:
    """Parse ``localization.solve_provenance`` + ``pair_tdoas``; ``None`` for a legacy manifest."""
    if not isinstance(localization_payload, dict) or SOLVE_PROVENANCE_FIELD not in localization_payload:
        return None
    provenance = parse_solve_provenance(localization_payload[SOLVE_PROVENANCE_FIELD])
    admitted_pair_tdoas = parse_admitted_pair_tdoas(
        localization_payload.get("pair_tdoas") or [],
        sensor_count=len(provenance.sensors),
    )
    return RustLocalizationSolve(provenance=provenance, admitted_pair_tdoas=admitted_pair_tdoas)


def parse_solve_provenance(payload: Any) -> SolveProvenance:
    mapping = _require_mapping(payload, "solve_provenance")
    schema_version = _require_int(mapping, "schema_version")
    if schema_version not in SUPPORTED_SOLVE_PROVENANCE_SCHEMA_VERSIONS:
        raise SolveContractError(
            f"solve_provenance.schema_version {schema_version} is not supported "
            f"(expected one of {sorted(SUPPORTED_SOLVE_PROVENANCE_SCHEMA_VERSIONS)})"
        )
    sensors = tuple(
        _parse_sensor_entry(entry, f"sensors[{index}]")
        for index, entry in enumerate(_require_list(mapping, "sensors"))
    )
    sensor_count = len(sensors)
    if len({sensor.sensor_id for sensor in sensors}) != sensor_count:
        raise SolveContractError("solve_provenance.sensors repeats a sensor_id")
    active_sensor_indices = tuple(
        _require_sensor_index(value, sensor_count, f"active_sensor_indices[{position}]")
        for position, value in enumerate(_require_list(mapping, "active_sensor_indices"))
    )
    return SolveProvenance(
        schema_version=schema_version,
        solve_id=_require_nonempty_string(mapping, "solve_id"),
        attempt_kind=_require_enum(mapping, "attempt_kind", SolveAttemptKind),
        buffer_scope=_require_enum(mapping, "buffer_scope", SolveBufferScope),
        cluster_id=_optional_string(mapping, "cluster_id"),
        reporting_node_id=_require_nonempty_string(mapping, "reporting_node_id"),
        node_local_routing_reason=(
            None
            if _require_key(mapping, "node_local_routing_reason") is None
            else _require_enum(mapping, "node_local_routing_reason", NodeLocalRoutingReason)
        ),
        coordinate_frame=_parse_coordinate_frame(_require_key(mapping, "coordinate_frame")),
        layout_revision=_require_int(mapping, "layout_revision"),
        geometry_push_revision=_optional_int(mapping, "geometry_push_revision"),
        sensors=sensors,
        active_sensor_indices=active_sensor_indices,
        excluded_sensors=tuple(
            _parse_excluded_sensor(entry, sensor_count, f"excluded_sensors[{index}]")
            for index, entry in enumerate(_require_list(mapping, "excluded_sensors"))
        ),
        excluded_pairs=tuple(
            _parse_excluded_pair(entry, sensor_count, f"excluded_pairs[{index}]")
            for index, entry in enumerate(_require_list(mapping, "excluded_pairs"))
        ),
        node_timing=tuple(
            _parse_node_timing(entry, f"node_timing[{index}]")
            for index, entry in enumerate(_require_list(mapping, "node_timing"))
        ),
        window_center_time_ns=_require_int(mapping, "window_center_time_ns"),
        window_seconds=_require_finite_float(mapping, "window_seconds"),
        solve_sample_rate_hz=_require_int(mapping, "solve_sample_rate_hz"),
        detector_family=(
            DetectorFamily.BROADBAND
            if mapping.get("detector_family") is None
            else _require_enum(mapping, "detector_family", DetectorFamily)
        ),
        onset_cluster=(
            None if mapping.get("onset_cluster") is None else _parse_onset_cluster(mapping["onset_cluster"])
        ),
    )


def _parse_onset_cluster(payload: Any) -> OnsetClusterProvenance:
    context = "onset_cluster"
    mapping = _require_mapping(payload, context)
    return OnsetClusterProvenance(
        cluster_id=_require_nonempty_string(mapping, "cluster_id", context),
        analysis_window_id=_require_nonempty_string(mapping, "analysis_window_id", context),
        cluster_index=_require_int(mapping, "cluster_index", context),
        sibling_cluster_count=_require_int(mapping, "sibling_cluster_count", context),
        status=_require_enum(mapping, "status", OnsetClusterStatus, context),
        onset_time_ns=_require_int(mapping, "onset_time_ns", context),
        member_count=_require_int(mapping, "member_count", context),
        independent_onset_count=_require_int(mapping, "independent_onset_count", context),
        band_min_hz=_require_finite_float(mapping, "band_min_hz", context),
        band_max_hz=_require_finite_float(mapping, "band_max_hz", context),
        analysis_window_start_ns=_require_int(mapping, "analysis_window_start_ns", context),
        analysis_window_end_ns=_require_int(mapping, "analysis_window_end_ns", context),
        loudest_node_id=_optional_string(mapping, "loudest_node_id", context),
    )


def parse_admitted_pair_tdoas(payload: Any, *, sensor_count: int) -> tuple[AdmittedPairTdoa, ...]:
    if not isinstance(payload, list):
        raise SolveContractError("localization.pair_tdoas must be a list")
    pairs: list[AdmittedPairTdoa] = []
    for index, entry in enumerate(payload):
        context = f"pair_tdoas[{index}]"
        mapping = _require_mapping(entry, context)
        ch_a = _require_sensor_index(_require_key(mapping, "ch_a", context), sensor_count, f"{context}.ch_a")
        ch_b = _require_sensor_index(_require_key(mapping, "ch_b", context), sensor_count, f"{context}.ch_b")
        if ch_a == ch_b:
            raise SolveContractError(f"{context} pairs sensor {ch_a} with itself")
        is_cross_node = mapping.get("is_cross_node")
        if is_cross_node is not None and not isinstance(is_cross_node, bool):
            raise SolveContractError(f"{context}.is_cross_node must be a bool")
        pairs.append(
            AdmittedPairTdoa(
                ch_a=ch_a,
                ch_b=ch_b,
                lag_seconds=_require_finite_float(mapping, "lag_seconds", context),
                confidence=_require_finite_float(mapping, "confidence", context),
                delay_samples=_optional_finite_float(mapping, "delay_samples", context),
                is_cross_node=is_cross_node,
                timing_uncertainty_seconds=_optional_finite_float(mapping, "timing_uncertainty_seconds", context),
            )
        )
    return tuple(pairs)


def _parse_coordinate_frame(payload: Any) -> SolveCoordinateFrame:
    context = "coordinate_frame"
    mapping = _require_mapping(payload, context)
    origin_payload = _require_key(mapping, "origin", context)
    origin = None
    if origin_payload is not None:
        origin_mapping = _require_mapping(origin_payload, f"{context}.origin")
        origin = GeodeticOrigin(
            lat=_require_finite_float(origin_mapping, "lat", f"{context}.origin"),
            lon=_require_finite_float(origin_mapping, "lon", f"{context}.origin"),
            alt_m=_require_finite_float(origin_mapping, "alt_m", f"{context}.origin"),
        )
    projection = None
    if _require_key(mapping, "projection", context) is not None:
        projection = _require_enum(mapping, "projection", CoordinateProjection, context)
    return SolveCoordinateFrame(
        frame_id=_optional_string(mapping, "frame_id", context),
        kind=_require_enum(mapping, "kind", CoordinateFrameKind, context),
        origin=origin,
        projection=projection,
    )


def _parse_sensor_entry(payload: Any, context: str) -> SolveSensorEntry:
    mapping = _require_mapping(payload, context)
    return SolveSensorEntry(
        sensor_id=_require_nonempty_string(mapping, "sensor_id", context),
        node_id=_require_nonempty_string(mapping, "node_id", context),
        node_channel_index=_require_int(mapping, "node_channel_index", context),
        position_m=_require_vec3(mapping, "position_m", context),
        sample_rate_hz=_require_int(mapping, "sample_rate_hz", context),
        position_source=_require_enum(mapping, "position_source", SensorPositionSource, context),
        position_std_m=_optional_finite_float(mapping, "position_std_m", context, require_key=True),
        clock_source=_require_enum(mapping, "clock_source", NodeTimeQuality, context),
        clock_domain=_require_nonempty_string(mapping, "clock_domain", context),
        clock_offset_std_s=_optional_finite_float(mapping, "clock_offset_std_s", context, require_key=True),
    )


def _parse_excluded_sensor(payload: Any, sensor_count: int, context: str) -> ExcludedSensor:
    mapping = _require_mapping(payload, context)
    return ExcludedSensor(
        sensor_index=_require_sensor_index(_require_key(mapping, "sensor_index", context), sensor_count, context),
        sensor_id=_require_nonempty_string(mapping, "sensor_id", context),
        reason=_require_enum(mapping, "reason", SolveExclusionReason, context),
    )


def _parse_excluded_pair(payload: Any, sensor_count: int, context: str) -> ExcludedSensorPair:
    mapping = _require_mapping(payload, context)
    return ExcludedSensorPair(
        sensor_index_a=_require_sensor_index(_require_key(mapping, "sensor_index_a", context), sensor_count, context),
        sensor_index_b=_require_sensor_index(_require_key(mapping, "sensor_index_b", context), sensor_count, context),
        reason=_require_enum(mapping, "reason", SolveExclusionReason, context),
    )


def _parse_node_timing(payload: Any, context: str) -> NodeTimingEvidence:
    mapping = _require_mapping(payload, context)
    return NodeTimingEvidence(
        node_id=_require_nonempty_string(mapping, "node_id", context),
        time_quality=_require_enum(mapping, "time_quality", NodeTimeQuality, context),
        clock_offset_std_s=_optional_finite_float(mapping, "clock_offset_std_s", context, require_key=True),
        timeline_residual_ns=_optional_int(mapping, "timeline_residual_ns", context, require_key=True),
        last_timestamp_step_ns=_optional_int(mapping, "last_timestamp_step_ns", context, require_key=True),
        timestamp_step_count=_require_int(mapping, "timestamp_step_count", context),
        timeline_step_reanchor_count=_optional_int(mapping, "timeline_step_reanchor_count", context, require_key=False)
        or 0,
        timeline_drift_slew_count=_optional_int(mapping, "timeline_drift_slew_count", context, require_key=False) or 0,
    )
