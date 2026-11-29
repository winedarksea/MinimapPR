"""Server policy for the firmware's MMB3 ``0x0080 position_fix`` section (plan 4I).

The section carries what the legacy f32 node header cannot: double-precision
lat/lon, HDOP / horizontal accuracy, satellite count, GGA fix quality, an
explicit has-fix bit and the heading the firmware already baked into its
sensor offsets. This module turns one decoded section into placement inputs;
``core/ingest.py`` (Python direct ingest) and the sidecar's
``reported_position_fix.rs`` apply the same policy, pinned by the shared
fixture ``tests/fixtures/reported_position_fix_policy_cases.json``.

Placement authority, highest first: operator (surveyed) override, stationary
estimate, reported GPS, untrusted. With the policy off, or no section on the
packet, every function here leaves the legacy behaviour untouched.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from minimappr.api.binary_ingest_sections import REPORTED_POSITION_FIX_METADATA_KEY
from minimappr.models import GeoPoint, NodeSpec, Vec3

logger = logging.getLogger(__name__)

#: ``NodeSpec.metadata`` key the binary decoder stores the section under, as a
#: mapping with the field names of ``tests/fixtures/mmb3_frame_section_parity_cases.json``.
#: One name for decoder and consumer (sidecar: ``envelope::REPORTED_POSITION_FIX_METADATA_KEY``).
POSITION_FIX_METADATA_KEY = REPORTED_POSITION_FIX_METADATA_KEY
#: Header position source a node without a trusted position reports; the
#: cross-node beamform, calibration checks and the sidecar treat it as untrusted.
UNTRUSTED_FALLBACK_POSITION_SOURCE = "fallback_static"
#: Position source stamped when the section reports a fix the header labelled
#: otherwise: the section's explicit has-fix bit is the authority.
POSITION_FIX_SECTION_POSITION_SOURCE = "gps_position_fix_section"
#: ``metadata.gps.placement_state`` of a node with no trusted position source.
PLACEMENT_STATE_UNPLACED = "unplaced"
# Mirrors ``core/ingest.py``'s header trust rule (a ``gps*`` source other than
# the explicit ``gps_fallback`` sentinel).
_UNTRUSTED_GPS_PREFIX_EXCEPTION = "gps_fallback"


class NodePositionAuthority(str, Enum):
    OPERATOR_OVERRIDE = "operator_override"
    STATIONARY_ESTIMATE = "stationary_estimate"
    REPORTED_GPS = "reported_gps"
    UNTRUSTED = "untrusted"


@dataclass(frozen=True, slots=True)
class ReportedPositionFix:
    """One decoded ``0x0080`` section; ``None`` = that field's flag was clear."""

    has_fix: bool
    latitude_deg: float | None
    longitude_deg: float | None
    altitude_msl_m: float | None = None
    hdop: float | None = None
    horizontal_accuracy_m: float | None = None
    satellites_used: int | None = None
    gga_fix_quality: int | None = None
    baked_heading_deg: float | None = None

    @classmethod
    def from_section_mapping(cls, section: Mapping[str, Any] | Any) -> "ReportedPositionFix":
        """Build from the decoder's mapping (or an object with the same attribute names).

        ``has_fix`` is read when the decoder states it; otherwise it is the
        presence of lat/lon, which the wire contract writes only with flag 0x01.
        A stated has_fix that contradicts lat/lon is a decoder bug, not a fix.
        """

        def field(name: str) -> Any:
            if isinstance(section, Mapping):
                return section.get(name)
            return getattr(section, name, None)

        latitude_deg = _optional_float(field("latitude_deg"))
        longitude_deg = _optional_float(field("longitude_deg"))
        has_position = latitude_deg is not None and longitude_deg is not None
        stated_has_fix = field("has_fix")
        if stated_has_fix is not None and bool(stated_has_fix) != has_position:
            raise ValueError(
                f"position_fix has_fix={stated_has_fix!r} contradicts lat/lon presence ({latitude_deg}, {longitude_deg})"
            )
        if has_position and not (-90.0 <= latitude_deg <= 90.0 and -180.0 <= longitude_deg <= 180.0):
            # A corrupt fix must not drop the frame's audio: like the sidecar
            # (`is_valid_geodetic_point`), the node is simply not placed by it.
            logger.warning("position_fix lat/lon out of range (%s, %s); treating as no fix", latitude_deg, longitude_deg)
            latitude_deg = longitude_deg = None
            has_position = False
        return cls(
            has_fix=has_position,
            latitude_deg=latitude_deg,
            longitude_deg=longitude_deg,
            altitude_msl_m=_optional_float(field("altitude_msl_m")),
            hdop=_optional_float(field("hdop")),
            horizontal_accuracy_m=_optional_float(field("horizontal_accuracy_m")),
            satellites_used=_optional_int(field("satellites_used")),
            gga_fix_quality=_optional_int(field("gga_fix_quality")),
            baked_heading_deg=_optional_float(field("baked_heading_deg")),
        )


@dataclass(frozen=True, slots=True)
class ReportedPositionFixPolicy:
    enabled: bool = False
    # User-equivalent range error (m): HDOP x UERE is the 1-sigma horizontal
    # error when the receiver reports no accuracy of its own (default NMEA).
    gps_uere_m: float = 5.0
    # The KDE's spread is ~0 with one sample or quantised identical fixes, which
    # would claim a sub-centimetre consumer-GNSS position; long-averaged
    # consumer GNSS keeps a multipath bias of this order.
    stationary_position_std_floor_m: float = 0.5
    # Fixes worse than this (e.g. HDOP 5 at 5 m UERE) stay out of the
    # stationary estimate, which averages hours of good geometry instead.
    kde_admission_max_sigma_m: float = 25.0

    @classmethod
    def from_settings(cls, settings: Any) -> "ReportedPositionFixPolicy":
        return cls(
            enabled=bool(settings.reported_position_fix_enabled),
            gps_uere_m=float(settings.position_fix_gps_uere_m),
            stationary_position_std_floor_m=float(settings.position_fix_stationary_std_floor_m),
            kde_admission_max_sigma_m=float(settings.position_fix_kde_admission_max_sigma_m),
        )


@dataclass(frozen=True, slots=True)
class LegacyHeaderPosition:
    """The legacy f32 node header position and its reported position source."""

    lat_deg: float
    lon_deg: float
    alt_m: float
    position_source: str | None


@dataclass(frozen=True, slots=True)
class EffectiveReportedFix:
    """What the packet's own report contributes to placement after the policy."""

    trusted: bool
    lat_deg: float | None
    lon_deg: float | None
    alt_m: float | None
    reported_accuracy_m: float | None
    kde_admitted: bool
    from_position_fix_section: bool


def reported_horizontal_sigma_m(fix: ReportedPositionFix, gps_uere_m: float) -> float | None:
    """1-sigma horizontal error: max(stated accuracy, HDOP x UERE); None if neither is reported."""
    candidates = [
        value
        for value in (
            fix.horizontal_accuracy_m,
            fix.hdop * gps_uere_m if fix.hdop is not None else None,
        )
        if value is not None and math.isfinite(value)
    ]
    return max(candidates) if candidates else None


def kde_admits_reported_sigma(reported_accuracy_m: float | None, policy: ReportedPositionFixPolicy) -> bool:
    """A fix with no stated accuracy is admitted, as every fix was before the section existed."""
    if not policy.enabled or reported_accuracy_m is None:
        return True
    return reported_accuracy_m <= policy.kde_admission_max_sigma_m


def floored_stationary_position_std_m(horizontal_std_m: float, policy: ReportedPositionFixPolicy) -> float:
    if not policy.enabled:
        return horizontal_std_m
    return max(horizontal_std_m, policy.stationary_position_std_floor_m)


def legacy_header_position_trusted(position_source: str | None) -> bool:
    return (
        isinstance(position_source, str)
        and position_source.startswith("gps")
        and position_source != _UNTRUSTED_GPS_PREFIX_EXCEPTION
    )


def effective_reported_fix(
    header: LegacyHeaderPosition | None,
    section: ReportedPositionFix | None,
    policy: ReportedPositionFixPolicy,
) -> EffectiveReportedFix:
    """The packet's own position report after the policy: section when on and present, else the header."""
    if policy.enabled and section is not None:
        if not section.has_fix:
            return EffectiveReportedFix(False, None, None, None, None, False, True)
        sigma = reported_horizontal_sigma_m(section, policy.gps_uere_m)
        # A section without the altitude flag is a 2D fix: keep the header's
        # altitude, which ingest's 2D-fix handling already holds or zeroes.
        altitude_m = section.altitude_msl_m
        if altitude_m is None and header is not None:
            altitude_m = header.alt_m
        return EffectiveReportedFix(
            trusted=True,
            lat_deg=section.latitude_deg,
            lon_deg=section.longitude_deg,
            alt_m=altitude_m,
            reported_accuracy_m=sigma,
            kde_admitted=kde_admits_reported_sigma(sigma, policy),
            from_position_fix_section=True,
        )
    if header is None or not legacy_header_position_trusted(header.position_source):
        return EffectiveReportedFix(False, None, None, None, None, False, False)
    return EffectiveReportedFix(True, header.lat_deg, header.lon_deg, header.alt_m, None, True, False)


def resolve_node_position_authority(
    *,
    has_operator_position_override: bool,
    has_stationary_estimate: bool,
    reported_fix_trusted: bool,
) -> NodePositionAuthority:
    """Surveyed override, then stationary estimate, then reported GPS, else untrusted."""
    if has_operator_position_override:
        return NodePositionAuthority.OPERATOR_OVERRIDE
    if has_stationary_estimate:
        return NodePositionAuthority.STATIONARY_ESTIMATE
    if reported_fix_trusted:
        return NodePositionAuthority.REPORTED_GPS
    return NodePositionAuthority.UNTRUSTED


def derotate_sensor_offsets_by_baked_heading(offsets_m: Sequence[Vec3], baked_heading_deg: float) -> list[Vec3]:
    """Undo the firmware's ``x' = x cos - y sin, y' = x sin + y cos`` (rotation by theta about z).

    Applied only when an operator orientation override exists, so the heading
    is not applied twice (once baked by firmware, once by the override).
    """
    theta = math.radians(baked_heading_deg)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    return [
        (
            float(x * cos_theta + y * sin_theta),
            float(-x * sin_theta + y * cos_theta),
            float(z),
        )
        for x, y, z in offsets_m
    ]


def reported_position_fix_from_node_metadata(metadata: Mapping[str, Any] | None) -> ReportedPositionFix | None:
    if not isinstance(metadata, Mapping):
        return None
    section = metadata.get(POSITION_FIX_METADATA_KEY)
    if section is None:
        return None
    return ReportedPositionFix.from_section_mapping(section)


def legacy_header_position_of(spec: NodeSpec) -> LegacyHeaderPosition | None:
    if spec.position_geo is None:
        return None
    gps_metadata = spec.metadata.get("gps") if isinstance(spec.metadata, dict) else None
    position_source = gps_metadata.get("position_source") if isinstance(gps_metadata, dict) else None
    return LegacyHeaderPosition(
        lat_deg=spec.position_geo.lat,
        lon_deg=spec.position_geo.lon,
        alt_m=spec.position_geo.alt_m,
        position_source=position_source if isinstance(position_source, str) else None,
    )


def node_spec_is_unplaced(spec: NodeSpec) -> bool:
    gps_metadata = spec.metadata.get("gps") if isinstance(spec.metadata, dict) else None
    return isinstance(gps_metadata, dict) and gps_metadata.get("placement_state") == PLACEMENT_STATE_UNPLACED


def apply_reported_position_fix_to_node_spec(
    spec: NodeSpec,
    section: ReportedPositionFix,
    policy: ReportedPositionFixPolicy,
) -> NodeSpec:
    """Rewrite a packet's NodeSpec from its position section (policy on only).

    With a fix: the section's double lat/lon replace the f32 header and its
    sigma lands in ``metadata.gps.reported_accuracy_m``. Without one: the node
    is relabelled ``fallback_static`` so no estimator consumes the header's
    shared fallback coordinate; ingest marks it unplaced when nothing better
    (override, stationary estimate) places it.
    """
    if not policy.enabled:
        return spec
    effective = effective_reported_fix(legacy_header_position_of(spec), section, policy)
    metadata = dict(spec.metadata) if isinstance(spec.metadata, dict) else {}
    gps_metadata = dict(metadata.get("gps") or {}) if isinstance(metadata.get("gps"), dict) else {}
    update: dict[str, Any] = {}
    if effective.trusted:
        if not legacy_header_position_trusted(gps_metadata.get("position_source")):
            gps_metadata["position_source"] = POSITION_FIX_SECTION_POSITION_SOURCE
        gps_metadata["reported_accuracy_m"] = effective.reported_accuracy_m
        gps_metadata["kde_admitted"] = effective.kde_admitted
        gps_metadata.pop("placement_state", None)
        update["position_geo"] = GeoPoint(
            lat=float(effective.lat_deg),
            lon=float(effective.lon_deg),
            alt_m=float(effective.alt_m if effective.alt_m is not None else 0.0),
        )
    else:
        gps_metadata["position_source"] = UNTRUSTED_FALLBACK_POSITION_SOURCE
        gps_metadata["reported_accuracy_m"] = None
    metadata["gps"] = gps_metadata
    update["metadata"] = metadata
    return spec.model_copy(update=update)


def mark_node_spec_unplaced(spec: NodeSpec) -> NodeSpec:
    """Flag a node whose placement authority resolved to untrusted (the map hides it, solves skip it)."""
    metadata = dict(spec.metadata) if isinstance(spec.metadata, dict) else {}
    gps_metadata = dict(metadata.get("gps") or {}) if isinstance(metadata.get("gps"), dict) else {}
    gps_metadata["placement_state"] = PLACEMENT_STATE_UNPLACED
    metadata["gps"] = gps_metadata
    return spec.model_copy(update={"metadata": metadata})


def solve_sensor_positions_excluding_unplaced(
    sensor_positions: Mapping[str, Any],
    sensor_node_ids: Mapping[str, str],
    unplaced_node_ids: set[str] | frozenset[str],
    source_node_id: str,
) -> dict[str, Any]:
    """Sensors a solve may use, mirroring the sidecar's node-local routing.

    An unplaced source node solves on its own array only (its intra-array
    geometry is valid wherever its placeholder origin sits); a placed source
    never pairs with an unplaced node's placeholder position.
    """
    if source_node_id in unplaced_node_ids:
        return {
            sensor_id: position
            for sensor_id, position in sensor_positions.items()
            if sensor_node_ids.get(sensor_id) == source_node_id
        }
    return {
        sensor_id: position
        for sensor_id, position in sensor_positions.items()
        if sensor_node_ids.get(sensor_id) not in unplaced_node_ids
    }


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"position_fix field must be numeric, got {value!r}")
    number = float(value)
    # The sidecar's decoder JSON turns a non-finite float into null (flag
    # clear); match it rather than fail the frame.
    return number if math.isfinite(number) else None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"position_fix field must be an integer, got {value!r}")
    return int(value)
