"""Python direct ingest's use of the ``0x0080 position_fix`` section (plan 4I).

Two hooks around ``IngestProcessor._normalize_node_spec``:

- ``prepare_node_spec`` (before the site-origin anchor and the estimators):
  section lat/lon + sigma replace the f32 header, a no-fix node is relabelled
  untrusted, and sensor offsets are de-rotated by the firmware's baked heading
  when an operator orientation override will rotate them again.
- ``resolve_placement`` (after normalization, before registry upsert): the
  authority order decides whether the node is placed; an unplaced node is
  flagged and kept out of cross-node solves, a reported-GPS node gets its
  sigma as its position 1-sigma.

The policy itself lives in ``core/reported_position_fix.py``. A packet without
a section, or the policy off, passes through unchanged.
"""

from __future__ import annotations

from minimappr.core.node_registry import NodeRegistry
from minimappr.core.reported_position_fix import (
    NodePositionAuthority,
    ReportedPositionFix,
    ReportedPositionFixPolicy,
    apply_reported_position_fix_to_node_spec,
    derotate_sensor_offsets_by_baked_heading,
    floored_stationary_position_std_m,
    legacy_header_position_trusted,
    mark_node_spec_unplaced,
    reported_position_fix_from_node_metadata,
    resolve_node_position_authority,
)
from minimappr.models import NodeSpec


class IngestReportedPositionFixStage:
    def __init__(self, policy: ReportedPositionFixPolicy, registry: NodeRegistry) -> None:
        self._policy = policy
        self._registry = registry

    @property
    def policy(self) -> ReportedPositionFixPolicy:
        return self._policy

    def prepare_node_spec(self, spec: NodeSpec) -> tuple[NodeSpec, ReportedPositionFix | None]:
        if not self._policy.enabled:
            return spec, None
        section = reported_position_fix_from_node_metadata(spec.metadata)
        if section is None:
            return spec, None
        prepared = apply_reported_position_fix_to_node_spec(spec, section, self._policy)
        if section.baked_heading_deg is not None and self._registry.has_operator_orientation_override(spec.id):
            prepared = prepared.model_copy(
                update={
                    "sensor_offsets_m": derotate_sensor_offsets_by_baked_heading(
                        prepared.sensor_offsets_m, section.baked_heading_deg
                    )
                }
            )
        return prepared, section

    async def resolve_placement(
        self,
        normalized: NodeSpec,
        section: ReportedPositionFix | None,
        *,
        has_retained_estimate: bool,
    ) -> NodeSpec:
        """Apply the authority order; ``section`` None (no section / policy off) changes nothing."""
        if section is None:
            return normalized
        gps_metadata = normalized.metadata.get("gps") if isinstance(normalized.metadata, dict) else None
        gps_metadata = gps_metadata if isinstance(gps_metadata, dict) else {}
        authority = resolve_node_position_authority(
            has_operator_position_override=self._registry.has_operator_position_override(normalized.id),
            has_stationary_estimate=has_retained_estimate,
            reported_fix_trusted=legacy_header_position_trusted(gps_metadata.get("position_source")),
        )
        unplaced = authority is NodePositionAuthority.UNTRUSTED
        await self._registry.set_node_unplaced(normalized.id, unplaced)
        if unplaced:
            return mark_node_spec_unplaced(normalized)
        reported_accuracy_m = gps_metadata.get("reported_accuracy_m")
        if authority is NodePositionAuthority.REPORTED_GPS and isinstance(reported_accuracy_m, (int, float)):
            # The slot the stationary estimate's spread fills once it settles.
            await self._registry.set_node_position_std_m(normalized.id, float(reported_accuracy_m))
        return normalized

    def stationary_position_std_m(self, horizontal_std_m: float) -> float:
        return floored_stationary_position_std_m(horizontal_std_m, self._policy)
