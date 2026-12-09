"""Convert a fitted yaw into the yaw override the server's registry needs.

The fit is relative to the offsets the bundle captured. When those are the
node's reported offsets and the firmware baked a heading theta into them
(B = R(theta) P), the fitted yaw psi satisfies world = R(psi) B. Under an
orientation override the registry de-rotates the reported offsets by theta
(``effective_node_spec``), so the override that reproduces the fit is psi + theta.
An applicable ``sensor_offsets_m`` override is body-frame and never de-rotated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

FULL_CIRCLE_DEG = 360.0
OFFSET_MATCH_TOLERANCE_M = 1e-6


class BakedHeadingUnknownError(ValueError):
    """The registry may de-rotate the offsets, but by a heading the server doesn't expose."""


def _has_applicable_offsets_override(node_detail: Mapping[str, Any]) -> bool:
    effective = np.asarray(node_detail.get("sensor_offsets_m") or [], dtype=np.float64)
    reported = np.asarray(node_detail.get("reported_sensor_offsets_m") or [], dtype=np.float64)
    return effective.shape != reported.shape or not np.allclose(effective, reported, atol=OFFSET_MATCH_TOLERANCE_M)


def registry_baked_heading_deg(
    node_detail: Mapping[str, Any],
    *,
    reported_position_fix_enabled: bool,
    sending_offsets_override: bool,
    explicit_baked_heading_deg: float | None = None,
) -> float:
    """Heading the registry will de-rotate the fitted offsets by under the new orientation override."""
    if sending_offsets_override or _has_applicable_offsets_override(node_detail):
        return 0.0
    if not reported_position_fix_enabled:
        return 0.0
    if explicit_baked_heading_deg is not None:
        return float(explicit_baked_heading_deg)
    metadata = node_detail.get("metadata") if isinstance(node_detail.get("metadata"), Mapping) else {}
    section = metadata.get("reported_position_fix")
    if not isinstance(section, Mapping) or "baked_heading_deg" not in section:
        # A heartbeat-persisted row lacks the section; the live registry may still hold a heading.
        raise BakedHeadingUnknownError(
            "the node's stored metadata has no position-fix section, so its baked heading is unknown; "
            "pass --baked-heading-deg"
        )
    baked = section.get("baked_heading_deg")
    return 0.0 if baked is None else float(baked)


def override_yaw_deg(fitted_yaw_deg: float, baked_heading_deg: float) -> float:
    return (fitted_yaw_deg + baked_heading_deg) % FULL_CIRCLE_DEG
