"""What a stored detection says about where the sound came from, as SQL.

The same rule as ``core/effector_aim_target.py``, for queries that cannot load
every row: a call is located only when a camera would aim at its own position.
``spatial_display_mode`` is not a column; like ``DetectionEvent`` this derives it
from the reporting modality and the solve's range evidence, with the constants
of those modules so the two rules cannot drift apart.
"""

from __future__ import annotations

from minimappr.core.range_projection import (
    LEGACY_BOUNDED_GRID_BOUNDARY,
    LEGACY_PRIOR_PROJECTED,
    UNOBSERVABLE_RANGE_MODES,
)
from minimappr.models import UNOBSERVABLE_RANGE_DISPLAY_MODES, WEAK_RANGE_OBSERVABILITY_THRESHOLD
from minimappr.storage.analytics_detection_filter import FEATURE_SUMMARY_IS_READABLE_SQL

LOCATED = "located"
DIRECTION_ONLY = "direction_only"
HEARD_ONLY = "heard_only"

_ASSUMED_DISTANCE_MODES_SQL = ", ".join(
    f"'{mode}'"
    for mode in sorted(
        UNOBSERVABLE_RANGE_MODES
        | UNOBSERVABLE_RANGE_DISPLAY_MODES
        | {LEGACY_PRIOR_PROJECTED, LEGACY_BOUNDED_GRID_BOUNDARY}
    )
)
_RANGE_MODE_SQL = "json_extract(feature_summary_json, '$.localization_range_projection_mode')"
_RANGE_OBSERVABILITY_SQL = "json_extract(feature_summary_json, '$.localization_range_observability')"

# An unreadable summary counts as empty, as it does when the row is loaded. An
# observability that is not a number is ignored: SQLite sorts text after numbers.
LOCATION_EVIDENCE_SQL = f"""CASE
    WHEN reporting_modality = 'omni' THEN '{HEARD_ONLY}'
    WHEN NOT ({FEATURE_SUMMARY_IS_READABLE_SQL}) THEN '{LOCATED}'
    WHEN {_RANGE_MODE_SQL} IN ({_ASSUMED_DISTANCE_MODES_SQL}) THEN '{DIRECTION_ONLY}'
    WHEN {_RANGE_OBSERVABILITY_SQL} <= {WEAK_RANGE_OBSERVABILITY_THRESHOLD} THEN '{DIRECTION_ONLY}'
    ELSE '{LOCATED}'
END"""
