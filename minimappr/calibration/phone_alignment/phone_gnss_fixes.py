"""GNSS fixes in a phone run's events.jsonl, read defensively.

Package 6 adds these events while this is written, so the field names below
are ASSUMED and live only here:

- event ``type``: ``gnss_fix`` (also accepted: ``location_fix``)
- ``latitude_deg``, ``longitude_deg`` (degrees, WGS84)
- ``horizontal_accuracy_m`` (Android 68 % radius)
- ``utc_ms`` (fix time), optional

Aliases cover the names other field-app JSON already uses. A fix without a
position and an accuracy is skipped and counted: an accuracy is never guessed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

GNSS_EVENT_TYPES = frozenset({"gnss_fix", "location_fix"})
_LATITUDE_KEYS = ("latitude_deg", "latitude", "lat")
_LONGITUDE_KEYS = ("longitude_deg", "longitude", "lon")
_ACCURACY_KEYS = ("horizontal_accuracy_m", "accuracy_m")
_UTC_MILLISECOND_KEYS = ("utc_ms", "fix_utc_ms", "wall_ms")


@dataclass(frozen=True, slots=True)
class PhoneGnssFix:
    latitude_deg: float
    longitude_deg: float
    horizontal_accuracy_m: float
    utc_ms: float | None


def _first_finite(event: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = event.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
    return None


def parse_gnss_fixes(events: Iterable[Mapping[str, Any]]) -> tuple[list[PhoneGnssFix], int]:
    """(usable fixes, number of GNSS events that could not be used)."""
    fixes: list[PhoneGnssFix] = []
    unusable_count = 0
    for event in events:
        if event.get("type") not in GNSS_EVENT_TYPES:
            continue
        latitude = _first_finite(event, _LATITUDE_KEYS)
        longitude = _first_finite(event, _LONGITUDE_KEYS)
        accuracy = _first_finite(event, _ACCURACY_KEYS)
        if (
            latitude is None
            or longitude is None
            or accuracy is None
            or accuracy <= 0.0
            or abs(latitude) > 90.0
            or abs(longitude) > 180.0
        ):
            unusable_count += 1
            continue
        fixes.append(PhoneGnssFix(latitude, longitude, accuracy, _first_finite(event, _UTC_MILLISECOND_KEYS)))
    return fixes, unusable_count
