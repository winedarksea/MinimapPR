"""GNSS fixes in a phone run's events.jsonl.

The app writes one ``gnss_fix`` event per fix (field-app ``GnssRunEvents.kt``).
Used here: ``latitude_deg`` and ``longitude_deg`` (WGS84), ``horizontal_accuracy_m``
(Android's 68 % radius) and ``utc_ms`` (time of the fix). Any of them can be null.
A fix without a position and an accuracy is skipped and counted: an accuracy is
never guessed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

GNSS_FIX_EVENT_TYPE = "gnss_fix"


@dataclass(frozen=True, slots=True)
class PhoneGnssFix:
    latitude_deg: float
    longitude_deg: float
    horizontal_accuracy_m: float
    utc_ms: float | None


def _finite(event: Mapping[str, Any], key: str) -> float | None:
    value = event.get(key)
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if is_number else None


def parse_gnss_fixes(events: Iterable[Mapping[str, Any]]) -> tuple[list[PhoneGnssFix], int]:
    """(usable fixes, number of GNSS events that could not be used)."""
    fixes: list[PhoneGnssFix] = []
    unusable_count = 0
    for event in events:
        if event.get("type") != GNSS_FIX_EVENT_TYPE:
            continue
        latitude = _finite(event, "latitude_deg")
        longitude = _finite(event, "longitude_deg")
        accuracy = _finite(event, "horizontal_accuracy_m")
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
        fixes.append(PhoneGnssFix(latitude, longitude, accuracy, _finite(event, "utc_ms")))
    return fixes, unusable_count
